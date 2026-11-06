"""Deterministic, human-in-the-loop workflow execution.

* Steps are created from the journey graph in prerequisite (topological) order.
* ``run_next`` executes the first pending step whose *planning* status is ``ready``;
  blocked or info-needing tasks are never executed.
* Providers pause at checkpoints (sign-in, payment, consent, document confirmation,
  user action). The step waits in ``awaiting_user`` until the user acknowledges the
  checkpoint; nothing is resumed automatically.
* Every transition is validated against ``TRANSITIONS``, applied with an atomic
  compare-and-set (so a repeated click cannot run a step twice), and written to the
  audit trail with actor, result and evidence. Requests carry an idempotency key.
* A succeeded step marks the planning task completed, and the evidence type
  (simulated / self-reported / verified) is kept with it.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Any, Optional

from .models import EVIDENCE_LABELS, STATE_LABELS, CheckpointKind, Evidence, ExecState, TransitionError, check_transition
from .providers import ActionProvider, ProviderResult, StepContext, default_providers
from .store import Repository


@dataclass
class Outcome:
    message: str
    changed: bool = False
    step_id: Optional[str] = None
    notes: list[str] = field(default_factory=list)


def new_request_id() -> str:
    return secrets.token_hex(12)


class Orchestrator:
    def __init__(self, repo: Repository, providers: Optional[dict[str, ActionProvider]] = None):
        self.repo = repo
        self.providers = providers or default_providers()

    # ------------------------------------------------------------------ setup
    def sync_steps(self, journey_id: str, graph, provider: str) -> int:
        """Create steps for every applicable task, in prerequisite order. Existing steps keep their state."""
        if provider not in self.providers:
            raise ValueError("Unknown execution mode.")
        self.repo.set_provider(journey_id, provider)
        created = 0
        position = 0
        for node in graph.nodes if graph else []:
            if node.status.value == "not_applicable" or not node.task:
                continue
            created += self.repo.upsert_step(journey_id, {
                "step_id": node.id, "position": position, "task_id": node.id, "title": node.task.title,
                "service_url": node.service.service_url if node.service else None, "provider": provider})
            position += 1
        return created

    # ------------------------------------------------------------------ commands
    def run_next(self, journey_id: str, planning_status: dict[str, str], documents_ready: dict[str, bool],
                 request_id: str, actor: str = "user") -> Outcome:
        journey = self._journey(journey_id)
        if journey["paused"]:
            return Outcome("Execution is paused. Resume it to continue.")
        if self.repo.seen(request_id):
            return Outcome("This request was already handled.")
        interrupted = [s for s in self.repo.steps(journey_id) if s["state"] == ExecState.RUNNING.value]
        if interrupted:
            # A previous request stopped mid-step (e.g. the server restarted). The built-in providers
            # have no side effects, so resuming is safe; a real agency provider must verify() first.
            step = interrupted[0]
            self.repo.record(journey_id, "system", "recover", "Resumed an interrupted step", step["step_id"],
                             ExecState.RUNNING.value, ExecState.RUNNING.value, idempotency_key=request_id)
            return self._advance(journey_id, step["step_id"], documents_ready.get(step["task_id"], True))
        waiting = [s for s in self.repo.steps(journey_id) if s["state"] == ExecState.AWAITING_USER.value]
        if waiting:
            return Outcome(f"“{waiting[0]['title']}” is waiting for you. Complete the pending action first.",
                           step_id=waiting[0]["step_id"])
        for step in self.repo.steps(journey_id):
            if step["state"] != ExecState.PENDING.value:
                continue
            if planning_status.get(step["task_id"]) != "ready":
                continue
            if not self.repo.compare_and_set(journey_id, step["step_id"], ExecState.PENDING.value,
                                             ExecState.RUNNING.value, attempt=step["attempt"] + 1):
                return Outcome("This step is already being handled.")
            self.repo.record(journey_id, actor, "start", "Started", step["step_id"], ExecState.PENDING.value,
                             ExecState.RUNNING.value, idempotency_key=request_id)
            return self._advance(journey_id, step["step_id"], documents_ready.get(step["task_id"], True))
        pending = [s for s in self.repo.steps(journey_id) if s["state"] == ExecState.PENDING.value]
        if pending:
            return Outcome("The remaining steps are waiting for information or prerequisites in your plan.")
        return Outcome("All steps have been handled.")

    def acknowledge(self, journey_id: str, checkpoint_id: str, request_id: str, documents_ready: bool = True,
                    actor: str = "user") -> Outcome:
        self._journey(journey_id)
        if self.repo.seen(request_id):
            return Outcome("This confirmation was already recorded.")
        checkpoint = self.repo.resolve_checkpoint(journey_id, checkpoint_id)
        if checkpoint is None:
            return Outcome("That action is no longer pending.")
        step = self.repo.step(journey_id, checkpoint["step_id"])
        acknowledged = sorted(set(step["acknowledged"]) | {checkpoint["kind"]})
        if not self.repo.compare_and_set(journey_id, step["step_id"], ExecState.AWAITING_USER.value,
                                         ExecState.RUNNING.value, acknowledged=acknowledged):
            return Outcome("This step is no longer waiting for you.")
        self.repo.record(journey_id, actor, f"acknowledge:{checkpoint['kind']}",
                         "User confirmed the action outside QatarOne" if checkpoint["kind"] != "document_confirmation"
                         else "User chose to continue", step["step_id"], ExecState.AWAITING_USER.value,
                         ExecState.RUNNING.value, idempotency_key=request_id)
        return self._advance(journey_id, step["step_id"], documents_ready)

    def retry(self, journey_id: str, step_id: str, request_id: str, documents_ready: bool = True,
              actor: str = "user") -> Outcome:
        self._journey(journey_id)
        if self.repo.seen(request_id):
            return Outcome("This retry was already handled.")
        step = self._step(journey_id, step_id)
        if step["state"] != ExecState.FAILED.value:
            raise TransitionError("Only failed steps can be retried.")
        if not step["message"].endswith("[retry-safe]"):
            raise TransitionError("This step cannot be retried automatically. Check it on the official channel.")
        if not self.repo.compare_and_set(journey_id, step_id, ExecState.FAILED.value, ExecState.RUNNING.value,
                                         attempt=step["attempt"] + 1):
            return Outcome("This step is already being retried.")
        self.repo.record(journey_id, actor, "retry", "Retrying a safe operation", step_id, ExecState.FAILED.value,
                         ExecState.RUNNING.value, idempotency_key=request_id)
        return self._advance(journey_id, step_id, documents_ready)

    def skip(self, journey_id: str, step_id: str, request_id: str, actor: str = "user") -> Outcome:
        self._journey(journey_id)
        if self.repo.seen(request_id):
            return Outcome("Already skipped.")
        step = self._step(journey_id, step_id)
        check_transition(ExecState(step["state"]), ExecState.SKIPPED)
        if not self.repo.compare_and_set(journey_id, step_id, step["state"], ExecState.SKIPPED.value):
            return Outcome("This step changed in the meantime.")
        for checkpoint in self.repo.checkpoints(journey_id):
            if checkpoint["step_id"] == step_id:
                self.repo.resolve_checkpoint(journey_id, checkpoint["id"], "cancelled")
        self.repo.record(journey_id, actor, "skip", "Skipped by user", step_id, step["state"], ExecState.SKIPPED.value,
                         idempotency_key=request_id)
        return Outcome(f"Skipped “{step['title']}”.", True, step_id)

    def pause(self, journey_id: str, paused: bool, request_id: str, actor: str = "user") -> Outcome:
        self._journey(journey_id)
        if self.repo.seen(request_id):
            return Outcome("Already recorded.")
        self.repo.set_paused(journey_id, paused)
        self.repo.record(journey_id, actor, "pause" if paused else "resume", "Paused" if paused else "Resumed",
                         idempotency_key=request_id)
        return Outcome("Execution paused." if paused else "Execution resumed.", True)

    # ------------------------------------------------------------------ internals
    def _advance(self, journey_id: str, step_id: str, documents_ready: bool) -> Outcome:
        """Drive one RUNNING step until it succeeds, fails, or needs the user."""
        step = self._step(journey_id, step_id)
        provider = self.providers[step["provider"]]
        ctx = StepContext(journey_id, step_id, step["task_id"], step["title"], step["service_url"], step["attempt"],
                          set(step["acknowledged"]), documents_ready)
        result = provider.prepare(ctx)
        if result.outcome == "ready":
            result = provider.execute(ctx)
        return self._apply(journey_id, step, result, provider.name)

    def _apply(self, journey_id: str, step: dict, result: ProviderResult, provider: str) -> Outcome:
        running = ExecState.RUNNING.value
        targets = {"succeeded": ExecState.SUCCEEDED, "awaiting_user": ExecState.AWAITING_USER,
                   "failed": ExecState.FAILED, "unavailable": ExecState.UNAVAILABLE}
        target = targets[result.outcome]
        check_transition(ExecState.RUNNING, target)
        message = result.message + (" [retry-safe]" if result.outcome == "failed" and result.safe_to_retry else "")
        fields: dict[str, Any] = {"message": message}
        if target == ExecState.SUCCEEDED:
            fields["evidence"] = result.evidence.value
        if not self.repo.compare_and_set(journey_id, step["step_id"], running, target.value, **fields):
            return Outcome("This step changed in the meantime.")
        notes = []
        if result.checkpoint:
            self.repo.open_checkpoint(journey_id, step["step_id"], result.checkpoint.kind.value,
                                      result.checkpoint.message, result.checkpoint.official_url)
            notes.append(result.checkpoint.message)
        self.repo.record(journey_id, f"provider:{provider}", "execute", result.message, step["step_id"], running,
                         target.value, evidence=result.evidence.value)
        label = STATE_LABELS[target]
        if target == ExecState.SUCCEEDED:
            label += f" — {EVIDENCE_LABELS[result.evidence]}"
        return Outcome(f"“{step['title']}”: {label}. {result.message}", True, step["step_id"], notes)

    def _journey(self, journey_id: str) -> dict:
        row = self.repo._conn.execute("SELECT id, paused FROM journeys WHERE id = ?", (journey_id,)).fetchone()
        if row is None:
            raise TransitionError("Unknown journey.")
        return {"id": row["id"], "paused": bool(row["paused"])}

    def _step(self, journey_id: str, step_id: str) -> dict:
        step = self.repo.step(journey_id, step_id)
        if step is None:
            raise TransitionError("Unknown step.")
        return step

    # ------------------------------------------------------------------ views
    def completed_tasks(self, journey_id: str) -> dict[str, str]:
        """Task id -> evidence for succeeded steps (drives planning completion)."""
        return {s["task_id"]: s["evidence"] for s in self.repo.steps(journey_id) if s["state"] == ExecState.SUCCEEDED.value}


def evidence_label(value: str) -> str:
    try:
        return EVIDENCE_LABELS[Evidence(value)]
    except ValueError:
        return value


CHECKPOINT_TITLES = {
    CheckpointKind.AUTHENTICATION.value: "Sign in on the official channel",
    CheckpointKind.PAYMENT.value: "Payment on the official channel",
    CheckpointKind.CONSENT.value: "Your consent is needed",
    CheckpointKind.DOCUMENT_CONFIRMATION.value: "Confirm your documents",
    CheckpointKind.USER_INPUT.value: "Complete this on the official portal",
}
