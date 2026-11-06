"""Action providers: how one workflow step is prepared, executed and verified.

``ActionProvider`` is the integration point for authorised government APIs: a real
provider would call the agency's API in ``execute`` and confirm the outcome in
``verify`` (returning ``externally_verified`` evidence). None exists today, and
QatarOne does not automate Metrash or any portal.

* ``MockActionProvider`` — clearly labelled simulation for demos. It pauses at
  simulated sign-in and payment checkpoints and never contacts anything.
* ``ManualActionProvider`` — the real-world path: it sends the user to the official
  channel and records only *self-reported* completion when the user confirms.

Providers never ask for, store or generate OTPs, passwords or payment details.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from .models import CheckpointKind, Evidence

NEVER_SHARE = "Never type passwords, OTPs or card details into QatarOne."


@dataclass
class Checkpoint:
    kind: CheckpointKind
    message: str
    official_url: Optional[str] = None


@dataclass
class StepContext:
    journey_id: str
    step_id: str
    task_id: str
    title: str
    service_url: Optional[str]
    attempt: int
    acknowledged: set[str] = field(default_factory=set)    # checkpoint kinds already acknowledged
    documents_ready: bool = True


@dataclass
class ProviderResult:
    outcome: str                      # succeeded | awaiting_user | failed | unavailable | ready
    message: str
    checkpoint: Optional[Checkpoint] = None
    evidence: Evidence = Evidence.NONE
    safe_to_retry: bool = False


@runtime_checkable
class ActionProvider(Protocol):
    name: str
    label: str
    simulated: bool

    def prepare(self, ctx: StepContext) -> ProviderResult: ...

    def execute(self, ctx: StepContext) -> ProviderResult: ...

    def verify(self, ctx: StepContext) -> ProviderResult: ...


def _safe_url(url: Optional[str]) -> Optional[str]:
    return url if url and url.startswith("https://") else None


class MockActionProvider:
    """Deterministic simulation. ``fail_once`` lists task IDs whose first attempt fails."""

    name = "mock"
    label = "Simulation (demo only — nothing is submitted)"
    simulated = True

    def __init__(self, fail_once: Optional[set[str]] = None):
        self.fail_once = set(fail_once or ())

    def prepare(self, ctx: StepContext) -> ProviderResult:
        if not ctx.documents_ready and CheckpointKind.DOCUMENT_CONFIRMATION.value not in ctx.acknowledged:
            return ProviderResult("awaiting_user", "Some listed documents are not confirmed yet.", Checkpoint(
                CheckpointKind.DOCUMENT_CONFIRMATION,
                "Confirm your documents in “Add a document”, or acknowledge to continue the simulation without them."))
        return ProviderResult("ready", "Prepared.")

    def execute(self, ctx: StepContext) -> ProviderResult:
        if ctx.task_id in self.fail_once and ctx.attempt == 1:
            return ProviderResult("failed", "Simulated temporary failure. It is safe to retry.", safe_to_retry=True)
        url = _safe_url(ctx.service_url)
        if CheckpointKind.AUTHENTICATION.value not in ctx.acknowledged:
            return ProviderResult("awaiting_user", "Simulated sign-in required.", Checkpoint(
                CheckpointKind.AUTHENTICATION,
                f"[Simulation] The real service needs you to sign in on the official channel. {NEVER_SHARE} "
                "Acknowledge to continue the simulation.", url))
        if CheckpointKind.PAYMENT.value not in ctx.acknowledged:
            return ProviderResult("awaiting_user", "Simulated payment step.", Checkpoint(
                CheckpointKind.PAYMENT,
                "[Simulation] If the service has a fee, it is paid only on the official channel. QatarOne does not "
                f"know the fee unless the source publishes it. {NEVER_SHARE} Acknowledge to continue.", url))
        return ProviderResult("succeeded", "Simulation finished. Nothing was submitted to any agency.",
                              evidence=Evidence.MOCK)

    def verify(self, ctx: StepContext) -> ProviderResult:
        return ProviderResult("succeeded", "Simulation result (not a real submission).", evidence=Evidence.MOCK)


class ManualActionProvider:
    """The user completes the step on the official channel and tells QatarOne."""

    name = "manual"
    label = "Manual (you complete it on the official portal)"
    simulated = False

    def prepare(self, ctx: StepContext) -> ProviderResult:
        if not _safe_url(ctx.service_url):
            return ProviderResult("unavailable", "No official online link is recorded for this service. "
                                                 "Contact the agency directly.")
        return ProviderResult("ready", "Prepared.")

    def execute(self, ctx: StepContext) -> ProviderResult:
        if CheckpointKind.USER_INPUT.value in ctx.acknowledged:
            return self.verify(ctx)
        return ProviderResult("awaiting_user", "Complete this step on the official portal.", Checkpoint(
            CheckpointKind.USER_INPUT,
            f"Open the official service, sign in and complete “{ctx.title}” there. Pay any fee only on that channel. "
            f"{NEVER_SHARE} Come back and confirm when you have finished.", _safe_url(ctx.service_url)))

    def verify(self, ctx: StepContext) -> ProviderResult:
        # QatarOne cannot see agency systems; the user's confirmation is recorded as self-reported.
        return ProviderResult("succeeded", "Recorded as completed by you (self-reported, not verified).",
                              evidence=Evidence.USER_REPORTED)


def default_providers() -> dict[str, ActionProvider]:
    return {"mock": MockActionProvider(), "manual": ManualActionProvider()}
