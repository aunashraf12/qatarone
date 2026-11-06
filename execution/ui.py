"""Gradio callbacks for the "My Journey" workspace (save, restore, execute, export).

The browser keeps only ``{"id", "token"}`` in an encrypted ``gr.BrowserState``; the
journey lives in SQLite and needs both values to open.
"""
from __future__ import annotations

import os
import secrets
from html import escape
from pathlib import Path
from typing import Any, Optional

from .export import build_summary, to_csv, to_pdf
from .models import STATE_LABELS, CheckpointKind, ExecState, TransitionError
from .orchestrator import CHECKPOINT_TITLES, Orchestrator, evidence_label, new_request_id
from .persist import snapshot_from_state, state_from_snapshot
from .store import AccessDenied, Repository, default_repository

EMPTY_SAVED = {"id": None, "token": None}
MODES = [("Simulation (demo only, nothing is submitted)", "mock"), ("Manual (you complete steps on official portals)", "manual")]


def browser_secret() -> str:
    """Stable secret for encrypting the saved-journey token in the browser."""
    if os.getenv("QATARONE_BROWSER_SECRET"):
        return os.environ["QATARONE_BROWSER_SECRET"]
    path = Path(default_repository().path).parent / "browser.secret"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(32), encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path.read_text(encoding="utf-8").strip()


def _orch(repo: Optional[Repository] = None) -> Orchestrator:
    return Orchestrator(repo or default_repository())


def _valid(saved: Optional[dict], repo: Optional[Repository] = None) -> bool:
    if not saved or not saved.get("id"):
        return False
    try:
        (repo or default_repository()).authorize(saved["id"], saved["token"])
        return True
    except AccessDenied:
        return False


def _planning(state):
    if (state or {}).get("intent") != "journey" or not state.get("journey"):
        return None, None
    from planning.session import PlanningSession
    planning = PlanningSession()
    return planning, planning.graph(state["journey"])


def _documents_ready(state) -> dict[str, bool]:
    from docintel import ui as docs_ui
    ready: dict[str, bool] = {}
    for item in docs_ui.readiness_items(state):
        if item.requirement.optional:
            continue
        ok = item.status in ("present", "not_applicable")
        ready[item.requirement.task_id] = ready.get(item.requirement.task_id, True) and ok
    return ready


# ------------------------------------------------------------------ save / restore
def save(state, saved, repo: Optional[Repository] = None) -> tuple[dict, str]:
    repo = repo or default_repository()
    if (state or {}).get("intent") != "journey":
        return saved or EMPTY_SAVED, "Start a journey (for example “renew my QID and health card”) before saving."
    snapshot = snapshot_from_state(state)
    if _valid(saved, repo):
        repo.save_snapshot(saved["id"], saved["token"], snapshot)
        return saved, "Saved on this device."
    journey_id, token = repo.create_journey(snapshot)
    repo.record(journey_id, "user", "save", "Journey saved")
    return {"id": journey_id, "token": token}, "Saved on this device. It will be restored when you come back."


def autosave(state, saved, repo: Optional[Repository] = None) -> None:
    if _valid(saved, repo) and (state or {}).get("intent") == "journey":
        (repo or default_repository()).save_snapshot(saved["id"], saved["token"], snapshot_from_state(state))


def restore(saved, repo: Optional[Repository] = None) -> tuple[Optional[dict], str]:
    if not saved or not saved.get("id"):
        return None, ""
    try:
        record = (repo or default_repository()).load(saved["id"], saved["token"])
    except AccessDenied:
        return None, "Your saved journey could not be opened (it may have been deleted)."
    return state_from_snapshot(record["snapshot"]), "Welcome back. Your saved journey was restored exactly as you left it."


def forget(saved, repo: Optional[Repository] = None) -> tuple[dict, str]:
    if _valid(saved, repo):
        (repo or default_repository()).delete_journey(saved["id"], saved["token"])
    return dict(EMPTY_SAVED), "The saved journey and its history were deleted from the server."


# ------------------------------------------------------------------ execution
def _sync_completion(state, saved, repo: Repository) -> None:
    succeeded = _orch(repo).completed_tasks(saved["id"])
    session = state["journey"]
    session["completed"] = sorted(set(session.get("completed", [])) | set(succeeded))


def run_next(state, saved, mode, repo: Optional[Repository] = None) -> tuple[dict, dict, str]:
    repo = repo or default_repository()
    planning, graph = _planning(state)
    if graph is None:
        return state, saved, "Start a journey with at least one planned service first."
    saved, _ = save(state, saved, repo)
    orch = _orch(repo)
    orch.sync_steps(saved["id"], graph, mode or "mock")
    outcome = orch.run_next(saved["id"], {n.id: n.status.value for n in graph.nodes}, _documents_ready(state),
                            new_request_id())
    _sync_completion(state, saved, repo)
    autosave(state, saved, repo)
    return state, saved, outcome.message


def acknowledge(state, saved, checkpoint_id, repo: Optional[Repository] = None) -> tuple[dict, str]:
    repo = repo or default_repository()
    if not _valid(saved, repo) or not checkpoint_id:
        return state, "Choose a pending action first."
    checkpoint = next((c for c in repo.checkpoints(saved["id"]) if c["id"] == checkpoint_id), None)
    ready = _documents_ready(state).get(checkpoint["step_id"], True) if checkpoint else True
    outcome = _orch(repo).acknowledge(saved["id"], checkpoint_id, new_request_id(), documents_ready=ready)
    _sync_completion(state, saved, repo)
    autosave(state, saved, repo)
    return state, outcome.message


def retry_failed(state, saved, repo: Optional[Repository] = None) -> tuple[dict, str]:
    repo = repo or default_repository()
    if not _valid(saved, repo):
        return state, "Nothing to retry."
    failed = [s for s in repo.steps(saved["id"]) if s["state"] == ExecState.FAILED.value]
    if not failed:
        return state, "There are no failed steps."
    try:
        outcome = _orch(repo).retry(saved["id"], failed[0]["step_id"], new_request_id())
    except TransitionError as error:
        return state, str(error)
    _sync_completion(state, saved, repo)
    autosave(state, saved, repo)
    return state, outcome.message


def set_paused(state, saved, paused: bool, repo: Optional[Repository] = None) -> str:
    repo = repo or default_repository()
    if not _valid(saved, repo):
        return "Save your journey first."
    return _orch(repo).pause(saved["id"], paused, new_request_id()).message


def checkpoint_choices(saved, repo: Optional[Repository] = None) -> list[tuple[str, str]]:
    repo = repo or default_repository()
    if not _valid(saved, repo):
        return []
    steps = {s["step_id"]: s["title"] for s in repo.steps(saved["id"])}
    return [(f"{CHECKPOINT_TITLES[c['kind']]} — {steps.get(c['step_id'], '')}", c["id"]) for c in repo.checkpoints(saved["id"])]


# ------------------------------------------------------------------ rendering
def panel_html(state, saved, repo: Optional[Repository] = None) -> str:
    repo = repo or default_repository()
    if not _valid(saved, repo):
        return ('<div class="mj"><p class="doc-note">Not saved yet. Save your journey to keep it on this device and '
                'to track steps. Running a step saves it automatically.</p></div>')
    journey = repo.load(saved["id"], saved["token"])
    _, graph = _planning(state)
    plan = {n.id: n.status.value.replace("_", " ") for n in graph.nodes} if graph else {}
    steps = repo.steps(saved["id"])
    mode = dict((v, k) for k, v in MODES).get(journey["provider"] or "", "not started")
    parts = [f'<div class="mj"><p class="mj-meta">Saved journey · last updated {escape(journey["updated_at"])} UTC · '
             f'mode: {escape(mode)}{" · <b>paused</b>" if journey["paused"] else ""}</p>']
    if steps:
        parts.append('<table class="mj-steps"><thead><tr><th>Step</th><th>Plan</th><th>Execution</th><th>Completion</th></tr></thead><tbody>')
        for s in steps:
            state_label = STATE_LABELS[ExecState(s["state"])]
            parts.append(f'<tr class="mj-{s["state"]}"><td>{escape(s["title"])}</td><td>{escape(plan.get(s["task_id"], "—"))}</td>'
                         f'<td>{state_label}</td><td>{escape(evidence_label(s["evidence"]))}</td></tr>')
        parts.append('</tbody></table>')
    checkpoints = repo.checkpoints(saved["id"])
    if checkpoints:
        parts.append('<h4>Waiting for you</h4><ul class="mj-actions">')
        titles = {s["step_id"]: s["title"] for s in steps}
        for c in checkpoints:
            link = (f' <a href="{escape(c["official_url"], quote=True)}" target="_blank" rel="noopener noreferrer">Open official service ↗</a>'
                    if c["official_url"] and c["official_url"].startswith("https://") else "")
            parts.append(f'<li><b>{CHECKPOINT_TITLES[c["kind"]]}</b> · {escape(titles.get(c["step_id"], ""))}'
                         f'<span>{escape(c["message"])}{link}</span></li>')
        parts.append('</ul>')
    events = repo.events(saved["id"])[-12:]
    if events:
        parts.append('<details class="mj-history"><summary>Activity history</summary><ol>')
        for e in events:
            transition = f' ({escape(e["from_state"] or "")} → {escape(e["to_state"])})' if e["to_state"] else ""
            parts.append(f'<li><code>{escape(e["ts"])}</code> {escape(e["actor"])} · {escape(e["action"])}{transition}: {escape(e["result"])}</li>')
        parts.append('</ol></details>')
    parts.append("</div>")
    return "".join(parts)


def export(state, saved, fmt: str, repo: Optional[Repository] = None) -> tuple[Optional[str], str]:
    repo = repo or default_repository()
    planning, graph = _planning(state)
    if graph is None:
        return None, "Start a journey before exporting."
    steps = repo.steps(saved["id"]) if _valid(saved, repo) else []
    events = repo.events(saved["id"]) if _valid(saved, repo) else []
    from docintel import ui as docs_ui
    from planning.render import fact_label
    missing: dict[str, list[str]] = {}
    for m in graph.missing_facts:
        for task in m.needed_by:
            missing.setdefault(task, []).append(fact_label(planning.planner.provider, m.fact_id))
    for item in docs_ui.readiness_items(state):
        if item.status in ("missing", "needs_review") and not item.requirement.optional:
            missing.setdefault(item.requirement.task_id, []).append(f"{item.requirement.label} ({item.status.replace('_', ' ')})")
    mode = dict((v, k) for k, v in MODES).get(repo.load(saved["id"], saved["token"])["provider"] or "", "Not started") \
        if _valid(saved, repo) else "Not started"
    rows = build_summary(graph, steps, events, mode, missing)
    from docintel.storage import default_store
    store = default_store()
    store.cleanup_stale()
    path = Path(store.root) / f"journey-summary-{secrets.token_hex(6)}.{fmt}"
    if fmt == "csv":
        path.write_text(to_csv(rows), encoding="utf-8-sig")
    else:
        path.write_bytes(to_pdf(rows, events, mode))
    return str(path), f"Your {fmt.upper()} summary is ready. It contains no document contents or ID numbers."


def pending_kind_is_sensitive(kind: str) -> bool:
    return kind in (CheckpointKind.AUTHENTICATION.value, CheckpointKind.PAYMENT.value)


def default_saved() -> dict[str, Any]:
    return dict(EMPTY_SAVED)
