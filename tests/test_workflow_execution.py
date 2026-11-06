"""Feature 6: stateful execution, persistence, checkpoints, audit trail and exports (offline, synthetic data)."""
import csv
import io
import json
import socket
from datetime import date

import pytest
from pypdf import PdfReader

from docintel import pipeline, readiness
from docintel.storage import DocumentStore
from execution import ui as exec_ui
from execution.export import build_summary, to_csv, to_pdf
from execution.models import Evidence, ExecState, TransitionError, check_transition
from execution.orchestrator import Orchestrator, new_request_id
from execution.persist import snapshot_from_state, state_from_snapshot
from execution.providers import ActionProvider, ManualActionProvider, MockActionProvider
from execution.store import AccessDenied, Repository
from journey_engine.knowledge_provider import service_intent
from planning.session import PlanningSession

HEALTH_CARD = "svc.request-to-renew-health-card"
DRIVING = "svc.request-to-renew-driving-license"
TODAY = date(2026, 11, 6)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr("docintel.storage._STORE", DocumentStore(tmp_path / "docs"))


@pytest.fixture
def db(tmp_path):
    return tmp_path / "journeys.sqlite3"


def journey_state(services=(HEALTH_CARD, DRIVING)):
    session = {"goals": [{"key": f"g{i}", "clause": sid, "status": "resolved", "service_id": sid,
                          "intent_id": service_intent(sid), "title": sid, "agency": None, "options": []}
                         for i, sid in enumerate(services, 1)],
               "facts": {}, "completed": [], "skipped": [], "history": [], "pending": None, "notices": []}
    return {"intent": "journey", "facts": {}, "asked": [], "last_question": None, "journey": session, "documents": []}


def statuses(state):
    graph = PlanningSession().graph(state["journey"])
    return graph, {n.id: n.status.value for n in graph.nodes}


def ack_open(repo, orch, journey_id, kind):
    checkpoint = next(c for c in repo.checkpoints(journey_id) if c["kind"] == kind)
    return orch.acknowledge(journey_id, checkpoint["id"], new_request_id())


# ---------------------------------------------------------------------- state machine
def test_transition_table_rejects_invalid_moves():
    check_transition(ExecState.PENDING, ExecState.RUNNING)
    check_transition(ExecState.AWAITING_USER, ExecState.RUNNING)
    for current, target in [(ExecState.SUCCEEDED, ExecState.RUNNING), (ExecState.PENDING, ExecState.SUCCEEDED),
                            (ExecState.FAILED, ExecState.SUCCEEDED), (ExecState.SKIPPED, ExecState.RUNNING)]:
        with pytest.raises(TransitionError):
            check_transition(current, target)


def test_providers_implement_the_contract():
    assert isinstance(MockActionProvider(), ActionProvider) and MockActionProvider.simulated
    assert isinstance(ManualActionProvider(), ActionProvider) and not ManualActionProvider.simulated


def test_migrations_are_idempotent_and_versioned(db):
    repo = Repository(db)
    assert repo.migrate() == 1
    Repository(db)    # re-open: no error, no duplicate schema
    assert repo._conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 1


# ---------------------------------------------------------------------- acceptance
def test_acceptance_two_services_pause_refresh_resume_export(db, tmp_path):
    # Start a two-service journey and complete document readiness with a synthetic QID.
    state = journey_state()
    record = pipeline.ingest(str(_qid_txt(tmp_path)), today=TODAY)
    state["documents"] = [pipeline.confirm(record, {})]
    readiness.sync_document_facts(state["journey"], state["documents"], PlanningSession().planner.provider, TODAY)
    assert state["journey"]["facts"]["kb.has_valid_qid"] is True

    # Begin mock execution: it pauses at a simulated sign-in checkpoint.
    repo = Repository(db)
    state, saved, message = exec_ui.run_next(state, None, "mock", repo)
    assert saved["id"] and saved["token"] and "Simulated sign-in" in message
    first = repo.steps(saved["id"])[0]
    assert first["state"] == "awaiting_user"
    assert [c["kind"] for c in repo.checkpoints(saved["id"])] == ["authentication"]

    # "Refresh": a brand-new repository and app state, restored from the browser's saved token.
    repo2 = Repository(db)
    restored, note = exec_ui.restore(saved, repo2)
    assert "restored" in note
    assert snapshot_from_state(restored) == snapshot_from_state(state)       # exact state restored
    assert repo2.steps(saved["id"])[0]["state"] == "awaiting_user"

    # Acknowledge the simulated external actions and resume.
    orch = Orchestrator(repo2)
    assert "payment" in ack_open(repo2, orch, saved["id"], "authentication").message.lower()
    done = ack_open(repo2, orch, saved["id"], "payment")
    assert "Simulated (demo only" in done.message
    restored, saved, _ = exec_ui.run_next(restored, saved, "mock", repo2)
    ack_open(repo2, orch, saved["id"], "authentication")
    ack_open(repo2, orch, saved["id"], "payment")
    assert {s["state"] for s in repo2.steps(saved["id"])} == {"succeeded"}
    assert all(s["evidence"] == Evidence.MOCK.value for s in repo2.steps(saved["id"]))

    # Plan completion follows execution, and the summary is accurate.
    restored, _, final = exec_ui.run_next(restored, saved, "mock", repo2)
    assert final == "All steps have been handled."
    graph, plan = statuses(restored)
    assert set(plan.values()) == {"completed"}
    rows = build_summary(graph, repo2.steps(saved["id"]), repo2.events(saved["id"]), "Simulation", {})
    assert {r.completion for r in rows} == {"Simulated (demo only, nothing was submitted)"}
    assert all(r.completed_at for r in rows)
    pdf_path, _ = exec_ui.export(restored, saved, "pdf", repo2)
    text = "".join(page.extract_text() for page in PdfReader(pdf_path).pages)
    assert "Request to Renew Health Card" in text and "Simulated" in text and "independent prototype" in text
    csv_path, _ = exec_ui.export(restored, saved, "csv", repo2)
    table = list(csv.reader(io.StringIO(open(csv_path, encoding="utf-8-sig").read())))
    assert table[0][:5] == ["Service", "Agency", "Plan status", "Execution", "Completion evidence"]
    assert "Sample Person" not in open(csv_path, encoding="utf-8-sig").read()


def _qid_txt(tmp_path):
    path = tmp_path / "qid.txt"
    path.write_text("QATAR ID\nName: Sample Person\nID No: 28400000001\nExpiry date: 31/12/2027\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------- failure, retry, duplicates
def test_failed_step_retry_only_when_safe(db):
    repo = Repository(db)
    orch = Orchestrator(repo, {"mock": MockActionProvider(fail_once={DRIVING}), "manual": ManualActionProvider()})
    state = journey_state((DRIVING,))
    graph, plan = statuses(state)
    journey_id, _ = repo.create_journey({})
    orch.sync_steps(journey_id, graph, "mock")
    assert "Failed" in orch.run_next(journey_id, plan, {}, new_request_id()).message
    assert repo.steps(journey_id)[0]["state"] == "failed"
    assert "sign-in" in orch.retry(journey_id, DRIVING, new_request_id()).message
    with pytest.raises(TransitionError):
        orch.retry(journey_id, DRIVING, new_request_id())           # no longer failed
    repo.compare_and_set(journey_id, DRIVING, "awaiting_user", "failed", message="Rejected by agency")
    with pytest.raises(TransitionError):
        orch.retry(journey_id, DRIVING, new_request_id())           # not marked retry-safe


def test_repeated_requests_and_no_duplicate_execution(db):
    repo = Repository(db)
    orch = Orchestrator(repo)
    graph, plan = statuses(journey_state((DRIVING,)))
    journey_id, _ = repo.create_journey({})
    orch.sync_steps(journey_id, graph, "mock")
    request = new_request_id()
    orch.run_next(journey_id, plan, {}, request)
    events = len(repo.events(journey_id))
    assert orch.run_next(journey_id, plan, {}, request).message == "This request was already handled."
    assert len(repo.events(journey_id)) == events
    # Two concurrent starters: only one compare-and-set can win.
    assert repo.compare_and_set(journey_id, DRIVING, "awaiting_user", "running")
    assert not repo.compare_and_set(journey_id, DRIVING, "awaiting_user", "running")
    repo.compare_and_set(journey_id, DRIVING, "running", "awaiting_user")
    checkpoint = repo.checkpoints(journey_id)[0]
    orch.acknowledge(journey_id, checkpoint["id"], new_request_id())
    assert orch.acknowledge(journey_id, checkpoint["id"], new_request_id()).message == "That action is no longer pending."
    for c in repo.checkpoints(journey_id):
        orch.acknowledge(journey_id, c["id"], new_request_id())
    assert repo.steps(journey_id)[0]["state"] == "succeeded"
    starts = [e for e in repo.events(journey_id) if e["action"] == "start"]
    orch.run_next(journey_id, plan, {}, new_request_id())
    assert [e for e in repo.events(journey_id) if e["action"] == "start"] == starts    # never re-run


def test_rejected_transitions_and_interrupted_sessions(db):
    repo = Repository(db)
    orch = Orchestrator(repo)
    graph, plan = statuses(journey_state((DRIVING,)))
    journey_id, _ = repo.create_journey({})
    orch.sync_steps(journey_id, graph, "mock")
    repo.compare_and_set(journey_id, DRIVING, "pending", "running", attempt=1)    # crashed mid-step
    outcome = orch.run_next(journey_id, plan, {}, new_request_id())
    assert "sign-in" in outcome.message
    assert any(e["action"] == "recover" for e in repo.events(journey_id))
    for c in repo.checkpoints(journey_id):
        orch.acknowledge(journey_id, c["id"], new_request_id())
    for c in repo.checkpoints(journey_id):
        orch.acknowledge(journey_id, c["id"], new_request_id())
    with pytest.raises(TransitionError):
        orch.skip(journey_id, DRIVING, new_request_id())             # succeeded steps cannot be skipped


def test_planning_blocked_tasks_are_never_executed(db):
    repo = Repository(db)
    orch = Orchestrator(repo)
    sid = "svc.request-registration-of-record-data-for-new-establishment"
    graph, plan = statuses(journey_state((sid,)))
    assert plan[sid] == "needs_info"
    journey_id, _ = repo.create_journey({})
    orch.sync_steps(journey_id, graph, "mock")
    assert "waiting for information" in orch.run_next(journey_id, plan, {}, new_request_id()).message
    assert repo.steps(journey_id)[0]["state"] == "pending"


def test_pause_blocks_execution(db):
    repo = Repository(db)
    orch = Orchestrator(repo)
    graph, plan = statuses(journey_state((DRIVING,)))
    journey_id, _ = repo.create_journey({})
    orch.sync_steps(journey_id, graph, "mock")
    orch.pause(journey_id, True, new_request_id())
    assert orch.run_next(journey_id, plan, {}, new_request_id()).message.startswith("Execution is paused")
    orch.pause(journey_id, False, new_request_id())
    assert "sign-in" in orch.run_next(journey_id, plan, {}, new_request_id()).message


# ---------------------------------------------------------------------- evidence
def test_manual_completion_is_self_reported_never_verified(db):
    repo = Repository(db)
    orch = Orchestrator(repo)
    graph, plan = statuses(journey_state((DRIVING,)))
    journey_id, _ = repo.create_journey({})
    orch.sync_steps(journey_id, graph, "manual")
    outcome = orch.run_next(journey_id, plan, {}, new_request_id())
    checkpoint = repo.checkpoints(journey_id)[0]
    assert checkpoint["kind"] == "user_input" and checkpoint["official_url"].startswith("https://")
    assert "Never type passwords, OTPs or card details" in checkpoint["message"]
    assert repo.steps(journey_id)[0]["state"] == "awaiting_user"          # a click alone completes nothing
    orch.acknowledge(journey_id, checkpoint["id"], new_request_id())
    step = repo.steps(journey_id)[0]
    assert step["state"] == "succeeded" and step["evidence"] == Evidence.USER_REPORTED.value
    assert Evidence.EXTERNALLY_VERIFIED.value not in json.dumps([dict(e) for e in repo.events(journey_id)])


def test_manual_provider_reports_unavailable_without_official_link():
    from execution.providers import StepContext
    result = ManualActionProvider().prepare(StepContext("j", "s", "t", "Title", None, 1))
    assert result.outcome == "unavailable"


def test_documents_not_ready_trigger_a_document_checkpoint():
    from execution.providers import StepContext
    result = MockActionProvider().prepare(StepContext("j", "s", "t", "Title", None, 1, documents_ready=False))
    assert result.outcome == "awaiting_user" and result.checkpoint.kind.value == "document_confirmation"


# ---------------------------------------------------------------------- access control & privacy
def test_access_control(db):
    repo = Repository(db)
    journey_id, token = repo.create_journey({"goals": []})
    other_id, other_token = repo.create_journey({"goals": []})
    assert journey_id != other_id and len(journey_id) >= 20
    repo.load(journey_id, token)
    for bad_id, bad_token in [(journey_id, "wrong"), (journey_id, other_token), ("guessed-id", token), (journey_id, "")]:
        with pytest.raises(AccessDenied) as error:
            repo.load(bad_id, bad_token)
        assert str(error.value) == "This saved journey could not be opened."    # same message: no probing
    raw = db.read_bytes()
    assert token.encode() not in raw and other_token.encode() not in raw       # only hashes are stored


def test_snapshot_is_minimised(tmp_path):
    state = journey_state()
    state["documents"] = [pipeline.confirm(pipeline.ingest(str(_qid_txt(tmp_path)), today=TODAY), {})]
    state["journey"]["history"] = [{"fact": "kb.has_valid_qid", "value": True}]
    snapshot = json.dumps(snapshot_from_state(state))
    for secret in ("Sample Person", "28400000001", "qid.txt"):
        assert secret not in snapshot
    restored = state_from_snapshot(json.loads(snapshot))
    assert restored["documents"][0]["confirmed"] and restored["documents"][0]["doc_type"] == "qid"


def test_forget_deletes_journey_and_history(db):
    repo = Repository(db)
    saved, _ = exec_ui.save(journey_state(), None, repo)
    _, _ = exec_ui.forget(saved, repo)
    with pytest.raises(AccessDenied):
        repo.load(saved["id"], saved["token"])
    assert repo._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_pdf_is_valid_and_csv_distinguishes_evidence(db):
    repo = Repository(db)
    state = journey_state()
    state["journey"]["completed"] = [HEALTH_CARD]       # ticked by the user in the checklist
    graph, _ = statuses(state)
    rows = build_summary(graph, [], [], "Not started", {DRIVING: ["Holds a valid Qatar ID"]})
    by_service = {r.service: r for r in rows}
    assert by_service["Request to Renew Health Card"].completion == "Self-reported by you (not verified)"
    assert by_service["Request to Renew Driving License"].pending == "Holds a valid Qatar ID"
    pdf = to_pdf(rows, [], "Not started")
    assert pdf.startswith(b"%PDF-1.4") and b"%%EOF" in pdf
    assert "Request to Renew Driving License" in PdfReader(io.BytesIO(pdf)).pages[0].extract_text()
    assert "Self-reported" in to_csv(rows)
