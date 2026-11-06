"""FastAPI backend tests (offline; no HF token, no network)."""
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api_server.config import DEFAULT_CORS_ORIGINS, Settings
from api_server.main import create_app
from journey_engine.serializer import JourneyGraphPayload
from journey_helpers import after, catalog, task

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "docs" / "journey_graph.schema.json").read_text(encoding="utf-8"))
FULL = ["residency_setup", "housing_setup", "family_sponsorship", "vehicle_registration"]
MESSAGE = ("I recently arrived in Qatar for work, rented an apartment, need to get my residency sorted "
           "and want to register a car.")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Fail any non-loopback network use; make sure no HF token is present."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"network access attempted: {host}")
        return real_connect(self, address)

    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", refuse)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "InferenceClient", refuse)


@pytest.fixture
def demo():
    return TestClient(create_app(Settings(demo_mode=True)))


@pytest.fixture
def strict():
    # This suite tests strict policy over known synthetic fixtures. The normal
    # default KB provider has separate end-to-end integration tests.
    from journey_engine import fixture_catalog
    return TestClient(create_app(Settings(), provider=fixture_catalog()))


def plan(client, intents, facts=None, completed=None, expect=200):
    body = {"intents": intents, "facts": facts or {}}
    if completed is not None:
        body["completed_task_ids"] = completed
    response = client.post("/api/v1/journeys/plan", json=body)
    assert response.status_code == expect, response.text
    return response.json()


def transition(client, graph, action, expect=200):
    response = client.post("/api/v1/journeys/transition", json={"state": graph["state"], "action": action})
    assert response.status_code == expect, response.text
    return response.json()


def statuses(graph):
    return {n["id"]: n["data"]["status"] for n in graph["nodes"]}


def error_code(response):
    return response.json()["error"]["code"]


# 1-2 health and docs ------------------------------------------------------------------
def test_health(strict):
    assert strict.get("/api/v1/health").json() == {
        "status": "ok", "service": "qatarone-api", "api_version": "v1", "verification_mode": "strict"}


def test_openapi_and_docs_available(strict):
    spec = strict.get("/openapi.json").json()
    assert {"/api/v1/health", "/api/v1/journeys/plan", "/api/v1/journeys/from-message",
            "/api/v1/journeys/transition", "/api/v1/demo/scenarios", "/api/v1/intents"} <= set(spec["paths"])
    assert "JourneyGraphPayload" in spec["components"]["schemas"]
    assert strict.get("/docs").status_code == 200


def test_intents_endpoint_lists_engine_goals(strict):
    intents = strict.get("/api/v1/intents").json()["intents"]
    assert set(FULL) <= set(intents) and intents == sorted(intents)


# 3-7 plan --------------------------------------------------------------------------------
def test_single_intent_journey(demo):
    data = plan(demo, ["vehicle_registration"], {"residency.has_qid": True, "vehicle.owns_vehicle": True,
                                                 "vehicle.purchase_type": "used"})
    graph = data["graph"]
    assert graph["intents"] == ["vehicle_registration"]
    assert graph["ready_task_ids"] == ["syn.vehicle.inspection", "syn.vehicle.insurance"]
    assert graph["blocked_task_ids"] == ["syn.vehicle.registration"]
    reason = next(n for n in graph["nodes"] if n["id"] == "syn.vehicle.registration")["data"]["blocking_reasons"][0]
    assert reason["code"] == "prerequisite_incomplete" and reason["source_ids"]


def test_multi_intent_journey_and_shared_prerequisite(demo):
    graph = plan(demo, FULL, {"residency.has_qid": False})["graph"]
    assert graph["intents"] == sorted(FULL)
    ids = [n["id"] for n in graph["nodes"]]
    assert ids.count("syn.residency.qid_collection") == 1
    qid = next(n for n in graph["nodes"] if n["id"] == "syn.residency.qid_collection")
    assert set(qid["data"]["intents"]) == set(FULL)
    assert len([e for e in graph["edges"] if e["source"] == "syn.residency.qid_collection"]) >= 4


def test_missing_facts_and_states(demo):
    graph = plan(demo, ["residency_setup"])["graph"]
    assert graph["questions"][0]["fact_id"] == "residency.has_qid" and graph["questions"][0]["blocking"]
    assert set(statuses(graph).values()) == {"needs_info"}
    graph = plan(demo, ["residency_setup"], {"residency.has_qid": True})["graph"]
    assert set(statuses(graph).values()) == {"not_applicable"}


def test_plan_is_deterministic(demo):
    first = plan(demo, FULL, {"residency.has_qid": False, "housing.renting": True})
    second = plan(demo, list(reversed(FULL)), {"housing.renting": True, "residency.has_qid": False})
    assert first == second


# 8-14 transitions --------------------------------------------------------------------------
def test_blocked_to_ready_after_completing_prerequisites(demo):
    graph = plan(demo, ["residency_setup"], {"residency.has_qid": False})["graph"]
    assert statuses(graph)["syn.residency.permit_issuance"] == "blocked"
    graph = transition(demo, graph, {"type": "complete_task", "task_id": "syn.residency.medical_exam"})["graph"]
    result = transition(demo, graph, {"type": "complete_task", "task_id": "syn.residency.biometrics"})
    assert {"task_id": "syn.residency.permit_issuance", "previous_status": "blocked",
            "status": "ready"} in result["status_changes"]
    assert result["graph"]["state"]["completed_task_ids"] == ["syn.residency.biometrics", "syn.residency.medical_exam"]


def test_update_and_forget_facts(demo):
    graph = plan(demo, ["residency_setup"])["graph"]
    result = transition(demo, graph, {"type": "update_facts", "facts": {"residency.has_qid": False}})
    assert result["action"] == "update_facts"
    assert statuses(result["graph"])["syn.residency.medical_exam"] == "ready"
    assert result["graph"]["state"]["facts"] == {"residency.has_qid": False}
    result = transition(demo, result["graph"], {"type": "forget_facts", "fact_ids": ["residency.has_qid"]})
    assert statuses(result["graph"])["syn.residency.medical_exam"] == "needs_info"
    assert result["graph"]["state"]["facts"] == {}


def test_complete_is_idempotent_and_reopen(demo):
    graph = plan(demo, ["residency_setup"], {"residency.has_qid": False})["graph"]
    action = {"type": "complete_task", "task_id": "syn.residency.medical_exam"}
    graph = transition(demo, graph, action)["graph"]
    again = transition(demo, graph, action)
    assert again["status_changes"] == [] and again["graph"] == graph
    reopened = transition(demo, graph, {"type": "uncomplete_task", "task_id": "syn.residency.medical_exam"})
    assert reopened["status_changes"] == [{"task_id": "syn.residency.medical_exam", "previous_status": "completed",
                                           "status": "ready"}]
    assert transition(demo, reopened["graph"], {"type": "uncomplete_task",
                                                "task_id": "syn.residency.medical_exam"})["status_changes"] == []


def test_change_intents(demo):
    graph = plan(demo, ["residency_setup", "vehicle_registration"], {"residency.has_qid": True})["graph"]
    result = transition(demo, graph, {"type": "set_intents", "intents": ["residency_setup"]})
    assert result["graph"]["intents"] == ["residency_setup"]
    removed = {c["task_id"] for c in result["status_changes"] if c["status"] is None}
    assert "syn.vehicle.registration" in removed
    assert result["graph"]["state"]["requested_intents"] == ["residency_setup"]


def test_recompute_accepts_intents_alias(demo):
    state = {"intents": ["residency_setup"], "facts": {"residency.has_qid": False}, "completed_task_ids": []}
    response = demo.post("/api/v1/journeys/transition", json={"state": state, "action": {"type": "recompute"}})
    assert response.status_code == 200
    data = response.json()
    assert data["status_changes"] == [] and data["graph"]["ready_task_ids"] == [
        "syn.residency.biometrics", "syn.residency.medical_exam"]
    assert data["graph"]["state"]["journey_id"].startswith("journey_")


# 15-19 errors ------------------------------------------------------------------------------
def test_unknown_task(demo):
    graph = plan(demo, ["residency_setup"], {"residency.has_qid": False})["graph"]
    for kind in ("complete_task", "uncomplete_task"):
        response = demo.post("/api/v1/journeys/transition",
                             json={"state": graph["state"], "action": {"type": kind, "task_id": "example_missing"}})
        assert response.status_code == 404 and error_code(response) == "unknown_task"


def test_cannot_complete_not_applicable_task(demo):
    graph = plan(demo, ["residency_setup"], {"residency.has_qid": True})["graph"]
    response = demo.post("/api/v1/journeys/transition", json={
        "state": graph["state"], "action": {"type": "complete_task", "task_id": "syn.residency.qid_collection"}})
    assert response.status_code == 409 and error_code(response) == "task_not_applicable"


def test_unknown_and_invalid_intents(demo):
    response = demo.post("/api/v1/journeys/plan", json={"intents": ["teleportation_permit"]})
    assert response.status_code == 422 and error_code(response) == "no_supported_intents"
    graph = plan(demo, ["residency_setup", "teleportation_permit"])["graph"]
    assert graph["unsupported_intents"] == ["teleportation_permit"]
    assert any(w["code"] == "unsupported_intent" for w in graph["warnings"])
    response = demo.post("/api/v1/journeys/plan", json={"intents": ["Bad Intent!"]})
    assert response.status_code == 422 and error_code(response) == "validation_error"
    response = demo.post("/api/v1/journeys/plan", json={"intents": []})
    assert response.status_code == 422


def test_invalid_action_type_and_missing_fields(demo):
    graph = plan(demo, ["residency_setup"])["graph"]
    for action in ({"type": "set_status", "task_id": "x", "status": "ready"}, {"task_id": "x"}):
        response = demo.post("/api/v1/journeys/transition", json={"state": graph["state"], "action": action})
        assert response.status_code == 422 and error_code(response) == "unsupported_action"
    response = demo.post("/api/v1/journeys/transition",
                         json={"state": graph["state"], "action": {"type": "complete_task"}})
    assert response.status_code == 422 and error_code(response) == "validation_error"
    assert response.json()["error"]["details"][0]["loc"] == "body.action.complete_task.task_id"


def test_malformed_requests(demo):
    response = demo.post("/api/v1/journeys/plan", content="{not json", headers={"content-type": "application/json"})
    assert response.status_code == 400 and error_code(response) == "invalid_json"
    response = demo.post("/api/v1/journeys/plan", json={"intents": ["residency_setup"], "nodes": []})
    assert response.status_code == 422      # unknown fields (e.g. graph data) rejected
    response = demo.post("/api/v1/journeys/from-message", json={"message": "   "})
    assert response.status_code == 422


def test_malformed_state_and_untrusted_fields_rejected(demo):
    graph = plan(demo, ["residency_setup"])["graph"]
    bad_states = [
        {**graph["state"], "statuses": {"syn.residency.qid_collection": "ready"}},
        {**graph["state"], "services": [{"id": "fake", "verification_status": "verified"}]},
        {**graph["state"], "facts": {"Not A Fact": True}},
        {**graph["state"], "completed_task_ids": "syn.residency.medical_exam"},
        {"facts": {}},
    ]
    for state in bad_states:
        response = demo.post("/api/v1/journeys/transition", json={"state": state, "action": {"type": "recompute"}})
        assert response.status_code == 422 and error_code(response) == "invalid_state", state


def test_fact_validation(demo):
    # Facts must use the engine's ids (residency.has_qid), not ad-hoc names.
    response = demo.post("/api/v1/journeys/plan", json={"intents": ["residency_setup"], "facts": {"has_qid": False}})
    assert response.status_code == 422 and error_code(response) == "unknown_fact"
    assert response.json()["error"]["details"][0]["loc"] == "body.facts.has_qid"
    response = demo.post("/api/v1/journeys/plan",
                         json={"intents": ["residency_setup"], "facts": {"residency.unknown_thing": False}})
    assert response.status_code == 422 and error_code(response) == "unknown_fact"
    response = demo.post("/api/v1/journeys/plan",
                         json={"intents": ["residency_setup"], "facts": {"residency.has_qid": "yes"}})
    assert response.status_code == 422 and error_code(response) == "invalid_fact_value"
    graph = plan(demo, ["vehicle_registration"])["graph"]
    response = demo.post("/api/v1/journeys/transition", json={
        "state": graph["state"], "action": {"type": "update_facts", "facts": {"vehicle.purchase_type": "stolen"}}})
    assert response.status_code == 422 and error_code(response) == "invalid_fact_value"


def test_internal_errors_are_not_leaked():
    class Broken:
        def __getattr__(self, name):
            def fail(*args, **kwargs):
                raise RuntimeError("secret internal detail")
            return fail

    client = TestClient(create_app(Settings(), provider=Broken()), raise_server_exceptions=False)
    response = client.post("/api/v1/journeys/plan", json={"intents": ["residency_setup"]})
    assert response.status_code == 500 and error_code(response) == "internal_error"
    assert "secret" not in response.text and "Traceback" not in response.text


def test_dependency_cycle_reported_not_crashing():
    provider = catalog([task("example_x", ["goal_cycle"]), task("example_y")],
                       [after("dxy", "example_x", ["example_y"]), after("dyx", "example_y", ["example_x"])])
    client = TestClient(create_app(Settings(demo_mode=True), provider=provider))
    graph = plan(client, ["goal_cycle"])["graph"]
    assert graph["cycles"] == [["example_x", "example_y"]]
    assert any(w["code"] == "dependency_cycle" for w in graph["warnings"])


# from-message ---------------------------------------------------------------------------
def test_from_message_offline_extraction(demo):
    response = demo.post("/api/v1/journeys/from-message", json={"message": MESSAGE})
    data = response.json()
    assert response.status_code == 200 and data["recognized"] is True
    assert data["extraction"] == {"mode": "offline", "intents": ["housing_setup", "residency_setup",
                                                                 "vehicle_registration"],
                                  "supported_intents": ["housing_setup", "residency_setup", "vehicle_registration"],
                                  "facts": {"housing.renting": True, "residency.basis": "employment"}}
    assert "residency.has_qid" not in data["extraction"]["facts"]    # never inferred
    assert len(data["graph"]["nodes"]) > 5


def test_from_message_unrecognized(demo):
    data = demo.post("/api/v1/journeys/from-message", json={"message": "What's the weather like?"}).json()
    assert data["recognized"] is False and data["graph"] is None
    assert data["extraction"]["intents"] == []
    assert any(w["code"] == "request_not_recognized" for w in data["warnings"])


# 20 schema compatibility --------------------------------------------------------------------
def test_graph_matches_committed_schema(demo):
    graph = plan(demo, FULL, {"residency.has_qid": False})["graph"]
    JourneyGraphPayload.model_validate(graph)
    assert set(graph) == set(SCHEMA["properties"]) and set(SCHEMA["required"]) <= set(graph)
    node_props = set(SCHEMA["$defs"]["NodeData"]["properties"])
    assert all(set(n["data"]) == node_props for n in graph["nodes"])
    api_schema = demo.get("/openapi.json").json()["components"]["schemas"]["JourneyGraphPayload"]
    assert set(api_schema["properties"]) == set(SCHEMA["properties"])


# 21 CORS --------------------------------------------------------------------------------
def test_cors_allows_configured_origins_only(strict):
    headers = {"Access-Control-Request-Method": "POST"}
    ok = strict.options("/api/v1/journeys/plan", headers={**headers, "Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = strict.options("/api/v1/journeys/plan", headers={**headers, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_cors_env_configuration():
    settings = Settings.from_env({"QATARONE_CORS_ORIGINS": "http://localhost:3000/, *"})
    assert settings.cors_origins == (*DEFAULT_CORS_ORIGINS, "http://localhost:3000")
    assert "*" not in settings.cors_origins


# 22-23 verification policy --------------------------------------------------------------
def test_strict_mode_is_default_and_does_not_enforce_synthetic(strict):
    assert Settings.from_env({}).demo_mode is False
    data = plan(strict, ["residency_setup"], {"residency.has_qid": False})
    assert data["policy"]["mode"] == "strict"
    assert data["policy"]["enforced_verification_statuses"] == ["verified"]
    assert data["policy"]["synthetic_rules_enforced"] is False and data["policy"]["synthetic_rules_present"] is True
    assert data["graph"]["blocked_task_ids"] == []      # synthetic ordering is advisory only
    advisory = [w for w in data["graph"]["warnings"] if w["code"] == "unverified_dependency"]
    assert advisory and all("synthetic, not enforced" in w["message"] for w in advisory)


def test_demo_mode_enforces_and_labels_synthetic(demo):
    assert Settings.from_env({"QATARONE_DEMO_MODE": "true"}).demo_mode is True
    data = plan(demo, ["residency_setup"], {"residency.has_qid": False})
    assert data["policy"]["mode"] == "demo" and data["policy"]["synthetic_rules_enforced"] is True
    assert "NOT official" in data["policy"]["notice"]
    assert "syn.residency.permit_issuance" in data["graph"]["blocked_task_ids"]
    assert any(w["code"] == "synthetic_rules_in_use" for w in data["graph"]["warnings"])
    node = next(n for n in data["graph"]["nodes"] if n["id"] == "syn.residency.permit_issuance")
    assert node["data"]["verification_status"] == "synthetic"


def test_demo_scenarios(demo):
    data = demo.get("/api/v1/demo/scenarios").json()
    assert "not official" in data["disclaimer"].lower() and len(data["scenarios"]) >= 3
    for scenario in data["scenarios"]:
        assert scenario["illustrative"] is True and scenario["supported"] is True and scenario["title"]
        graph = plan(demo, scenario["intents"], scenario["facts"])["graph"]
        assert graph["ready_task_ids"]


# 24 no external calls / 25 Gradio compatibility -------------------------------------------
def test_api_does_not_import_huggingface_or_gradio():
    code = ("import sys, warnings; warnings.simplefilter('ignore');"
            "from fastapi.testclient import TestClient; from api_server.main import app;"
            "c = TestClient(app); assert c.post('/api/v1/journeys/from-message', json={'message': 'register a car'})"
            ".status_code == 200;"
            "assert 'huggingface_hub' not in sys.modules, 'hf'; assert 'gradio' not in sys.modules, 'gradio'")
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "QATARONE_DEMO_MODE")}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_gradio_app_still_imports_alongside_api():
    import legacy_app as app
    import api_server.main
    assert app.demo is not None and api_server.main.app is not None


def test_acceptance_demo_flow(capsys):
    from api_server import demo_flow
    graph = demo_flow.main([])
    assert statuses(graph)["syn.residency.permit_issuance"] == "ready"
    assert any(s["verification_status"] == "verified" for s in graph["sources"])
    assert any(w["code"] == "synthetic_rules_in_use" for w in graph["warnings"])
