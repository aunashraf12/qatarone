"""Real committed KB -> adapter -> chat/workflow/API, entirely offline."""
import socket

import pytest
from fastapi.testclient import TestClient

from agent import process_message
from knowledge import get_knowledge_base, get_service, search_services
from workflows import make_plan, new_state
from journey_engine.knowledge_provider import knowledge_catalog, service_intent


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    def refuse(*args, **kwargs):
        raise AssertionError("No external network calls during KB integration")
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_search_uses_full_current_bilingual_kb():
    for query in ("renew driving license", "تجديد رخصة القيادة"):
        records = search_services(query, limit=5)
        assert any("driving" in r["title"].lower() for r in records)
        for r in records:
            assert r["source_url"].startswith("https://")
            assert r["service_url"].startswith("https://")
            assert r["verification_status"] in ("source_extracted", "reviewed")
    assert search_services("", 3) == []
    assert search_services("driving", 0) == []


def test_legacy_lookup_and_health_search_are_preserved():
    assert get_service("kahramaa_moving")["agency"] == "Kahramaa"
    assert search_services("health card PHCC")[0]["id"] == "phcc_health_card"
    assert [s["id"] for s in make_plan({"intent": "move_home", "facts": {}})] == [
        "moi_national_address", "kahramaa_moving", "phcc_change_center"]


def test_chat_requires_choice_then_builds_grounded_plan():
    reply, _, titles, state, _ = process_message("renew driving license", new_state())
    assert "Reply with a number" in reply
    assert titles == [] and state["service_choices"]
    sid = state["service_choices"][0]
    reply, plan, titles, state, status = process_message("1", state)
    assert state["selected_service_ids"] == [sid]
    assert state["intent"] == "catalog_service"
    assert titles and "hukoomi.gov.qa" in plan
    assert "Not published or unknown" in plan
    assert status == "offline"


def test_source_conflicts_are_visible_in_plan():
    sid = "svc.request-vehicle-ownership-transfer"
    steps = make_plan({"intent": "catalog_service", "selected_service_ids": [sid]})
    assert "Official sources disagree" in steps[0]["detail"]
    assert "fees" in steps[0]["detail"]


def test_adapter_does_not_expose_legacy_http_application_link():
    kb = get_knowledge_base()
    from knowledge_base.adapter import to_app_record
    for s in kb.services.values():
        if any(u.startswith("http:") for u in s.official_urls.values()):
            record = to_app_record(kb, s.service_id)
            if record:
                assert not (record["service_url"] or "").startswith("http:")


def test_only_reviewed_unconditional_quoted_edges_are_enforced():
    kb, provider = get_knowledge_base(), knowledge_catalog()
    by_id = {d.dependency_id: d for d in kb.dependencies}
    enforced = []
    for dep in provider.dependencies.values():
        original = by_id[dep.id]
        if dep.verification_status.value == "verified":
            enforced.append(dep)
            assert original.blocking and original.verification_status.value == "reviewed"
            assert original.relationship.value == "required_prerequisite" and not original.condition
            assert all(e.quote in kb.chunks[e.chunk_id].text for e in original.evidence)
            assert all(provider.get_source(s).note for s in dep.source_ids)
        if original.condition or original.extraction_method == "pattern":
            assert dep.verification_status.value == "unverified"
    assert enforced


def test_default_api_uses_real_catalog_and_selection_roundtrip():
    from api_server.main import create_app
    from api_server.config import Settings
    with TestClient(create_app(Settings())) as client:
        response = client.get("/api/v1/services/search", params={"q": "renew driving license"})
        assert response.status_code == 200
        record = response.json()["results"][0]
        assert record["intent_id"] == service_intent(record["id"])
        planned = client.post("/api/v1/journeys/plan", json={"intents": [record["intent_id"]]}).json()
        assert not planned["policy"]["synthetic_rules_present"]
        graph = planned["graph"]
        assert any(n["data"]["service_id"] == record["id"] for n in graph["nodes"])
        assert not any(n["id"].startswith("syn.") for n in graph["nodes"])
        assert graph["sources"]
        result = client.post("/api/v1/journeys/transition", json={"state": graph["state"],
            "action": {"type": "complete_task", "task_id": record["id"]}})
        assert result.status_code == 200
        assert record["id"] in result.json()["graph"]["completed_task_ids"]


def test_residency_questions_update_real_prerequisites():
    from journey_engine import JourneyPlanner, EnginePolicy
    provider = knowledge_catalog()
    planner = JourneyPlanner(provider, EnginePolicy.strict())
    graph = planner.create_journey(["residency_setup"])
    assert any(n.status.value == "needs_info" for n in graph.nodes)
    assert any(f.fact_id == "kb.medical_exam_completed" for f in graph.missing_facts)
    graph = planner.update_facts(graph, {f.fact_id: True for f in graph.missing_facts if f.blocking})
    assert not any(n.status.value == "needs_info" for n in graph.nodes) and graph.ready_task_ids
    assert "family_sponsorship" not in provider.known_intents()
