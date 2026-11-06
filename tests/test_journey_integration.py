"""Compatibility with the existing prototype and offline guarantees."""
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from agent import process_message
from journey_engine import JourneyPlanner, TaskStatus, fixture_catalog, legacy_knowledge_bundle
from journey_engine.integration import (
    detect_facts, detect_intents, journey_from_agent_state, journey_from_message, journey_markdown,
)
from workflows import new_state

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ("I just arrived in Qatar for work, rented an apartment in Lusail, need to sort out my residency "
           "documents, want to bring my wife next month, and also need to register a car.")


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv("HF_TOKEN", raising=False)


def test_multi_intent_message_extraction(no_network):
    assert detect_intents(EXAMPLE) == ["family_sponsorship", "housing_setup", "residency_setup", "vehicle_registration"]
    assert detect_facts(EXAMPLE) == {"family.spouse_joining": True, "housing.renting": True,
                                     "residency.basis": "employment"}


def test_facts_are_not_inferred():
    # "just arrived" does not imply the user lacks a QID; "register a car" does not imply ownership.
    facts = detect_facts(EXAMPLE)
    assert "residency.has_qid" not in facts and "vehicle.owns_vehicle" not in facts
    assert detect_facts("I don't own a car")["vehicle.owns_vehicle"] is False


def test_journey_from_message_runs_offline(no_network):
    graph = journey_from_message(EXAMPLE)
    assert len(graph.intents) == 3
    assert graph.unsupported_intents == ["family_sponsorship"]
    assert any(m.fact_id == "kb.medical_exam_completed" for m in graph.missing_facts)
    assert all(not n.id.startswith("syn.") for n in graph.nodes)
    assert "Questions to tailor your plan" in journey_markdown(graph)


def test_existing_agent_state_maps_into_engine(no_network):
    _, _, _, state, status = process_message("I am moving into a rented apartment in Lusail", new_state())
    assert status == "offline" and state["intent"] == "move_home"
    graph = journey_from_agent_state(state)
    assert graph.intents == ["housing_setup"]
    assert graph.context.facts == {"housing.renting": True}
    address = graph.node("svc.request-to-add-or-update-national-address-for-individuals")
    assert address.task is not None
    assert not any(n.id.startswith("syn.") for n in graph.nodes)
    assert not any(m.fact_id == "residency.has_qid" for m in graph.missing_facts)


def test_legacy_records_map_to_verified_services():
    bundle = legacy_knowledge_bundle()
    assert {s.id for s in bundle.services} == {"moi_national_address", "kahramaa_moving", "phcc_health_card",
                                               "phcc_change_center"}
    assert all(s.verification_status.value == "verified" for s in bundle.services)
    assert all(src.url.startswith("https://") for src in bundle.sources)
    assert bundle.dependencies == []   # guidance text is never turned into enforced rules


def test_existing_workflows_unchanged():
    from workflows import make_plan
    steps = make_plan({"intent": "move_home", "facts": {"renting": True}, "asked": [], "last_question": None})
    assert [s["id"] for s in steps] == ["moi_national_address", "kahramaa_moving", "phcc_change_center"]


def test_app_still_imports():
    import legacy_app as app
    assert app.demo is not None and callable(app.respond)


def test_engine_does_not_import_huggingface():
    code = ("import sys, journey_engine, journey_engine.integration as i; i.journey_from_message('register a car');"
            "assert 'huggingface_hub' not in sys.modules, 'huggingface imported'")
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_demo_runs(no_network, capsys):
    from journey_engine import demo
    demo.main([])
    out = capsys.readouterr().out
    assert "ready now (parallel): syn.residency.permit_issuance, syn.vehicle.insurance" in out
