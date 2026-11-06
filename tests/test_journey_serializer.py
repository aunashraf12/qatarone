"""Frontend JSON contract."""
import json
from pathlib import Path

from journey_engine import ILLUSTRATIVE_JOURNEYS, JourneyPlanner, fixture_catalog, to_dict, to_json
from journey_engine.models import UserContext
from journey_engine.serializer import SCHEMA_VERSION, JourneyGraphPayload, json_schema

SCHEMA_FILE = Path(__file__).resolve().parents[1] / "docs" / "journey_graph.schema.json"


def _graph(name="new_employee_full_setup", facts=None):
    spec = ILLUSTRATIVE_JOURNEYS[name]
    return JourneyPlanner(fixture_catalog()).create_journey(spec["intents"], facts or spec["facts"])


def test_serialization_is_deterministic():
    spec = ILLUSTRATIVE_JOURNEYS["new_employee_full_setup"]
    reordered = dict(reversed(list(spec["facts"].items())))
    p = JourneyPlanner(fixture_catalog())
    first = to_json(p.create_journey(spec["intents"], spec["facts"]))
    second = to_json(p.create_journey(list(reversed(spec["intents"])), reordered))
    assert first == second


def test_payload_shape_for_react_flow():
    data = to_dict(_graph())
    assert data["schema_version"] == SCHEMA_VERSION
    ids = {n["id"] for n in data["nodes"]}
    for node in data["nodes"]:
        assert node["type"] in ("service_task", "missing_record")
        assert set(node["position"]) == {"x", "y"}
        assert {"label", "status", "blocking_reasons", "source_ids", "verification_status", "actions"} <= set(node["data"])
    for edge in data["edges"]:
        assert edge["source"] in ids and edge["target"] in ids and edge["type"] == "prerequisite"
    assert data["summary"]["total"] == len(data["nodes"])
    assert sum(v for k, v in data["summary"].items() if k != "total") == len(data["nodes"])
    assert len({n["id"] for n in data["nodes"]}) == len(data["nodes"])
    assert len({(n["position"]["x"], n["position"]["y"]) for n in data["nodes"]}) == len(data["nodes"])


def test_blocked_node_carries_machine_readable_reasons():
    data = to_dict(_graph())
    node = next(n for n in data["nodes"] if n["id"] == "syn.residency.permit_issuance")
    assert node["data"]["status"] == "blocked"
    reason = node["data"]["blocking_reasons"][0]
    assert reason["code"] == "prerequisite_incomplete"
    assert reason["dependency_id"] == "syn.dep.permit_after_checks"
    assert reason["prerequisite_ids"] == ["syn.residency.biometrics", "syn.residency.medical_exam"]
    assert reason["source_ids"] == ["src.synthetic.illustrative"]


def test_state_snapshot_round_trips():
    p = JourneyPlanner(fixture_catalog())
    graph = p.complete_task(_graph(), "syn.residency.medical_exam")
    payload = JourneyGraphPayload.model_validate_json(to_json(graph))
    rebuilt = p.recompute(payload.state.requested_intents,
                          UserContext(facts=payload.state.facts, completed_task_ids=payload.state.completed_task_ids),
                          payload.state.journey_id)
    assert to_json(rebuilt) == to_json(graph)


def test_sources_include_real_curated_links_for_legacy_services():
    data = to_dict(_graph("resident_moving_home"))
    source_ids = {s["id"] for s in data["sources"]}
    assert {"src.kahramaa_moving", "src.moi_national_address", "src.phcc_change_center"} <= source_ids
    synthetic = next(s for s in data["sources"] if s["id"] == "src.synthetic.illustrative")
    assert synthetic["verification_status"] == "synthetic" and "Not an official" in synthetic["note"]


def test_committed_schema_matches_contract():
    assert json.loads(SCHEMA_FILE.read_text(encoding="utf-8")) == json_schema(), \
        "Regenerate: python -m journey_engine.demo --schema > docs/journey_graph.schema.json"
