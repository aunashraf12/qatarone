"""Planner acceptance tests using fictional records (example_task_*)."""
import pytest

from journey_engine import (
    DocumentRequirement, EnginePolicy, ILLUSTRATIVE_JOURNEYS, InvalidFactError, JourneyPlanner, PrerequisiteMode,
    TaskStatus, UnknownTaskError, build_journey, fixture_catalog,
)
from journey_engine.rules import eq
from journey_helpers import S, U, V, after, bool_fact, catalog, needs, planner, task

R, B, N, C, NA = (TaskStatus.READY, TaskStatus.BLOCKED, TaskStatus.NEEDS_INFO,
                  TaskStatus.COMPLETED, TaskStatus.NOT_APPLICABLE)


def statuses(graph):
    return {n.id: n.status for n in graph.nodes}


# 1. single intent ---------------------------------------------------------------
def test_single_intent_graph():
    p = planner([task("example_task_A"), task("example_task_B", ["goal_1"])],
                [after("dep_001", "example_task_B", ["example_task_A"])])
    graph = p.create_journey(["goal_1"])
    assert graph.intents == ["goal_1"]
    assert statuses(graph) == {"example_task_A": R, "example_task_B": B}
    assert graph.topological_order == ["example_task_A", "example_task_B"]
    assert graph.node("example_task_B").is_goal and not graph.node("example_task_A").is_goal
    assert [e.id for e in graph.edges] == ["dep_001->example_task_A"]


# 2 & 6. multiple independent intents run in parallel --------------------------------
def test_multiple_independent_intents_are_parallel():
    p = planner([task("example_task_A", ["goal_1"]), task("example_task_B", ["goal_2"])])
    graph = p.create_journey(["goal_2", "goal_1"])
    assert graph.intents == ["goal_1", "goal_2"]
    assert graph.ready_task_ids == ["example_task_A", "example_task_B"]
    assert graph.stages == [["example_task_A", "example_task_B"]]
    assert graph.edges == []


# 3 & 4. shared prerequisite / duplicated tasks are deduplicated ----------------------
def test_shared_prerequisite_deduplicated():
    p = planner([task("example_shared"), task("example_task_A", ["goal_1"]), task("example_task_B", ["goal_2"])],
                [after("dep_a", "example_task_A", ["example_shared"]),
                 after("dep_b", "example_task_B", ["example_shared"])])
    graph = p.create_journey(["goal_1", "goal_2", "goal_1"])
    assert [n.id for n in graph.nodes].count("example_shared") == 1
    assert graph.node("example_shared").intents == ["goal_1", "goal_2"]
    assert len(graph.edges) == 2


def test_duplicate_identical_records_merge_but_conflicts_warn():
    a = task("example_task_A", ["goal_1"])
    graph = JourneyPlanner(catalog([a, a])).create_journey(["goal_1"])
    assert len(graph.nodes) == 1 and not any(w.code == "conflicting_record" for w in graph.warnings)
    conflict = task("example_task_A", ["goal_1"], status=U)
    graph = JourneyPlanner(catalog([a, conflict])).create_journey(["goal_1"])
    assert len(graph.nodes) == 1
    assert any(w.code == "conflicting_record" for w in graph.warnings)


def test_distinct_tasks_with_different_conditions_are_preserved():
    p = planner([task("example_task_renter", ["goal_1"], applicability=eq("x.renting", True)),
                 task("example_task_owner", ["goal_1"], applicability=eq("x.renting", False))])
    graph = p.create_journey(["goal_1"], {"x.renting": True})
    assert statuses(graph) == {"example_task_owner": NA, "example_task_renter": R}


# 5. sequential dependencies -----------------------------------------------------------
def test_sequential_chain_unlocks_one_step_at_a_time():
    p = planner([task("example_1"), task("example_2"), task("example_3", ["goal_1"])],
                [after("d12", "example_2", ["example_1"]), after("d23", "example_3", ["example_2"])])
    graph = p.create_journey(["goal_1"])
    assert statuses(graph) == {"example_1": R, "example_2": B, "example_3": B}
    assert graph.stages == [["example_1"], ["example_2"], ["example_3"]]
    graph = p.complete_task(graph, "example_1")
    assert statuses(graph) == {"example_1": C, "example_2": R, "example_3": B}
    assert graph.stages == [["example_2"], ["example_3"]]


# 7. conditional applicability & conditional dependency ---------------------------------
def test_conditional_dependency_only_applies_when_condition_true():
    p = planner([task("example_lease"), task("example_target", ["goal_1"])],
                [after("dep_cond", "example_target", ["example_lease"], condition=eq("x.renting", True))])
    owner = p.create_journey(["goal_1"], {"x.renting": False})
    assert statuses(owner) == {"example_lease": NA, "example_target": R}
    assert owner.node("example_lease").blocking_reasons[0].code == "not_required"
    assert owner.edges[0].active.value == "false"
    renter = p.update_facts(owner, {"x.renting": True})
    assert statuses(renter) == {"example_lease": R, "example_target": B}
    unknown = p.forget_facts(renter, ["x.renting"])
    assert unknown.status_of("example_target") is N
    assert unknown.node("example_target").missing_facts == ["x.renting"]


# 8 & 9. missing facts and three-valued logic ------------------------------------------
def test_missing_fact_produces_question_not_false():
    p = planner([task("example_task_A", ["goal_1"], applicability=eq("x.flag", True))], facts=[bool_fact("x.flag")])
    graph = p.create_journey(["goal_1"])
    assert graph.status_of("example_task_A") is N
    assert [(m.fact_id, m.blocking, m.needed_by) for m in graph.missing_facts] == [("x.flag", True, ["example_task_A"])]
    assert graph.missing_facts[0].question == "Question about x.flag?"
    assert p.update_facts(graph, {"x.flag": False}).status_of("example_task_A") is NA
    assert p.update_facts(graph, {"x.flag": True}).status_of("example_task_A") is R


def test_fact_requirement_three_valued():
    p = planner([task("example_task_A", ["goal_1"])], [needs("dep_doc", "example_task_A", eq("doc.passport", True))])
    assert p.create_journey(["goal_1"]).status_of("example_task_A") is N
    blocked = p.create_journey(["goal_1"], {"doc.passport": False})
    assert blocked.status_of("example_task_A") is B
    reason = blocked.node("example_task_A").blocking_reasons[0]
    assert (reason.code, reason.dependency_id, reason.fact_ids) == ("requirement_not_met", "dep_doc", ["doc.passport"])
    assert p.create_journey(["goal_1"], {"doc.passport": True}).status_of("example_task_A") is R


def test_document_requirement_compiles_to_fact_dependency():
    doc = DocumentRequirement(fact="doc.certificate", label="Certificate", verification_status=V)
    p = planner([task("example_task_A", ["goal_1"], documents=[doc])])
    graph = p.create_journey(["goal_1"])
    assert graph.status_of("example_task_A") is N
    assert graph.node("example_task_A").evaluations[0].dependency_id == "example_task_A#doc:doc.certificate"
    assert p.update_facts(graph, {"doc.certificate": True}).status_of("example_task_A") is R


# 10. AND / OR prerequisites ------------------------------------------------------------
def _alternatives(mode):
    return planner([task("example_alt_1"), task("example_alt_2", applicability=eq("x.alt2", True)),
                    task("example_target", ["goal_1"])],
                   [after("dep_alt", "example_target", ["example_alt_1", "example_alt_2"], mode=mode)])


def test_any_of_needs_only_one_alternative():
    p = _alternatives(PrerequisiteMode.ANY_OF)
    graph = p.create_journey(["goal_1"], {"x.alt2": True})
    assert graph.status_of("example_target") is B
    reason = graph.node("example_target").blocking_reasons[0]
    assert reason.prerequisite_ids == ["example_alt_1", "example_alt_2"]
    assert p.complete_task(graph, "example_alt_2").status_of("example_target") is R


def test_all_of_needs_every_applicable_prerequisite():
    p = _alternatives(PrerequisiteMode.ALL_OF)
    graph = p.complete_task(p.create_journey(["goal_1"], {"x.alt2": True}), "example_alt_2")
    assert graph.status_of("example_target") is B
    assert graph.node("example_target").blocking_reasons[0].prerequisite_ids == ["example_alt_1"]
    # a not-applicable prerequisite does not block an all_of dependency
    graph = p.update_facts(p.create_journey(["goal_1"]), {"x.alt2": False})
    assert p.complete_task(graph, "example_alt_1").status_of("example_target") is R


def test_any_of_with_no_applicable_alternative_blocks():
    p = planner([task("example_alt", applicability=eq("x.alt", True)), task("example_target", ["goal_1"])],
                [after("dep_alt", "example_target", ["example_alt"], mode=PrerequisiteMode.ANY_OF)])
    graph = p.create_journey(["goal_1"], {"x.alt": False})
    assert graph.node("example_target").blocking_reasons[0].code == "no_applicable_alternative"


# 11-13. completion and fact updates ----------------------------------------------------
def test_complete_task_and_preserved_across_recalculation():
    p = planner([task("example_task_A", ["goal_1"]), task("example_task_B", ["goal_2"],
                                                          applicability=eq("x.flag", True))])
    graph = p.complete_task(p.create_journey(["goal_1", "goal_2"]), "example_task_A")
    assert graph.status_of("example_task_A") is C
    graph = p.update_facts(graph, {"x.flag": True})
    assert graph.status_of("example_task_A") is C            # preserved
    graph = p.set_intents(graph, ["goal_2"])
    assert [n.id for n in graph.nodes] == ["example_task_B"]
    graph = p.set_intents(graph, ["goal_1", "goal_2"])
    assert graph.status_of("example_task_A") is C            # remembered when goal returns
    assert p.uncomplete_task(graph, "example_task_A").status_of("example_task_A") is R


def test_completed_task_that_becomes_not_applicable():
    p = planner([task("example_task_A", ["goal_1"], applicability=eq("x.flag", True))])
    graph = p.complete_task(p.create_journey(["goal_1"], {"x.flag": True}), "example_task_A")
    graph = p.update_facts(graph, {"x.flag": False})
    assert graph.status_of("example_task_A") is NA
    assert any(w.code == "completed_task_not_applicable" for w in graph.warnings)
    assert "example_task_A" in graph.context.completed_task_ids


def test_blocked_becomes_ready_when_prerequisite_needs_info_resolves():
    p = planner([task("example_task_A", applicability=eq("x.flag", True)), task("example_task_B", ["goal_1"])],
                [after("dep_001", "example_task_B", ["example_task_A"])])
    graph = p.create_journey(["goal_1"])
    assert statuses(graph) == {"example_task_A": N, "example_task_B": B}
    assert graph.node("example_task_B").blocking_reasons[0].code == "prerequisite_needs_info"
    assert statuses(p.update_facts(graph, {"x.flag": False})) == {"example_task_A": NA, "example_task_B": R}


def test_complete_unknown_task_raises_and_invalid_fact_rejected():
    p = planner([task("example_task_A", ["goal_1"])], facts=[bool_fact("x.flag")])
    graph = p.create_journey(["goal_1"])
    with pytest.raises(UnknownTaskError):
        p.complete_task(graph, "not_in_graph")
    with pytest.raises(InvalidFactError):
        p.update_facts(graph, {"x.flag": "yes"})


def test_apply_action_dispatch():
    p = planner([task("example_task_A", ["goal_1"])])
    graph = p.apply_action(p.create_journey(["goal_1"]), {"action": "complete_task", "task_id": "example_task_A"})
    assert graph.status_of("example_task_A") is C
    with pytest.raises(ValueError):
        p.apply_action(graph, {"action": "drop_database"})


# 14. cycles -----------------------------------------------------------------------------
def test_cycle_detected_and_reported_without_recursion():
    p = planner([task("example_x", ["goal_1"]), task("example_y"), task("example_z")],
                [after("dxy", "example_x", ["example_y"]), after("dyz", "example_y", ["example_z"]),
                 after("dzx", "example_z", ["example_x"])])
    graph = p.create_journey(["goal_1"])
    assert graph.cycles == [["example_x", "example_y", "example_z"]]
    assert any(w.code == "dependency_cycle" for w in graph.warnings)
    assert all(n.status is B for n in graph.nodes)
    assert {r.code for n in graph.nodes for r in n.blocking_reasons} == {"dependency_cycle"}
    assert all(e.cyclic for e in graph.edges)


# 15-16. unknown intents and missing records -----------------------------------------------
def test_unknown_intent_is_reported_gracefully():
    p = planner([task("example_task_A", ["goal_1"])])
    graph = p.create_journey(["goal_1", "teleportation_permit"])
    assert graph.intents == ["goal_1"] and graph.unsupported_intents == ["teleportation_permit"]
    assert any(w.code == "unsupported_intent" and w.intent == "teleportation_permit" for w in graph.warnings)
    empty = p.create_journey(["teleportation_permit"])
    assert empty.nodes == [] and empty.intents == []


def test_missing_task_service_and_source_records():
    p = planner([task("example_task_A", ["goal_1"], service="example_service_missing")],
                [after("dep_001", "example_task_A", ["example_task_missing"])], sources=[])
    graph = p.create_journey(["goal_1"])
    codes = {w.code for w in graph.warnings}
    assert {"missing_task_record", "missing_service_record", "missing_source_record"} <= codes
    missing = graph.node("example_task_missing")
    assert missing.task is None and missing.status is B
    assert graph.status_of("example_task_A") is B
    # the user can confirm the unknown prerequisite themselves
    graph = p.complete_task(graph, "example_task_missing")
    assert graph.status_of("example_task_A") is R


# 17. unverified dependencies are advisory ---------------------------------------------------
def test_unverified_dependency_never_blocks():
    p = planner([task("example_task_A"), task("example_task_B", ["goal_1"])],
                [after("dep_unverified", "example_task_B", ["example_task_A"], status=U),
                 needs("dep_unverified_fact", "example_task_B", eq("x.doc", True), status=U)])
    graph = p.create_journey(["goal_1"], {"x.doc": False})
    assert graph.status_of("example_task_B") is R
    assert graph.node("example_task_B").blocking_reasons == []
    assert {w.dependency_id for w in graph.warnings if w.code == "unverified_dependency"} == {
        "dep_unverified", "dep_unverified_fact"}
    assert graph.edges[0].enforced is False


def test_unverified_task_applicability_is_not_proof_of_not_applicable():
    p = planner([task("example_task_A", ["goal_1"], applicability=eq("x.flag", True), status=U)])
    graph = p.create_journey(["goal_1"], {"x.flag": False})
    assert graph.status_of("example_task_A") is R
    assert {"unverified_task", "unverified_applicability"} <= {w.code for w in graph.warnings}


def test_strict_policy_does_not_enforce_synthetic_rules():
    tasks = [task("example_task_A", status=S), task("example_task_B", ["goal_1"], status=S)]
    deps = [after("dep_syn", "example_task_B", ["example_task_A"], status=S)]
    dev = JourneyPlanner(catalog(tasks, deps)).create_journey(["goal_1"])
    assert dev.status_of("example_task_B") is B
    assert any(w.code == "synthetic_rules_in_use" for w in dev.warnings)
    strict = JourneyPlanner(catalog(tasks, deps), EnginePolicy.strict()).create_journey(["goal_1"])
    assert strict.status_of("example_task_B") is R


def test_related_services_never_become_edges():
    from journey_engine import ServiceDefinition
    services = [ServiceDefinition(id="example_service_A", title="A", provider="P", category="c",
                                  related_service_ids=["example_service_B"], verification_status=V),
                ServiceDefinition(id="example_service_B", title="B", provider="P", category="c", verification_status=V)]
    p = planner([task("example_task_A", ["goal_1"]), task("example_task_B", ["goal_1"], service="example_service_B")],
                services=services)
    assert p.create_journey(["goal_1"]).edges == []


# functional wrapper & illustrative journeys ----------------------------------------------
def test_build_journey_wrapper():
    graph = build_journey(intents=["goal_1"], user_facts={}, service_provider=catalog([task("example_t", ["goal_1"])]))
    assert graph.ready_task_ids == ["example_t"]


@pytest.mark.parametrize("name", sorted(ILLUSTRATIVE_JOURNEYS))
def test_illustrative_journeys_are_consistent(name):
    spec = ILLUSTRATIVE_JOURNEYS[name]
    graph = JourneyPlanner(fixture_catalog()).create_journey(spec["intents"], spec["facts"])
    assert graph.intents == sorted(spec["intents"]) and graph.unsupported_intents == []
    assert graph.cycles == []
    assert graph.ready_task_ids, "every illustrative journey should have a first step"
    assert any(w.code == "synthetic_rules_in_use" for w in graph.warnings)
    for node in graph.nodes:
        if node.status is B:
            assert node.blocking_reasons and all(r.explanation for r in node.blocking_reasons)


def test_resident_moving_home_skips_residency_prerequisites():
    spec = ILLUSTRATIVE_JOURNEYS["resident_moving_home"]
    p = JourneyPlanner(fixture_catalog())
    graph = p.create_journey(spec["intents"], spec["facts"])
    assert graph.status_of("syn.residency.qid_collection") is NA     # already has a QID
    assert graph.ready_task_ids == ["syn.housing.lease_registration"]
    for step in ["syn.housing.lease_registration", "syn.housing.utilities_connection", "syn.housing.national_address"]:
        graph = p.complete_task(graph, step)
    assert graph.ready_task_ids == ["syn.health.change_center"]


def test_homeowner_uses_ownership_alternative():
    spec = ILLUSTRATIVE_JOURNEYS["homeowner_family_arrival"]
    p = JourneyPlanner(fixture_catalog())
    graph = p.create_journey(spec["intents"], {**spec["facts"], "documents.marriage_certificate_attested": True})
    assert graph.status_of("syn.housing.lease_registration") is NA
    assert graph.status_of("syn.family.visa_application") is B
    graph = p.complete_task(graph, "syn.housing.ownership_record")
    assert graph.status_of("syn.family.visa_application") is R
    assert "syn.health.health_card_request" in graph.ready_task_ids
