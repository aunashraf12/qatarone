"""Feature 4: intelligent multi-intent planning (offline NLU, clarification, graph, Gradio rendering).

Runs against the real committed knowledge base and the strict journey engine; no network or model.
"""
import socket

import pytest

from agent import process_message
from planning.clarify import ClarificationManager
from planning.nlu import NLUProvider, NLUResult, OfflineNLUProvider
from planning.render import compose_reply, render_journey_html
from planning.session import PlanningSession
from workflows import new_state

ACCEPTANCE = "I need to renew my QID and health card"
HEALTH_CARD = "svc.request-to-renew-health-card"
QID_REACTIVATE = "svc.reactivate-residence-permit-based-on-qid"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def planning():
    return PlanningSession()


def turn(planning, session, message):
    session = planning.handle(message, session)
    return planning.refresh(session)


# ---------------------------------------------------------------------- NLU
def test_nlu_provider_contract_and_honest_labelling(planning):
    assert isinstance(planning.nlu, NLUProvider)
    result = planning.nlu.analyze(ACCEPTANCE)
    assert isinstance(result, NLUResult)
    assert "not an AI model" in result.method
    assert result.language == "en"
    assert set(result.entities) >= {"qid", "health_card", "action"}
    assert 0 < result.confidence < 1
    assert result.to_dict()["provider"] == "offline-catalog-search"


def test_acceptance_detects_two_distinct_intents(planning):
    result = planning.nlu.analyze(ACCEPTANCE)
    assert len(result.service_intents) == 2
    qid, card = result.service_intents
    # The shared verb "renew" is carried to the verb-less clause "health card".
    assert card.status == "resolved" and card.selected.service_id == HEALTH_CARD
    # "renew my QID" genuinely matches several official services: reported, not guessed.
    assert qid.status == "ambiguous"
    assert QID_REACTIVATE in [c.service_id for c in qid.candidates]
    assert all(c.intent_id for c in qid.candidates)


def test_facts_are_explicit_only(planning):
    assert planning.nlu.analyze(ACCEPTANCE).facts == {}            # "renew" does not imply an expired QID
    stated = planning.nlu.analyze("My QID expired, I need to renew it and also renew my driving license")
    assert stated.facts == {"kb.has_valid_qid": False}
    # "My QID expired" is a fact, not a service request; "renew it" resolves the pronoun.
    assert [i.query for i in stated.intents] == ["I need to renew QID", "renew my driving license"]


def test_arabic_service_names(planning):
    result = planning.nlu.analyze("أريد تجديد الإقامة والبطاقة الصحية")
    assert result.language == "ar"
    assert len(result.service_intents) == 2
    card = [i for i in result.intents if i.selected and i.selected.service_id == HEALTH_CARD]
    assert card, "Arabic health-card renewal should resolve to the same official service"


def test_unsupported_service_is_reported_not_guessed(planning):
    result = planning.nlu.analyze("I need to renew my spaceship permit and my health card")
    statuses = {i.clause: i.status for i in result.intents}
    assert statuses["I need to renew my spaceship permit"] == "unsupported"
    assert any("no current catalog match" in a for a in result.ambiguities)


def test_offline_provider_is_pluggable(planning):
    class FakeProvider:
        name = "fake"

        def analyze(self, message, context=None):
            return planning.nlu.analyze(message, context)

    assert isinstance(FakeProvider(), NLUProvider)
    custom = PlanningSession(nlu=FakeProvider())
    assert custom.nlu.name == "fake"


# ---------------------------------------------------------------------- dialogue
def test_acceptance_dialogue_two_workflows_in_one_journey(planning):
    session, graph = planning.refresh(planning.start(planning.nlu.analyze(ACCEPTANCE)))
    assert [n.id for n in graph.nodes] == [HEALTH_CARD]
    question = session["pending"]
    assert question["kind"] == "choose_service" and len(question["options"]) >= 2

    option = [o["value"] for o in question["options"]].index(QID_REACTIVATE) + 1
    session, graph = turn(planning, session, str(option))
    assert sorted(n.id for n in graph.nodes) == sorted([HEALTH_CARD, QID_REACTIVATE])
    statuses = {n.id: n.status.value for n in graph.nodes}
    assert statuses[QID_REACTIVATE] == "needs_info"      # verified, enforced Metrash prerequisite unknown
    assert statuses[HEALTH_CARD] == "ready"

    question = session["pending"]
    assert question["kind"] == "fact" and question["key"] == "kb.has_metrash_account" and question["blocking"]
    session, graph = turn(planning, session, "yes")
    assert {n.id: n.status.value for n in graph.nodes}[QID_REACTIVATE] == "ready"

    # Source evidence is attached and rendered as safe links.
    assert graph.sources and all(s.url is None or s.url.startswith("https://") for s in graph.sources)
    html = render_journey_html(session, graph, planning.planner.provider)
    assert "hukoomi.gov.qa" in html and 'rel="noopener noreferrer"' in html


def test_blocking_questions_come_before_advisory_and_are_not_repeated(planning):
    session, graph = planning.refresh(planning.start(planning.nlu.analyze(ACCEPTANCE)))
    option = [o["value"] for o in session["pending"]["options"]].index(QID_REACTIVATE) + 1
    session, graph = turn(planning, session, str(option))
    assert session["pending"]["blocking"] is True
    session, graph = turn(planning, session, "yes")
    advisory = session["pending"]
    assert advisory["blocking"] is False and advisory["key"] == "kb.has_valid_qid"
    session, graph = turn(planning, session, "not sure")
    assert session["pending"] is None                         # skipped: never re-asked
    assert "kb.has_valid_qid" not in session["facts"]           # and never recorded as "no"


def test_corrections_override_previous_answers(planning):
    session, _ = planning.refresh(planning.start(planning.nlu.analyze(ACCEPTANCE)))
    option = [o["value"] for o in session["pending"]["options"]].index(QID_REACTIVATE) + 1
    session, _ = turn(planning, session, str(option))
    session, graph = turn(planning, session, "yes")
    assert {n.id: n.status.value for n in graph.nodes}[QID_REACTIVATE] == "ready"
    session, graph = turn(planning, session, "actually no")
    assert session["facts"]["kb.has_metrash_account"] is False
    assert {n.id: n.status.value for n in graph.nodes}[QID_REACTIVATE] == "blocked"
    assert any("Updated your earlier answer" in n for n in session["notices"])
    # A later explicit statement also corrects facts.
    session, _ = turn(planning, session, "I have a metrash account")
    assert session["facts"]["kb.has_metrash_account"] is True


def test_none_of_these_keeps_goal_unplanned(planning):
    session, _ = planning.refresh(planning.start(planning.nlu.analyze(ACCEPTANCE)))
    session, graph = turn(planning, session, "none")
    assert [n.id for n in graph.nodes] == [HEALTH_CARD]
    html = render_journey_html(session, graph, planning.planner.provider)
    assert "Not planned" in html and "will not guess" in html


def test_add_and_remove_goals_mid_conversation(planning):
    session, _ = planning.refresh(planning.start(planning.nlu.analyze(ACCEPTANCE)))
    session, graph = turn(planning, session, "I don't need the health card anymore")
    assert HEALTH_CARD not in [n.id for n in graph.nodes] if graph else True
    session, graph = turn(planning, session, "renew my health card")
    assert HEALTH_CARD in [n.id for n in graph.nodes]
    assert sum(g["service_id"] == HEALTH_CARD for g in session["goals"]) == 1


def test_qid_renewal_does_not_require_the_valid_qid_it_produces(planning):
    result = planning.nlu.analyze("renew my driving license, and renew my residence permit for expatriates")
    session = planning.start(result)
    for goal in session["goals"]:          # pick the top option for any ambiguous goal
        if goal["status"] == "ambiguous":
            top = goal["options"][0]
            goal.update(status="resolved", service_id=top["service_id"], intent_id=top["intent_id"], title=top["title"])
    session, graph = planning.refresh(session)
    shared = [m for m in graph.missing_facts if m.fact_id == "kb.has_valid_qid"]
    assert len(shared) == 1
    assert shared[0].needed_by == ["svc.request-to-renew-driving-license"]
    assert shared[0].blocking is False                        # advisory evidence only -> never blocks
    assert all(n.status.value == "ready" for n in graph.nodes)
    html = render_journey_html(session, graph, planning.planner.provider)
    assert "Advisory" in html


def test_conflicts_and_missing_knowledge_are_flagged(planning):
    provider = planning.planner.provider
    from journey_engine.knowledge_provider import service_intent
    graph = planning.planner.create_journey([service_intent("svc.annual-registration"),
                                             service_intent(QID_REACTIVATE)])
    session = {"goals": [], "facts": {}, "completed": []}
    html = render_journey_html(session, graph, provider)
    assert "Needs verification — Official sources disagree" in html
    assert "Eligibility is not published" in html
    assert "Not published:" in html


def test_clarification_manager_interprets_answers():
    manager = ClarificationManager()
    choice = {"kind": "choose_service", "options": [{"value": "a", "label": "Renew Health Card"},
                                                    {"value": "b", "label": "Check Health Card Expiry"}]}
    assert manager.interpret(choice, "2") == ("answer", "b")
    assert manager.interpret(choice, "renew health card") == ("answer", "a")
    assert manager.interpret(choice, "none of these") == ("none", None)
    assert manager.interpret(choice, "9") is None
    fact = {"kind": "fact", "value_type": "boolean", "options": []}
    assert manager.interpret(fact, "نعم") == ("answer", True)
    assert manager.interpret(fact, "No.") == ("answer", False)
    assert manager.interpret(fact, "I'm not sure") == ("skip", None)
    assert manager.interpret(fact, "maybe tomorrow") is None


# ---------------------------------------------------------------------- app integration
def test_agent_routes_multi_intent_messages_to_journey():
    answer, plan_md, titles, state, status = process_message(ACCEPTANCE, new_state())
    assert status == "offline" and state["intent"] == "journey"
    assert "2 service goals" in answer and "not an AI model" in answer
    assert "Which one fits your situation?" in answer
    assert titles == ["Request to Renew Health Card"]
    answer, _, titles, state, _ = process_message("2", state)
    assert len(titles) == 2


def test_legacy_single_topic_flows_are_unchanged():
    _, _, _, state, _ = process_message("I own my new home and I'm moving", new_state())
    assert state["intent"] == "move_home" and state["facts"]["renting"] is False
    _, _, _, state, _ = process_message("I want to change my PHCC health center", new_state())
    assert state["intent"] == "change_health_center"


def test_gradio_checkbox_completion_recomputes_via_engine():
    import legacy_app as app
    _, _, titles, state, _ = process_message(ACCEPTANCE, new_state())
    html, state = app.update_checks(state, titles)
    assert state["journey"]["completed"] == [HEALTH_CARD]
    assert "1 of 1 tasks completed" in html
    assert app.journey_checked_titles(state) == titles
    html, state = app.update_checks(state, [])
    assert state["journey"]["completed"] == []


def test_reply_never_claims_ai_or_invents_requirements(planning):
    session, graph = planning.refresh(planning.start(planning.nlu.analyze(ACCEPTANCE)))
    reply = compose_reply(session, graph, planning.planner.provider, first=True)
    assert "not an AI model" in reply
    assert "AI-generated" not in reply
