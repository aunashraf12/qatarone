"""Multi-intent planning session: NLU -> goals -> journey graph -> clarifying questions.

All state is a plain JSON-serialisable dict (kept in the Gradio ``gr.State``):

    {"goals": [...], "facts": {...}, "completed": [...], "skipped": [...],
     "history": [{"fact", "value"}], "pending": Question | None, "nlu": {...}}

Task statuses always come from ``journey_engine`` running in STRICT policy over the
official knowledge-base catalog: only verified, evidence-backed prerequisites can
block, and nothing here creates requirements.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Optional

from .clarify import ClarificationManager, parse_yes_no, split_correction
from .nlu import DetectedIntent, NLUProvider, OfflineNLUProvider, ServiceCandidate

REMOVE = r"\b(don'?t need|do not need|no longer need|remove|drop|forget about|skip the)\b|لا أحتاج|لا احتاج|الغ|احذف"


@lru_cache(maxsize=1)
def default_planner():
    from journey_engine import EnginePolicy, JourneyPlanner
    from journey_engine.knowledge_provider import knowledge_catalog
    return JourneyPlanner(knowledge_catalog(), EnginePolicy.strict())


@lru_cache(maxsize=1)
def default_nlu() -> NLUProvider:
    return OfflineNLUProvider()


def _option(c: ServiceCandidate) -> dict[str, Any]:
    return {"service_id": c.service_id, "title": c.title, "title_ar": c.title_ar, "agency": c.agency,
            "intent_id": c.intent_id, "verification_status": c.verification_status, "catalog_only": c.catalog_only}


def _goal(key: str, intent: DetectedIntent) -> dict[str, Any]:
    chosen = intent.selected
    return {"key": key, "clause": intent.clause, "status": intent.status, "confidence": intent.confidence,
            "service_id": chosen.service_id if chosen else None, "intent_id": chosen.intent_id if chosen else None,
            "title": chosen.title if chosen else None, "agency": chosen.agency if chosen else None,
            "verification_status": chosen.verification_status if chosen else None,
            "options": [_option(c) for c in intent.candidates]}


class PlanningSession:
    def __init__(self, nlu: Optional[NLUProvider] = None, planner=None, clarifier: Optional[ClarificationManager] = None):
        self.nlu = nlu or default_nlu()
        self.planner = planner or default_planner()
        self.clarifier = clarifier or ClarificationManager()

    # ------------------------------------------------------------------ entry
    @staticmethod
    def is_multi_intent(result, legacy_intent: Optional[str]) -> bool:
        """Two or more distinct service goals. Legacy guided journeys keep single-topic messages
        ("I own my new home and I'm moving") unless two different service subjects are named."""
        if len(result.service_intents) < 2:
            return False
        subjects = {k for k in result.entities if k != "action"}
        return legacy_intent in (None, "unsupported") or len(subjects) >= 2

    def start(self, result) -> dict[str, Any]:
        session = {"goals": [], "facts": {}, "completed": [], "skipped": [], "history": [], "pending": None,
                   "notices": [], "nlu": {"provider": result.provider, "method": result.method,
                                         "confidence": result.confidence, "language": result.language}}
        self._add_intents(session, result.intents)
        self._apply_facts(session, result.facts)
        return session

    # ------------------------------------------------------------------ turns
    def handle(self, message: str, session: dict[str, Any]) -> dict[str, Any]:
        """Apply one user message. Returns the updated session (caller renders it)."""
        session["notices"] = []
        corrected, rest = split_correction(message)
        pending = session.get("pending")
        if corrected and session["history"]:
            value = parse_yes_no(rest)
            if value is not None:
                last = session["history"][-1]["fact"]
                old = session["facts"].get(last)
                self._apply_facts(session, {last: value})
                session["notices"].append(f"Updated your earlier answer ({'yes' if old else 'no'} → {'yes' if value else 'no'}).")
                return session
        if pending:
            outcome = self.clarifier.interpret(pending, rest if corrected else message)
            if outcome:
                self._apply_answer(session, pending, outcome)
                return session
        result = self.nlu.analyze(message)
        removed = self._remove_goals(session, message) if re.search(REMOVE, message, re.I) else []
        if not removed:
            self._add_intents(session, result.intents)
        if result.facts:
            changed = {k: v for k, v in result.facts.items() if k in session["facts"] and session["facts"][k] != v}
            self._apply_facts(session, result.facts)
            if changed:
                session["notices"].append("Updated earlier answers from your message.")
        if not (removed or result.intents or result.facts):
            session["notices"].append("I couldn't match that to a goal or an answer. Reply to the question, "
                                      "name another service, or say “not sure” to skip it.")
        return session

    def set_completed(self, session: dict[str, Any], task_ids: list[str]) -> dict[str, Any]:
        graph = self.graph(session)
        allowed = {n.id for n in graph.nodes} if graph else set()
        session["completed"] = sorted({t for t in task_ids if t in allowed})
        return session

    # ------------------------------------------------------------------ graph
    def goal_intents(self, session: dict[str, Any]) -> list[str]:
        return [g["intent_id"] for g in session["goals"] if g["status"] == "resolved" and g["intent_id"]]

    def graph(self, session: dict[str, Any]):
        intents = self.goal_intents(session)
        if not intents:
            return None
        return self.planner.create_journey(intents, session["facts"], session["completed"])

    def refresh(self, session: dict[str, Any]):
        """Recompute the graph and the next question; returns (session, graph)."""
        graph = self.graph(session)
        question = self.clarifier.next_question(session, graph)
        session["pending"] = question.to_dict() if question else None
        return session, graph

    # ------------------------------------------------------------------ internals
    def _add_intents(self, session: dict[str, Any], intents: list[DetectedIntent]) -> None:
        active = [g for g in session["goals"] if g["status"] not in ("removed", "duplicate", "unresolved")]
        known = {g["service_id"] for g in active if g["service_id"]}
        known |= {tuple(o["service_id"] for o in g["options"]) for g in active if g["status"] == "ambiguous"}
        for intent in intents:
            key = intent.selected.service_id if intent.selected else tuple(c.service_id for c in intent.candidates)
            if key and key in known:
                continue
            # Re-requesting a removed goal brings it back rather than adding a duplicate.
            revived = next((g for g in session["goals"] if g["status"] == "removed" and intent.selected
                            and g["service_id"] == intent.selected.service_id), None)
            if revived:
                revived["status"] = "resolved"
                known.add(key)
                continue
            known.add(key)
            session["goals"].append(_goal(f"g{len(session['goals']) + 1}", intent))

    def _apply_facts(self, session: dict[str, Any], facts: dict[str, Any]) -> None:
        provider = self.planner.provider
        for fact_id, value in facts.items():
            if provider.get_fact_definition(fact_id) is None:
                continue
            session["facts"][fact_id] = value
            session["skipped"] = [s for s in session["skipped"] if s != fact_id]
            session["history"].append({"fact": fact_id, "value": value})

    def _apply_answer(self, session: dict[str, Any], question: dict[str, Any], outcome) -> None:
        kind, value = outcome
        if question["kind"] == "choose_service":
            goal = next(g for g in session["goals"] if g["key"] == question["key"])
            if kind == "answer":
                chosen = next(o for o in goal["options"] if o["service_id"] == value)
                if any(g["service_id"] == chosen["service_id"] for g in session["goals"] if g is not goal):
                    goal["status"] = "duplicate"
                else:
                    goal.update(status="resolved", service_id=chosen["service_id"], intent_id=chosen["intent_id"],
                                title=chosen["title"], agency=chosen["agency"],
                                verification_status=chosen["verification_status"], confidence=1.0)
            else:  # "none" or "skip": keep the request visible, but do not plan a guessed service
                goal["status"] = "unresolved"
            return
        if kind == "answer":
            self._apply_facts(session, {question["key"]: value})
        else:
            session["skipped"].append(question["key"])

    def _remove_goals(self, session: dict[str, Any], message: str) -> list[str]:
        from knowledge_base.textutil import tokenize
        words = set(tokenize(message)) - {"need", "remov", "drop", "longer", "anymore", "don't", "forget"}
        removed = []
        for goal in session["goals"]:
            label = " ".join(filter(None, [goal.get("title"), goal["clause"]]))
            if goal["status"] != "removed" and words & set(tokenize(label)):
                goal["status"] = "removed"
                removed.append(goal["title"] or goal["clause"])
        if removed:
            session["notices"].append("Removed: " + ", ".join(removed) + ".")
        return removed
