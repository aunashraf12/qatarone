"""Bridges between the existing QatarOne prototype and the journey engine.

The existing app (``agent.process_message`` -> single intent + boolean facts)
is unchanged. These helpers let it, or any future API, consume the engine:

* ``journey_from_agent_state(state)`` – map the existing agent ``state`` dict.
* ``journey_from_message(text)`` – offline multi-intent keyword extraction
  (no Hugging Face call) that reuses ``agent.local_extract``.
* ``journey_markdown(graph)`` – a Markdown rendering in the style of the
  current plan panel.

Extraction here is deliberately conservative: it records only facts the user
explicitly states and never infers eligibility.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .models import JourneyGraph, TaskStatus
from .planner import JourneyPlanner

#: Existing single-intent ids -> engine goals.
LEGACY_INTENT_MAP = {
    "move_home": ["housing_setup"],
    "new_health_card": ["health_card"],
    "change_health_center": ["health_center_change"],
}

#: Existing boolean fact names -> engine fact ids (only where meaning matches).
LEGACY_FACT_MAP = {
    "renting": "housing.renting",
    "has_health_card": "health.has_health_card",
}

_INTENT_PATTERNS = {
    "residency_setup": [r"\bresiden(cy|ce permit)\b", r"\bqid\b", r"\bqatar id\b", r"\bjust arrived\b",
                        r"\barrived in qatar\b", r"إقامة", r"البطاقة الشخصية"],
    "housing_setup": [r"\brent(ed|ing)? (an? )?(apartment|flat|villa|house)\b", r"\bmov(e|ing) (home|house)\b",
                      r"\bnew (home|apartment|flat)\b", r"\btenancy\b", r"\blease\b", r"\bnational address\b",
                      r"\bkahramaa\b", r"\belectricity\b", r"سكن", r"إيجار"],
    "family_sponsorship": [r"\bbring my (wife|husband|spouse|family|children|kids)\b", r"\bfamily (visa|residence)\b",
                           r"\bsponsor my\b", r"\bspouse\b", r"زوجتي", r"عائلتي"],
    "vehicle_registration": [r"\bregister (a|my|the) (car|vehicle)\b", r"\b(car|vehicle) registration\b",
                             r"\bbuy(ing)? a (car|vehicle)\b", r"\bbought a (new |used )?(car|vehicle)\b", r"سيارة"],
    "health_card": [r"\bhealth card\b", r"بطاقة صحية"],
    "health_center_change": [r"\bhealth cent(er|re)\b", r"\bchange (my )?(clinic|phcc)\b", r"مركز صحي"],
}

_FACT_PATTERNS: list[tuple[str, str, Any]] = [
    (r"\b(i (already )?have|i hold) (a |my )?(qid|qatar id)\b", "residency.has_qid", True),
    (r"\b(don'?t|do not) have (a |my )?(qid|qatar id)( yet)?\b", "residency.has_qid", False),
    (r"\bno (qid|qatar id) yet\b", "residency.has_qid", False),
    (r"\bfor work\b|\bmy employer\b", "residency.basis", "employment"),
    (r"\bbring my (wife|husband|spouse)\b", "family.spouse_joining", True),
    (r"\b(don'?t|do not) own a (car|vehicle)\b|\bno (car|vehicle)\b", "vehicle.owns_vehicle", False),
    (r"\bbought a (new |used )?(car|vehicle)\b", "vehicle.owns_vehicle", True),
    (r"\b(used|second[- ]hand) (car|vehicle)\b", "vehicle.purchase_type", "used"),
    (r"\bbrand[- ]new (car|vehicle)\b|\bnew (car|vehicle)\b", "vehicle.purchase_type", "new"),
    (r"\bi (already )?have a (valid )?(phcc )?health card\b", "health.has_health_card", True),
]


def detect_intents(message: str) -> list[str]:
    """Every goal mentioned in ``message`` (multi-intent), sorted."""
    lower = message.lower()
    found = {intent for intent, patterns in _INTENT_PATTERNS.items() if any(re.search(p, lower) for p in patterns)}
    from agent import local_extract  # existing single-intent fallback
    found.update(LEGACY_INTENT_MAP.get(local_extract(message).get("intent"), []))
    return sorted(found)


def detect_facts(message: str) -> dict[str, Any]:
    """Explicitly stated facts only. Reuses ``agent.local_extract`` for renting."""
    lower = message.lower()
    from agent import local_extract
    facts = map_legacy_facts(local_extract(message).get("facts", {}))
    for pattern, fact_id, value in _FACT_PATTERNS:
        if re.search(pattern, lower):
            facts[fact_id] = value
    if facts.get("vehicle.purchase_type") and "vehicle.owns_vehicle" not in facts:
        facts["vehicle.owns_vehicle"] = True
    return dict(sorted(facts.items()))


def map_legacy_facts(facts: dict[str, Any]) -> dict[str, Any]:
    return {LEGACY_FACT_MAP[k]: v for k, v in facts.items() if k in LEGACY_FACT_MAP and type(v) is bool}


def default_planner() -> JourneyPlanner:
    from .knowledge_provider import knowledge_catalog
    from .planner import EnginePolicy
    return JourneyPlanner(knowledge_catalog(), EnginePolicy.strict())


def journey_from_message(message: str, planner: Optional[JourneyPlanner] = None) -> JourneyGraph:
    planner = planner or default_planner()
    return planner.create_journey(detect_intents(message), detect_facts(message))


def journey_from_agent_state(state: dict[str, Any], planner: Optional[JourneyPlanner] = None) -> JourneyGraph:
    """Build a journey from the existing ``agent.process_message`` state."""
    planner = planner or default_planner()
    intents = LEGACY_INTENT_MAP.get(state.get("intent") or "", [])
    return planner.create_journey(intents, map_legacy_facts(state.get("facts", {})))


_LABELS = {
    TaskStatus.READY: "Ready to start", TaskStatus.BLOCKED: "Waiting on earlier steps",
    TaskStatus.NEEDS_INFO: "Need more information", TaskStatus.COMPLETED: "Completed",
}


def journey_markdown(graph: JourneyGraph) -> str:
    """Markdown summary suitable for the existing Gradio plan panel."""
    lines = ["### Your combined Qatar journey"]
    if any(w.code == "synthetic_rules_in_use" for w in graph.warnings):
        lines.append("*Illustrative ordering for development — not official requirements.*")
    titles = {n.id: (n.task.title if n.task else n.id) for n in graph.nodes}
    for status in (TaskStatus.READY, TaskStatus.NEEDS_INFO, TaskStatus.BLOCKED, TaskStatus.COMPLETED):
        group = [n for n in graph.nodes if n.status is status]
        if not group:
            continue
        lines.append(f"\n**{_LABELS[status]}**")
        for node in group:
            detail = ""
            if node.blocking_reasons:
                waits = sorted({titles.get(p, p) for r in node.blocking_reasons for p in r.prerequisite_ids})
                detail = f" — after: {', '.join(waits)}" if waits else ""
            lines.append(f"- {titles[node.id]}{detail}")
    if graph.missing_facts:
        lines.append("\n**Questions to tailor your plan**")
        lines.extend(f"- {m.question}" for m in graph.missing_facts if m.blocking)
    if graph.unsupported_intents:
        lines.append("\n*Not yet supported: " + ", ".join(graph.unsupported_intents) + "*")
    return "\n".join(lines)
