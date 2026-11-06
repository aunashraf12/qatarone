"""End-to-end demonstration: ``python -m journey_engine.demo [--json | --schema]``.

Walks one illustrative multi-intent journey through: creation, a missing fact
being supplied, a prerequisite being completed, and the recalculated output.
Runs fully offline with synthetic fixtures (no Hugging Face token needed).
"""
from __future__ import annotations

import json
import sys

from .integration import default_planner, detect_facts, detect_intents
from .models import JourneyGraph
from .serializer import json_schema, to_json

MESSAGE = ("I just arrived in Qatar for work, rented an apartment in Lusail, need to sort out my residency "
           "documents, want to bring my wife next month, and also need to register a car.")


def _show(title: str, graph: JourneyGraph) -> None:
    print(f"\n=== {title} ===")
    for node in graph.nodes:
        extra = ""
        waiting = sorted({p for r in node.blocking_reasons for p in r.prerequisite_ids})
        if waiting:
            extra = " <- waiting on " + ", ".join(waiting)
        if node.missing_facts:
            extra += " ? needs " + ", ".join(node.missing_facts)
        print(f"  [{node.status.value:<14}] {node.id}{extra}")
    print("  ready now (parallel):", ", ".join(graph.ready_task_ids) or "-")
    blocking_questions = [m.fact_id for m in graph.missing_facts if m.blocking]
    print("  questions:", ", ".join(blocking_questions) or "-")


def main(argv: list[str]) -> None:
    if "--schema" in argv:
        print(json.dumps(json_schema(), indent=2, sort_keys=True))
        return
    from .fixtures import fixture_catalog
    from .planner import JourneyPlanner
    planner = JourneyPlanner(fixture_catalog())
    intents, facts = detect_intents(MESSAGE), detect_facts(MESSAGE)
    print("User:", MESSAGE)
    print("Detected goals:", intents)
    print("Stated facts:", facts)

    graph = planner.create_journey(intents, facts)
    _show("1. Initial journey", graph)

    graph = planner.update_facts(graph, {"residency.has_qid": False, "vehicle.owns_vehicle": True,
                                         "vehicle.purchase_type": "new"})
    _show("2. User: 'No QID yet; I'm buying a new car'", graph)

    graph = planner.complete_task(graph, "syn.residency.medical_exam")
    graph = planner.complete_task(graph, "syn.residency.biometrics")
    _show("3. User completes the medical exam and biometrics", graph)

    if "--json" in argv:
        print("\n=== Frontend JSON ===")
        print(to_json(graph))
    for warning in graph.warnings:
        print(f"\nWARNING [{warning.code}] {warning.message}")


if __name__ == "__main__":
    main(sys.argv[1:])
