"""Stable JSON contract for frontends (React Flow compatible).

The payload models below ARE the contract; ``docs/journey_graph.schema.json``
is generated from them (``python -m journey_engine.demo --schema``) and a
test fails if the two drift. Output is deterministic: lists are sorted and the
same graph always serializes to the same bytes.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict

from .models import (
    BlockingReason, DependencyEvaluation, FactValue, JourneyGraph, JourneyWarning, MissingFact,
    SourceReference, TaskStatus,
)

SCHEMA_VERSION = "1.0.0"
X_SPACING, Y_SPACING = 320, 140


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Position(_Payload):
    x: int
    y: int


class NodeData(_Payload):
    label: str
    description: str
    status: TaskStatus
    service_id: Optional[str]
    service_title: Optional[str]
    provider: Optional[str]
    category: Optional[str]
    service_url: Optional[str]
    intents: list[str]
    is_goal: bool
    stage: int
    verification_status: Optional[str]
    record_found: bool
    blocking_reasons: list[BlockingReason]
    missing_facts: list[str]
    requirements: list[DependencyEvaluation]
    warnings: list[JourneyWarning]
    source_ids: list[str]
    #: Actions the UI may offer for this node (``complete_task`` / ``uncomplete_task``).
    actions: list[str]


class FlowNode(_Payload):
    id: str
    type: str  # "service_task" | "missing_record"
    position: Position
    data: NodeData


class EdgeData(_Payload):
    dependency_id: str
    mode: str          # "all_of" | "any_of" (alternatives share dependency_id)
    enforced: bool     # False => advisory only (unverified)
    verification_status: str
    active: str        # "true" | "false" | "unknown" (dependency's gating condition)
    satisfied: Optional[bool]  # null when the prerequisite is not applicable
    cyclic: bool
    explanation: str
    source_ids: list[str]


class FlowEdge(_Payload):
    id: str
    source: str
    target: str
    type: str  # always "prerequisite"
    data: EdgeData


class Summary(_Payload):
    total: int
    ready: int
    blocked: int
    needs_info: int
    completed: int
    not_applicable: int


class Question(_Payload):
    fact_id: str
    text: str
    value_type: str
    options: Optional[list[str]]
    blocking: bool


class JourneyStateSnapshot(_Payload):
    """Everything needed to rebuild the journey (persist this)."""

    journey_id: str
    requested_intents: list[str]
    facts: dict[str, FactValue]
    completed_task_ids: list[str]


class JourneyGraphPayload(_Payload):
    schema_version: str
    journey_id: str
    intents: list[str]
    unsupported_intents: list[str]
    summary: Summary
    ready_task_ids: list[str]
    blocked_task_ids: list[str]
    needs_info_task_ids: list[str]
    completed_task_ids: list[str]
    not_applicable_task_ids: list[str]
    topological_order: list[str]
    stages: list[list[str]]
    cycles: list[list[str]]
    nodes: list[FlowNode]
    edges: list[FlowEdge]
    missing_facts: list[MissingFact]
    questions: list[Question]
    warnings: list[JourneyWarning]
    sources: list[SourceReference]
    state: JourneyStateSnapshot


def to_payload(graph: JourneyGraph) -> JourneyGraphPayload:
    by_status = {s: graph.ids_with_status(s) for s in TaskStatus}
    rows: dict[int, int] = {}
    nodes = []
    for node in sorted(graph.nodes, key=lambda n: (n.stage, n.id)):
        row = rows.get(node.stage, 0)
        rows[node.stage] = row + 1
        task, service = node.task, node.service
        if node.status is TaskStatus.COMPLETED:
            actions = ["uncomplete_task"]
        elif node.status is TaskStatus.NOT_APPLICABLE:
            actions = []
        else:
            actions = ["complete_task"]
        nodes.append(FlowNode(
            id=node.id,
            type="service_task" if task else "missing_record",
            position=Position(x=node.stage * X_SPACING, y=row * Y_SPACING),
            data=NodeData(
                label=task.title if task else node.id,
                description=task.description if task else "No dataset record found for this task.",
                status=node.status,
                service_id=task.service_id if task else None,
                service_title=service.title if service else None,
                provider=service.provider if service else None,
                category=service.category if service else None,
                service_url=service.service_url if service else None,
                intents=node.intents, is_goal=node.is_goal, stage=node.stage,
                verification_status=node.verification_status.value if node.verification_status else None,
                record_found=task is not None,
                blocking_reasons=node.blocking_reasons,
                missing_facts=node.missing_facts,
                requirements=node.evaluations,
                warnings=[w for w in graph.warnings if w.task_id == node.id],
                source_ids=sorted(set((task.source_ids if task else []) + (service.source_ids if service else []))),
                actions=actions,
            ),
        ))
    nodes.sort(key=lambda n: n.id)
    edges = [FlowEdge(id=e.id, source=e.source, target=e.target, type="prerequisite", data=EdgeData(
        dependency_id=e.dependency_id, mode=e.mode.value, enforced=e.enforced,
        verification_status=e.verification_status.value, active=e.active.value, satisfied=e.satisfied,
        cyclic=e.cyclic, explanation=e.explanation, source_ids=e.source_ids)) for e in graph.edges]
    return JourneyGraphPayload(
        schema_version=SCHEMA_VERSION, journey_id=graph.journey_id, intents=graph.intents,
        unsupported_intents=graph.unsupported_intents,
        summary=Summary(total=len(graph.nodes), **{s.value: len(by_status[s]) for s in TaskStatus}),
        ready_task_ids=by_status[TaskStatus.READY], blocked_task_ids=by_status[TaskStatus.BLOCKED],
        needs_info_task_ids=by_status[TaskStatus.NEEDS_INFO], completed_task_ids=by_status[TaskStatus.COMPLETED],
        not_applicable_task_ids=by_status[TaskStatus.NOT_APPLICABLE],
        topological_order=graph.topological_order, stages=graph.stages, cycles=graph.cycles,
        nodes=nodes, edges=edges, missing_facts=graph.missing_facts,
        questions=[Question(fact_id=m.fact_id, text=m.question, value_type=m.value_type, options=m.options,
                            blocking=m.blocking) for m in graph.missing_facts],
        warnings=graph.warnings, sources=graph.sources,
        state=JourneyStateSnapshot(journey_id=graph.journey_id, requested_intents=graph.requested_intents,
                                   facts=graph.context.facts, completed_task_ids=graph.context.completed_task_ids),
    )


def to_dict(graph: JourneyGraph) -> dict[str, Any]:
    return to_payload(graph).model_dump(mode="json")


def to_json(graph: JourneyGraph, indent: Optional[int] = 2) -> str:
    return json.dumps(to_dict(graph), indent=indent, ensure_ascii=False)


def json_schema() -> dict[str, Any]:
    return JourneyGraphPayload.model_json_schema()
