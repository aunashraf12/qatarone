"""Multi-intent journey composition and task-state resolution.

A journey is a pure function of ``(requested intents, UserContext, provider
records, policy)``. Every user action (new fact, completed task, changed goals)
produces a new ``UserContext`` and the graph is rebuilt from scratch, so there
is no hidden mutable state to drift, and persistence only needs to store
``JourneyGraph.requested_intents`` + ``JourneyGraph.context``.

Pipeline (``JourneyPlanner._build``):

1. Resolve each intent to root tasks via the provider (unknown intents -> warning).
2. Expand task prerequisites breadth-first (dedupes shared prerequisites).
3. Evaluate applicability and dependency gating conditions (three-valued).
4. Relevance: walk from goal tasks through dependencies whose condition is not
   FALSE. Tasks only reachable through inactive dependencies are NOT_APPLICABLE.
5. Detect cycles; cyclic edges are reported and excluded from ordering.
6. Resolve task states in topological order (prerequisites first).
7. Aggregate missing facts/questions, stages, evidence and warnings.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from . import graph as g
from .adapters import ServiceDataProvider
from .models import (
    BlockingReason, Dependency, DependencyEvaluation, DependencyType, GraphEdge,
    JourneyGraph, JourneyWarning, MissingFact, PrerequisiteMode, SourceReference,
    TaskDefinition, TaskNode, TaskStatus, Tri, UserContext, VerificationStatus,
)
from .rules import EvalResult, TRUE, evaluate

MAX_NODES = 2000


class InvalidFactError(ValueError):
    """A supplied fact value does not match its ``FactDefinition``."""


class UnknownTaskError(KeyError):
    """An action referenced a task that is not part of the journey."""


@dataclass(frozen=True)
class EnginePolicy:
    """Which verification statuses may block a user or rule a task out.

    ``development()`` (default) enforces verified *and* clearly-labeled
    synthetic rules so the fixture journeys demonstrate blocking behaviour; a
    ``synthetic_rules_in_use`` warning is attached to every such journey.
    ``strict()`` enforces only verified rules and is what production should use
    once the official dataset is connected. Unverified rules are never enforced:
    they only produce warnings.
    """

    enforced_statuses: frozenset = field(default_factory=lambda: frozenset(
        {VerificationStatus.VERIFIED, VerificationStatus.SYNTHETIC}))

    @classmethod
    def development(cls) -> "EnginePolicy":
        return cls()

    @classmethod
    def strict(cls) -> "EnginePolicy":
        return cls(frozenset({VerificationStatus.VERIFIED}))

    def enforces(self, status: VerificationStatus) -> bool:
        return status in self.enforced_statuses


def journey_id_for(intents: Iterable[str]) -> str:
    digest = hashlib.sha256("|".join(sorted(set(intents))).encode("utf-8")).hexdigest()[:12]
    return f"journey_{digest}"


class JourneyPlanner:
    """Builds and recalculates ``JourneyGraph`` objects."""

    def __init__(self, provider: ServiceDataProvider, policy: Optional[EnginePolicy] = None):
        self.provider = provider
        self.policy = policy or EnginePolicy()

    # ------------------------------------------------------------------ public API
    def create_journey(self, intents: Iterable[str], facts: Optional[dict[str, Any]] = None,
                       completed_task_ids: Iterable[str] = (), journey_id: Optional[str] = None) -> JourneyGraph:
        context = UserContext(facts=self._validate_facts(facts or {}),
                              completed_task_ids=list(completed_task_ids))
        return self._build(list(intents), context, journey_id)

    def update_facts(self, graph: JourneyGraph, new_facts: dict[str, Any]) -> JourneyGraph:
        """Add or change facts (``None`` = known absent). Re-evaluates everything."""
        context = graph.context.with_facts(self._validate_facts(new_facts))
        return self._build(graph.requested_intents, context, graph.journey_id)

    def forget_facts(self, graph: JourneyGraph, fact_ids: Iterable[str]) -> JourneyGraph:
        """Return facts to *unknown* (e.g. the user retracts an answer)."""
        return self._build(graph.requested_intents, graph.context.without_facts(list(fact_ids)), graph.journey_id)

    def complete_task(self, graph: JourneyGraph, task_id: str) -> JourneyGraph:
        self._require_task(graph, task_id)
        return self._build(graph.requested_intents, graph.context.with_completed(task_id), graph.journey_id)

    def uncomplete_task(self, graph: JourneyGraph, task_id: str) -> JourneyGraph:
        return self._build(graph.requested_intents, graph.context.with_completed(task_id, False), graph.journey_id)

    def set_intents(self, graph: JourneyGraph, intents: Iterable[str]) -> JourneyGraph:
        """Change goals. Facts and completions are kept (completions reappear if
        the task re-enters the journey)."""
        return self._build(list(intents), graph.context, graph.journey_id)

    def recompute(self, intents: Iterable[str], context: UserContext, journey_id: Optional[str] = None) -> JourneyGraph:
        """Rebuild from persisted state (``requested_intents`` + ``context``)."""
        return self._build(list(intents), context, journey_id)

    def apply_action(self, graph: JourneyGraph, action: dict[str, Any]) -> JourneyGraph:
        """Dispatch a frontend action. See docs/journey_engine.md for shapes."""
        kind = action.get("action")
        if kind == "update_facts":
            return self.update_facts(graph, dict(action.get("facts") or {}))
        if kind == "forget_facts":
            return self.forget_facts(graph, list(action.get("fact_ids") or []))
        if kind == "complete_task":
            return self.complete_task(graph, str(action.get("task_id")))
        if kind == "uncomplete_task":
            return self.uncomplete_task(graph, str(action.get("task_id")))
        if kind == "set_intents":
            return self.set_intents(graph, list(action.get("intents") or []))
        raise ValueError(f"unsupported action: {kind!r}")

    # ------------------------------------------------------------------ validation
    def _validate_facts(self, facts: dict[str, Any]) -> dict[str, Any]:
        UserContext(facts=facts)  # validates fact id syntax and value types
        for fact_id, value in facts.items():
            definition = self.provider.get_fact_definition(fact_id)
            if definition is not None and not definition.accepts(value):
                raise InvalidFactError(f"value {value!r} is not a valid {definition.value_type} for '{fact_id}'")
        return dict(facts)

    @staticmethod
    def _require_task(graph: JourneyGraph, task_id: str) -> None:
        if task_id not in {n.id for n in graph.nodes}:
            raise UnknownTaskError(task_id)

    # ------------------------------------------------------------------ build
    def _build(self, requested: list[str], context: UserContext, journey_id: Optional[str]) -> JourneyGraph:
        policy, provider = self.policy, self.provider
        warnings: list[JourneyWarning] = list(provider.load_warnings())
        requested = sorted(set(requested))

        # 1. intents -> root tasks
        roots: dict[str, set[str]] = {}
        supported, unsupported = [], []
        for intent in requested:
            tasks = provider.tasks_for_intent(intent)
            if not tasks:
                unsupported.append(intent)
                warnings.append(JourneyWarning(
                    code="unsupported_intent", intent=intent,
                    message=f"No service records are available for goal '{intent}'."))
                continue
            supported.append(intent)
            for task in tasks:
                roots.setdefault(task.id, set()).add(intent)

        # 2. expand prerequisites
        tasks: dict[str, Optional[TaskDefinition]] = {}
        deps_by_target: dict[str, list[Dependency]] = {}

        def prerequisites_of(task_id: str) -> list[str]:
            if len(tasks) >= MAX_NODES:
                return []
            task = provider.get_task(task_id)
            tasks[task_id] = task
            if task is None:
                deps_by_target[task_id] = []
                return []
            deps: dict[str, Dependency] = {}
            for dep in provider.dependencies_for_task(task_id) + task.document_dependencies():
                if dep.target_task_id != task_id:
                    warnings.append(JourneyWarning(code="misdirected_dependency", dependency_id=dep.id, task_id=task_id,
                                                   message=f"Dependency '{dep.id}' does not target '{task_id}'; ignored."))
                    continue
                deps.setdefault(dep.id, dep)
            deps_by_target[task_id] = [deps[k] for k in sorted(deps)]
            return [p for d in deps_by_target[task_id] if d.type is DependencyType.TASK for p in d.prerequisite_task_ids]

        g.expand_prerequisites(roots, prerequisites_of)
        if len(tasks) >= MAX_NODES:
            warnings.append(JourneyWarning(code="graph_truncated", message=f"Journey exceeded {MAX_NODES} tasks."))
        task_ids = sorted(tasks)

        for task_id in task_ids:
            task = tasks[task_id]
            if task is None:
                warnings.append(JourneyWarning(code="missing_task_record", task_id=task_id,
                                               message=f"Task '{task_id}' is referenced but has no record in the dataset."))
            else:
                if task.service_id and provider.get_service(task.service_id) is None:
                    warnings.append(JourneyWarning(code="missing_service_record", task_id=task_id,
                                                   message=f"Task '{task_id}' references unknown service '{task.service_id}'."))
                if task.verification_status is VerificationStatus.UNVERIFIED:
                    warnings.append(JourneyWarning(code="unverified_task", task_id=task_id,
                                                   message=f"'{task.title}' is not verified; its conditions are advisory only."))

        # 3. fact-only evaluations
        applicability = {t: evaluate(tasks[t].applicability, context) if tasks[t] else TRUE for t in task_ids}
        enforce_task = {t: bool(tasks[t]) and policy.enforces(tasks[t].verification_status) for t in task_ids}
        cond_of: dict[str, EvalResult] = {}
        for deps in deps_by_target.values():
            for dep in deps:
                cond_of[dep.id] = evaluate(dep.condition, context)

        def ruled_out(task_id: str) -> bool:
            return enforce_task[task_id] and applicability[task_id].is_false

        # 4. relevance + which goals each task serves
        intents_of: dict[str, set[str]] = {t: set() for t in task_ids}
        for intent in supported:
            start = [t for t, i in roots.items() if intent in i]

            def active_prereqs(task_id: str) -> list[str]:
                if ruled_out(task_id):
                    return []
                return [p for d in deps_by_target.get(task_id, [])
                        if d.type is DependencyType.TASK and not cond_of[d.id].is_false
                        for p in d.prerequisite_task_ids]

            for reached in g.expand_prerequisites(start, active_prereqs):
                intents_of[reached].add(intent)
        relevant = {t for t in task_ids if intents_of[t]}

        # 5. edges, cycles, ordering
        raw_edges = sorted({(p, d.target_task_id, d.id) for deps in deps_by_target.values() for d in deps
                            if d.type is DependencyType.TASK for p in d.prerequisite_task_ids})
        pairs = [(s, t) for s, t, _ in raw_edges]
        cycles = g.find_cycles(task_ids, pairs)
        component = {n: i for i, c in enumerate(cycles) for n in c}
        cyclic_pairs = {(s, t) for s, t in pairs if s in component and component.get(t) == component[s]}
        for cycle in cycles:
            warnings.append(JourneyWarning(code="dependency_cycle",
                                           message="Circular prerequisites detected between: " + ", ".join(cycle)))
        acyclic = [p for p in pairs if p not in cyclic_pairs]
        order, _ = g.topological_sort(task_ids, acyclic)
        stage_of = g.layer_stages(order, acyclic)

        # 6. resolve states in prerequisite-first order
        status: dict[str, TaskStatus] = {}
        nodes: dict[str, TaskNode] = {}
        completed = set(context.completed_task_ids)
        fact_needs: dict[str, dict[str, bool]] = {}   # fact -> {task: blocking}

        def need(fact_ids: Iterable[str], task_id: str, blocking: bool) -> None:
            for fact in fact_ids:
                fact_needs.setdefault(fact, {})
                fact_needs[fact][task_id] = fact_needs[fact].get(task_id, False) or blocking

        for task_id in order:
            task = tasks[task_id]
            reasons: list[BlockingReason] = []
            evaluations: list[DependencyEvaluation] = []
            missing: set[str] = set()
            app = applicability[task_id]

            if task is None:
                if task_id in completed:
                    state = TaskStatus.COMPLETED
                elif task_id in relevant:
                    state = TaskStatus.BLOCKED
                    reasons.append(BlockingReason(code="missing_task_record", prerequisite_ids=[task_id],
                                                  explanation="No dataset record exists for this task, so it cannot be evaluated. Mark it completed if it is done."))
                else:
                    state = TaskStatus.NOT_APPLICABLE
                status[task_id] = state
                nodes[task_id] = self._node(task_id, None, state, roots, intents_of, relevant, stage_of, reasons, [], [])
                continue

            if ruled_out(task_id):
                state = TaskStatus.NOT_APPLICABLE
                reasons.append(BlockingReason(code="not_applicable", fact_ids=task.applicability.fact_ids(),
                                              explanation="Your answers show this task does not apply to you.",
                                              source_ids=list(task.source_ids), verification_status=task.verification_status))
                if task_id in completed:
                    warnings.append(JourneyWarning(code="completed_task_not_applicable", task_id=task_id,
                                                   message=f"'{task.title}' was marked completed but no longer applies."))
            elif task_id not in relevant and task_id not in completed:
                state = TaskStatus.NOT_APPLICABLE
                reasons.append(BlockingReason(code="not_required",
                                              explanation="No selected goal requires this task given your answers."))
            else:
                needs_info = False
                if not app.is_true:
                    if enforce_task[task_id]:
                        needs_info = True
                        missing.update(app.missing_facts)
                    else:
                        warnings.append(JourneyWarning(code="unverified_applicability", task_id=task_id,
                                                       message=f"A {task.verification_status.value}, non-enforced rule suggests '{task.title}' may not apply."))
                        need(app.missing_facts, task_id, False)
                for dep in deps_by_target[task_id]:
                    evaluation, reason, dep_missing = self._evaluate_dependency(dep, cond_of[dep.id], context, status, tasks, cyclic_pairs)
                    evaluations.append(evaluation)
                    if evaluation.outcome in ("satisfied", "inactive"):
                        continue
                    if evaluation.enforced:
                        if evaluation.outcome == "unknown":
                            needs_info = True
                            missing.update(dep_missing)
                        else:
                            reasons.append(reason)
                    else:
                        need(dep_missing, task_id, False)
                        warnings.append(JourneyWarning(code="unverified_dependency", task_id=task_id, dependency_id=dep.id,
                                                       message=f"Advisory ({dep.verification_status.value}, not enforced): {dep.explanation}"))
                if task_id in completed:
                    state = TaskStatus.COMPLETED
                    if reasons:
                        warnings.append(JourneyWarning(code="completed_with_unmet_prerequisites", task_id=task_id,
                                                       message=f"'{task.title}' is marked completed although prerequisites appear unmet."))
                    reasons, missing = [], set()
                elif not app.is_true and enforce_task[task_id]:
                    state = TaskStatus.NEEDS_INFO
                elif reasons:
                    state = TaskStatus.BLOCKED
                elif needs_info:
                    state = TaskStatus.NEEDS_INFO
                else:
                    state = TaskStatus.READY
                need(missing, task_id, True)
                service = provider.get_service(task.service_id) if task.service_id else None
                if service and state not in (TaskStatus.COMPLETED, TaskStatus.NOT_APPLICABLE):
                    need([f for f in service.required_facts if not context.is_known(f)], task_id, False)

            status[task_id] = state
            nodes[task_id] = self._node(task_id, task, state, roots, intents_of, relevant, stage_of,
                                        reasons, evaluations, sorted(missing))

        # 7. aggregate
        edges = [self._edge(s, t, d, deps_by_target, cond_of, status, (s, t) in cyclic_pairs)
                 for s, t, d in raw_edges]
        remaining = [t for t in order if status[t] not in (TaskStatus.COMPLETED, TaskStatus.NOT_APPLICABLE)]
        remaining_set = set(remaining)
        remaining_stage = g.layer_stages(remaining, [p for p in acyclic if p[0] in remaining_set and p[1] in remaining_set])
        stages = g.group_by_stage(remaining_stage, remaining)

        missing_facts = self._missing_facts(fact_needs, warnings)
        sources = self._sources(nodes, deps_by_target, warnings)
        if any(self._uses_synthetic(n, deps_by_target) for n in nodes.values() if n.relevant):
            warnings.append(JourneyWarning(
                code="synthetic_rules_in_use",
                message="This journey uses illustrative synthetic rules, not verified government requirements."))

        return JourneyGraph(
            journey_id=journey_id or journey_id_for(requested),
            requested_intents=requested, intents=supported, unsupported_intents=unsupported,
            context=context, nodes=[nodes[t] for t in order], edges=edges, topological_order=order,
            stages=stages, missing_facts=missing_facts, warnings=_dedupe_warnings(warnings),
            sources=sources, cycles=cycles,
        )

    # ------------------------------------------------------------------ helpers
    def _evaluate_dependency(self, dep: Dependency, cond: EvalResult, context: UserContext,
                             status: dict[str, TaskStatus], tasks: dict, cyclic_pairs: set):
        enforced = self.policy.enforces(dep.verification_status)
        base = dict(dependency_id=dep.id, type=dep.type, mode=dep.mode,
                    prerequisite_task_ids=list(dep.prerequisite_task_ids), enforced=enforced,
                    verification_status=dep.verification_status, active=cond.value,
                    explanation=dep.explanation, source_ids=list(dep.source_ids))
        if cond.is_false:
            return DependencyEvaluation(outcome="inactive", **base), None, []

        reason_code, pending, missing = None, [], list(cond.missing_facts)
        if dep.type is DependencyType.FACT:
            result = evaluate(dep.requirement, context)
            satisfied = result.value
            missing += list(result.missing_facts)
            fact_ids = dep.requirement.fact_ids()
            reason_code = "requirement_not_met"
        else:
            fact_ids = []
            prereqs = dep.prerequisite_task_ids
            cyclic = [p for p in prereqs if (p, dep.target_task_id) in cyclic_pairs]
            applicable = [p for p in prereqs if p in cyclic or status.get(p) is not TaskStatus.NOT_APPLICABLE]
            done = [p for p in applicable if p not in cyclic and status.get(p) is TaskStatus.COMPLETED]
            pending = [p for p in applicable if p not in done]
            if dep.mode is PrerequisiteMode.ALL_OF:
                satisfied = Tri.TRUE if not pending else Tri.FALSE
            elif not applicable:
                satisfied, reason_code = Tri.FALSE, "no_applicable_alternative"
            else:
                satisfied = Tri.TRUE if done else Tri.FALSE
            if reason_code is None:
                if cyclic and set(pending) <= set(cyclic):
                    reason_code = "dependency_cycle"
                elif any(status.get(p) is TaskStatus.NEEDS_INFO for p in pending):
                    reason_code = "prerequisite_needs_info"
                else:
                    reason_code = "prerequisite_incomplete"

        if satisfied is Tri.TRUE:
            return DependencyEvaluation(outcome="satisfied", **base), None, []
        if cond.is_unknown or satisfied is Tri.UNKNOWN:
            missing = sorted(set(missing))
            return DependencyEvaluation(outcome="unknown", missing_facts=missing, **base), None, missing
        reason = BlockingReason(
            code=reason_code, dependency_id=dep.id, prerequisite_ids=sorted(pending), fact_ids=fact_ids,
            explanation=_explain(reason_code, dep), source_ids=list(dep.source_ids),
            verification_status=dep.verification_status)
        return DependencyEvaluation(outcome="unsatisfied", **base), reason, []

    def _node(self, task_id, task, state, roots, intents_of, relevant, stage_of, reasons, evaluations, missing) -> TaskNode:
        service = self.provider.get_service(task.service_id) if task and task.service_id else None
        return TaskNode(
            id=task_id, task=task, service=service, status=state,
            intents=sorted(intents_of.get(task_id, set())), is_goal=task_id in roots,
            relevant=task_id in relevant, stage=stage_of.get(task_id, 0),
            blocking_reasons=reasons, missing_facts=missing, evaluations=evaluations,
        )

    def _edge(self, source, target, dep_id, deps_by_target, cond_of, status, cyclic) -> GraphEdge:
        dep = next(d for d in deps_by_target[target] if d.id == dep_id)
        prereq_state = status.get(source)
        satisfied = None if prereq_state is TaskStatus.NOT_APPLICABLE else prereq_state is TaskStatus.COMPLETED
        return GraphEdge(
            id=f"{dep_id}->{source}", source=source, target=target, dependency_id=dep_id, mode=dep.mode,
            enforced=self.policy.enforces(dep.verification_status),
            verification_status=dep.verification_status, active=cond_of[dep_id].value,
            satisfied=satisfied, cyclic=cyclic, explanation=dep.explanation, source_ids=list(dep.source_ids),
        )

    def _missing_facts(self, fact_needs: dict[str, dict[str, bool]], warnings: list) -> list[MissingFact]:
        result = []
        for fact_id, tasks in fact_needs.items():
            definition = self.provider.get_fact_definition(fact_id)
            if definition is None:
                warnings.append(JourneyWarning(code="unknown_fact_definition", fact_id=fact_id,
                                               message=f"No question is defined for fact '{fact_id}'."))
            result.append(MissingFact(
                fact_id=fact_id,
                question=definition.question if definition else f"Please provide: {fact_id}",
                value_type=definition.value_type if definition else "string",
                options=definition.options if definition else None,
                needed_by=sorted(tasks), blocking=any(tasks.values()),
            ))
        result.sort(key=lambda m: (not m.blocking, -len(m.needed_by), m.fact_id))
        return result

    def _sources(self, nodes: dict[str, TaskNode], deps_by_target, warnings: list) -> list[SourceReference]:
        ids: set[str] = set()
        for node in nodes.values():
            if node.task:
                ids.update(node.task.source_ids)
                service = self.provider.get_service(node.task.service_id) if node.task.service_id else None
                if service:
                    ids.update(service.source_ids)
            for dep in deps_by_target.get(node.id, []):
                ids.update(dep.source_ids)
        found = []
        for source_id in sorted(ids):
            source = self.provider.get_source(source_id)
            if source is None:
                warnings.append(JourneyWarning(code="missing_source_record",
                                               message=f"Evidence record '{source_id}' was not found."))
            else:
                found.append(source)
        return found

    @staticmethod
    def _uses_synthetic(node: TaskNode, deps_by_target) -> bool:
        if node.task and node.task.verification_status is VerificationStatus.SYNTHETIC:
            return True
        return any(d.verification_status is VerificationStatus.SYNTHETIC for d in deps_by_target.get(node.id, []))


def _explain(code: str, dep: Dependency) -> str:
    prefix = {
        "prerequisite_incomplete": "Prerequisite task has not been completed",
        "prerequisite_needs_info": "Prerequisite task is waiting for information",
        "no_applicable_alternative": "None of the alternative prerequisites applies to you",
        "dependency_cycle": "Prerequisites form a cycle in the dataset",
        "requirement_not_met": "Requirement is not met",
    }[code]
    return f"{prefix}: {dep.explanation}"


def _dedupe_warnings(warnings: list[JourneyWarning]) -> list[JourneyWarning]:
    unique = {w.model_dump_json(): w for w in warnings}
    return sorted(unique.values(), key=lambda w: (w.code, w.task_id or "", w.dependency_id or "",
                                                  w.intent or "", w.fact_id or "", w.message))


def build_journey(intents: Iterable[str], user_facts: Optional[dict[str, Any]], service_provider: ServiceDataProvider,
                  completed_task_ids: Iterable[str] = (), policy: Optional[EnginePolicy] = None) -> JourneyGraph:
    """Functional convenience wrapper around ``JourneyPlanner.create_journey``."""
    return JourneyPlanner(service_provider, policy).create_journey(intents, user_facts, completed_task_ids)
