"""Evidence-backed dependency graph: validation, cycle detection, journey composition, React Flow export.

Graph model
  * Nodes are services (``svc.*``), user states (``state:*``) and, rarely, documents (``doc:*``).
  * A ``Dependency`` edge points from prerequisite -> dependent (``state:has_valid_qid -> svc.renew-driving-license``).
  * ``StateNode.satisfied_by_service_ids`` adds derived "produces" edges (service -> state). These are the only
    way two services become linked automatically, so every service->service path is explained by
    (a) an official passage requiring the state and (b) a curated note on which service yields it.
  * Only edges with ``blocking=True`` (human-reviewed, quoted evidence) may block a user. Pattern-mined and
    unverified edges are returned as advisory.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .models import BLOCKING_TYPES, Dependency, DependencyType, StateNode, VerificationStatus

ADVISORY = {DependencyType.related_independent, DependencyType.unverified_possible, DependencyType.recommended_sequence}


@dataclass
class JourneyNode:
    id: str
    kind: str                # service | state | document
    label: str
    status: str = "pending"  # satisfied | pending | unknown
    level: int = 0
    data: dict = field(default_factory=dict)


@dataclass
class JourneyEdge:
    id: str
    source: str
    target: str
    relationship: str
    blocking: bool
    explanation: str
    condition: Optional[str] = None
    evidence: List[dict] = field(default_factory=list)
    verification_status: str = "unverified"


@dataclass
class Journey:
    goal_service_ids: List[str]
    nodes: Dict[str, JourneyNode] = field(default_factory=dict)
    edges: List[JourneyEdge] = field(default_factory=list)
    missing_knowledge: List[dict] = field(default_factory=list)
    user_states: Set[str] = field(default_factory=set)

    def parallel_groups(self) -> List[List[str]]:
        by_level: Dict[int, List[str]] = defaultdict(list)
        for n in self.nodes.values():
            by_level[n.level].append(n.id)
        return [sorted(by_level[k]) for k in sorted(by_level)]

    def to_dict(self) -> dict:
        return {"goal_service_ids": self.goal_service_ids, "user_states": sorted(self.user_states),
                "nodes": [n.__dict__ for n in self.nodes.values()], "edges": [e.__dict__ for e in self.edges],
                "parallel_groups": self.parallel_groups(), "missing_knowledge": self.missing_knowledge}


class DependencyGraph:
    def __init__(self, dependencies: Iterable[Dependency], states: Iterable[StateNode],
                 service_labels: Optional[Dict[str, str]] = None):
        self.deps: List[Dependency] = list(dependencies)
        self.states: Dict[str, StateNode] = {s.node_id: s for s in states}
        self.labels = service_labels or {}
        self.incoming: Dict[str, List[Dependency]] = defaultdict(list)
        self.outgoing: Dict[str, List[Dependency]] = defaultdict(list)
        for d in self.deps:
            self.incoming[d.target_node].append(d)
            self.outgoing[d.source_node].append(d)

    # -- queries ------------------------------------------------------------
    def get_dependencies(self, node_id: str, include_unverified: bool = False,
                         blocking_only: bool = False) -> List[Dependency]:
        out = []
        for d in self.incoming.get(node_id, []):
            if blocking_only and not d.blocking:
                continue
            if not include_unverified and d.relationship == DependencyType.unverified_possible:
                continue
            out.append(d)
        return sorted(out, key=lambda d: (not d.blocking, d.relationship.value, d.source_node))

    def dependents(self, node_id: str) -> List[Dependency]:
        return list(self.outgoing.get(node_id, []))

    def producers(self, state_id: str) -> List[str]:
        s = self.states.get(state_id)
        return list(s.satisfied_by_service_ids) if s else []

    def adjacency(self, include_advisory: bool = False) -> Dict[str, Set[str]]:
        adj: Dict[str, Set[str]] = defaultdict(set)
        for d in self.deps:
            # strict graph = reviewed edges only; machine-mined edges are advisory hints
            if not include_advisory and (d.relationship in ADVISORY or d.verification_status != VerificationStatus.reviewed):
                continue
            adj[d.source_node].add(d.target_node)
        for sid, s in self.states.items():
            for p in s.satisfied_by_service_ids:
                adj[p].add(sid)
        return adj

    # -- validation -----------------------------------------------------------
    def find_cycles(self, include_advisory: bool = False, include_renewal_loops: bool = False) -> List[List[str]]:
        """Tarjan SCC; returns strongly connected components with >1 node (or self-loops).

        A *renewal loop* (service S requires state X and S itself produces X, e.g. renewing a residence
        permit requires logging in with the current card) is expected and excluded unless asked for.
        """
        adj = self.adjacency(include_advisory)
        index, low, on, stack, out = {}, {}, set(), [], []
        counter = [0]
        nodes = set(adj) | {v for vs in adj.values() for v in vs}

        def strong(v):
            # iterative Tarjan to avoid recursion limits
            work = [(v, iter(sorted(adj.get(v, ()))))]
            index[v] = low[v] = counter[0]; counter[0] += 1
            stack.append(v); on.add(v)
            while work:
                node, it = work[-1]
                nxt = next(it, None)
                if nxt is not None:
                    if nxt not in index:
                        index[nxt] = low[nxt] = counter[0]; counter[0] += 1
                        stack.append(nxt); on.add(nxt)
                        work.append((nxt, iter(sorted(adj.get(nxt, ())))))
                    elif nxt in on:
                        low[node] = min(low[node], index[nxt])
                    continue
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    comp = []
                    while True:
                        w = stack.pop(); on.discard(w); comp.append(w)
                        if w == node:
                            break
                    if len(comp) > 1 or node in adj.get(node, ()):
                        if not include_renewal_loops and self._is_renewal_loop(comp):
                            continue
                        out.append(sorted(comp))

        for v in sorted(nodes):
            if v not in index:
                strong(v)
        return out

    def _is_renewal_loop(self, comp: List[str]) -> bool:
        states = [c for c in comp if c.startswith("state:")]
        svcs = [c for c in comp if not c.startswith("state:")]
        return len(comp) == 2 and len(states) == 1 and len(svcs) == 1 and svcs[0] in self.producers(states[0])

    def renewal_loops(self) -> List[List[str]]:
        return [c for c in self.find_cycles(include_advisory=True, include_renewal_loops=True) if self._is_renewal_loop(c)]

    def validate(self, known_nodes: Set[str]) -> List[str]:
        errors = []
        seen = set()
        for d in self.deps:
            if d.dependency_id in seen:
                errors.append(f"duplicate dependency id {d.dependency_id}")
            seen.add(d.dependency_id)
            for n in (d.source_node, d.target_node):
                if n not in known_nodes:
                    errors.append(f"{d.dependency_id}: unknown node {n}")
            if d.source_node == d.target_node:
                errors.append(f"{d.dependency_id}: self-loop")
            if d.blocking and d.verification_status != VerificationStatus.reviewed:
                errors.append(f"{d.dependency_id}: blocking but not reviewed")
            if d.relationship in BLOCKING_TYPES and d.blocking and not all(e.quote for e in d.evidence):
                errors.append(f"{d.dependency_id}: blocking edge without quoted evidence")
        for s in self.states.values():
            for p in s.satisfied_by_service_ids:
                if p not in known_nodes:
                    errors.append(f"state {s.node_id}: unknown producer {p}")
        for comp in self.find_cycles():
            errors.append("cycle: " + " -> ".join(comp))
        return errors

    # -- journey composition ---------------------------------------------------------
    def journey(self, goal_service_ids: List[str], user_states: Iterable[str] = (), include_unverified: bool = False,
                include_pattern: bool = True, max_depth: int = 3, service_info: Optional[Dict[str, dict]] = None,
                max_producers: int = 1) -> Journey:
        """Compose prerequisites of several goal services into one DAG (parallel branches kept apart)."""
        j = Journey(goal_service_ids=list(goal_service_ids), user_states=set(user_states))
        info = service_info or {}

        def add_node(nid: str, kind: str):
            if nid in j.nodes:
                return j.nodes[nid]
            if kind == "state":
                st = self.states.get(nid)
                label = st.label_en if st else nid
                status = "satisfied" if nid in j.user_states else "pending"
                data = {"label_ar": st.label_ar if st else None}
            else:
                label = self.labels.get(nid, nid)
                status = "pending"
                data = info.get(nid, {})
            n = JourneyNode(nid, kind, label, status, data=data)
            j.nodes[nid] = n
            return n

        visited: Set[str] = set()

        def visit(sid: str, depth: int, path: Tuple[str, ...] = ()):
            add_node(sid, "service")
            if depth > max_depth or sid in path or sid in visited:
                return
            visited.add(sid)
            path = path + (sid,)
            meta = info.get(sid) or {}
            for fld in (("documents_status", "eligibility_status", "fees_status") if sid in goal_service_ids else ()):
                if meta.get(fld) == "unknown":
                    j.missing_knowledge.append({"service_id": sid, "field": fld.replace("_status", ""),
                                                "note": "not published in the accessible official source"})
            for d in self.get_dependencies(sid, include_unverified=include_unverified):
                if d.extraction_method == "pattern" and not include_pattern:
                    continue
                if d.source_type.value == "state" and sid in self.producers(d.source_node):
                    continue   # the service itself produces this state (renewal / self-reference)
                kind = d.source_type.value
                src = add_node(d.source_node, kind)
                j.edges.append(JourneyEdge(d.dependency_id, d.source_node, sid, d.relationship.value, d.blocking,
                                           d.explanation, d.condition, [e.model_dump() for e in d.evidence],
                                           d.verification_status.value))
                expand = d.blocking and d.relationship != DependencyType.conditional_prerequisite
                if kind == "state" and src.status != "satisfied" and expand:
                    prods = [p for p in self.producers(d.source_node) if p not in path]
                    if not prods and not any(m.get("state") == d.source_node for m in j.missing_knowledge):
                        j.missing_knowledge.append({"state": d.source_node, "field": "producer",
                                                    "note": "no service in the dataset is identified as producing this state (it may be arranged outside government e-services, e.g. an insurer or inspection centre, or the official path is not published)"})
                    for p in prods[:max_producers]:
                        add_node(p, "service")
                        eid = f"produces.{p}.{d.source_node}"
                        if not any(e.id == eid for e in j.edges):
                            j.edges.append(JourneyEdge(eid, p, d.source_node, "produces", False,
                                                       f"{self.labels.get(p, p)} can provide: {src.label}",
                                                       verification_status="curated"))
                            visit(p, depth + 1, path)
                elif kind == "service" and d.blocking:
                    visit(d.source_node, depth + 1, path)

        for g in goal_service_ids:
            visit(g, 0)
        # dedupe missing knowledge
        seen = set()
        j.missing_knowledge = [m for m in j.missing_knowledge
                               if not ((m.get("service_id") or m.get("state"), m["field"]) in seen
                                       or seen.add((m.get("service_id") or m.get("state"), m["field"])))]
        self._levels(j)
        return j

    @staticmethod
    def _levels(j: Journey) -> None:
        preds: Dict[str, Set[str]] = defaultdict(set)
        for e in j.edges:
            preds[e.target].add(e.source)
        memo: Dict[str, int] = {}

        def level(n: str, stack: Tuple[str, ...] = ()) -> int:
            if n in memo:
                return memo[n]
            if n in stack:
                return 0
            lv = 0 if not preds[n] else 1 + max(level(p, stack + (n,)) for p in preds[n])
            memo[n] = lv
            return lv

        for n in j.nodes.values():
            n.level = level(n.id)


def to_react_flow(j: Journey, x_gap: int = 320, y_gap: int = 110) -> dict:
    """Export a journey to React Flow ``{nodes, edges}`` with a simple layered layout."""
    groups = j.parallel_groups()
    nodes = []
    for lvl, ids in enumerate(groups):
        for row, nid in enumerate(ids):
            n = j.nodes[nid]
            nodes.append({
                "id": nid, "type": {"service": "default", "state": "input"}.get(n.kind, "default"),
                "position": {"x": lvl * x_gap, "y": row * y_gap},
                "data": {"label": n.label, "kind": n.kind, "status": n.status, **{k: v for k, v in n.data.items() if v is not None}},
            })
    edges = []
    for e in j.edges:
        edges.append({
            "id": e.id, "source": e.source, "target": e.target, "label": e.relationship.replace("_", " "),
            "animated": e.blocking, "data": {"blocking": e.blocking, "condition": e.condition, "explanation": e.explanation,
                                             "evidence": e.evidence, "verification_status": e.verification_status},
            "style": {"strokeDasharray": "6 4"} if not e.blocking else {},
        })
    return {"nodes": nodes, "edges": edges, "missing_knowledge": j.missing_knowledge}
