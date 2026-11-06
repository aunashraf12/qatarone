"""Pure, deterministic graph algorithms over adjacency lists.

Edges are ``(prerequisite, target)`` pairs. All functions sort their inputs so
results never depend on dict/set iteration order.
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import Callable, Iterable


def expand_prerequisites(roots: Iterable[str], prerequisites_of: Callable[[str], Iterable[str]]) -> list[str]:
    """Breadth-first closure of ``roots`` over ``prerequisites_of``.

    Each node is visited once, so shared prerequisites are deduplicated and
    cyclic data cannot cause infinite recursion. Returns nodes in discovery
    order (roots first, sorted at each level).
    """
    seen: set[str] = set()
    order: list[str] = []
    queue = deque(sorted(set(roots)))
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        order.append(node)
        for prereq in sorted(set(prerequisites_of(node))):
            if prereq not in seen:
                queue.append(prereq)
    return order


def _adjacency(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for src, dst in edges:
        adj.setdefault(src, set()).add(dst)
        adj.setdefault(dst, set())
    return {n: sorted(targets) for n, targets in sorted(adj.items())}


def strongly_connected_components(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Iterative Tarjan SCC. Each component is sorted; components sorted by first id."""
    adj = _adjacency(nodes, edges)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0
    for start in adj:
        if start in index:
            continue
        work = [(start, 0)]
        while work:
            node, child_i = work.pop()
            if child_i == 0:
                index[node] = low[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            recurse = False
            children = adj[node]
            while child_i < len(children):
                child = children[child_i]
                child_i += 1
                if child not in index:
                    work.append((node, child_i))
                    work.append((child, 0))
                    recurse = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if recurse:
                continue
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
    return sorted(components, key=lambda c: c[0])


def find_cycles(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Groups of nodes that participate in a dependency cycle (incl. self-loops)."""
    edges = list(edges)
    self_loops = {s for s, d in edges if s == d}
    return [c for c in strongly_connected_components(nodes, edges) if len(c) > 1 or c[0] in self_loops]


def topological_sort(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Kahn's algorithm with a min-heap for a stable, deterministic order.

    Returns ``(ordered, leftover)``; ``leftover`` is non-empty only if the
    edges contain a cycle.
    """
    adj = _adjacency(nodes, edges)
    indegree = {n: 0 for n in adj}
    for targets in adj.values():
        for t in targets:
            indegree[t] += 1
    heap = [n for n, d in indegree.items() if d == 0]
    heapq.heapify(heap)
    ordered: list[str] = []
    while heap:
        node = heapq.heappop(heap)
        ordered.append(node)
        for t in adj[node]:
            indegree[t] -= 1
            if indegree[t] == 0:
                heapq.heappush(heap, t)
    leftover = sorted(n for n, d in indegree.items() if d > 0)
    return ordered, leftover


def layer_stages(order: list[str], edges: Iterable[tuple[str, str]]) -> dict[str, int]:
    """Longest-path layering: stage = 1 + max(stage of prerequisites).

    ``order`` must be a topological order of an acyclic edge set. Nodes on the
    same stage have no path between them and may proceed in parallel.
    """
    preds: dict[str, list[str]] = {}
    for src, dst in edges:
        preds.setdefault(dst, []).append(src)
    stage: dict[str, int] = {}
    for node in order:
        stage[node] = 1 + max((stage[p] for p in preds.get(node, []) if p in stage), default=-1)
    return stage


def group_by_stage(stage: dict[str, int], include: Iterable[str]) -> list[list[str]]:
    """Group ``include`` nodes by stage, compacting empty stages."""
    buckets: dict[int, list[str]] = {}
    for node in include:
        buckets.setdefault(stage[node], []).append(node)
    return [sorted(buckets[k]) for k in sorted(buckets)]
