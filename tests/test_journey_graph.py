"""Pure graph algorithms."""
from journey_engine import graph as g


def test_topological_sort_is_deterministic():
    edges = [("b", "d"), ("a", "d"), ("c", "e"), ("d", "e")]
    order, leftover = g.topological_sort(["e", "d", "c", "b", "a"], edges)
    assert order == ["a", "b", "c", "d", "e"] and leftover == []
    assert g.topological_sort(list("abcde"), list(reversed(edges))) == (order, leftover)


def test_topological_sort_reports_cycle_leftovers():
    order, leftover = g.topological_sort(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "b")])
    assert order == ["a"] and leftover == ["b", "c"]


def test_find_cycles_including_self_loop():
    edges = [("a", "b"), ("b", "c"), ("c", "a"), ("d", "d"), ("e", "a")]
    assert g.find_cycles(list("abcde"), edges) == [["a", "b", "c"], ["d"]]
    assert g.find_cycles(list("ab"), [("a", "b")]) == []


def test_scc_handles_deep_chains_iteratively():
    nodes = [f"n{i:05}" for i in range(5000)]
    edges = list(zip(nodes, nodes[1:]))
    assert len(g.strongly_connected_components(nodes, edges)) == 5000


def test_expand_prerequisites_dedupes_and_terminates_on_cycles():
    prereqs = {"x": ["shared", "a"], "y": ["shared"], "a": ["x"], "shared": []}
    calls = []

    def lookup(n):
        calls.append(n)
        return prereqs.get(n, [])

    assert g.expand_prerequisites(["y", "x"], lookup) == ["x", "y", "a", "shared"]
    assert sorted(calls) == ["a", "shared", "x", "y"]   # each node expanded exactly once


def test_layer_stages_and_grouping():
    order = ["a", "b", "c", "d"]
    stage = g.layer_stages(order, [("a", "c"), ("b", "c"), ("c", "d")])
    assert stage == {"a": 0, "b": 0, "c": 1, "d": 2}
    assert g.group_by_stage(stage, ["d", "a", "b"]) == [["a", "b"], ["d"]]
