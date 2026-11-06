#!/usr/bin/env python3
"""TASK D - build the evidence-backed dependency graph.

Inputs
  data/graph/pattern_dependencies.jsonl     state -> service edges mined from official text (advisory)
  data/curation/dependencies_curated.jsonl  reviewed edges; every quote must appear verbatim in its chunk
  data/curation/state_producers.json        which services can produce a user state (+ rationale)
  data/curation/scenarios.json              life-event scenarios (goal services + assumed user states)

Outputs
  data/graph/dependencies.jsonl     merged, validated edges (curated edges override pattern edges)
  data/graph/state_nodes.jsonl      user-state nodes with producers
  data/graph/scenarios/<id>.json    journey + React Flow export per scenario
  data/reports/graph_report.json    counts, rejected edges, cycles
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.enrich import STATE_LIBRARY  # noqa: E402
from knowledge_base.graph import DependencyGraph, to_react_flow  # noqa: E402
from knowledge_base.jsonl import DATA, load_jsonl, write_json, write_jsonl  # noqa: E402
from knowledge_base.models import Dependency, Service, StateNode  # noqa: E402

NOW = datetime.now(timezone.utc)


def main():
    services = {d["service_id"]: Service.model_validate(d) for d in load_jsonl(DATA / "enriched" / "services.jsonl")}
    alias = {a: sid for sid, s in services.items() for a in s.aliases}
    resolve = lambda x: x if x in services or x.startswith(("state:", "doc:")) else alias.get(x, x)  # noqa: E731
    chunk_rows = load_jsonl(DATA / "evidence" / "chunks.jsonl")
    chunks = {d["chunk_id"]: d["text"] for d in chunk_rows}
    chunks_by_service = {}
    for d in chunk_rows:
        chunks_by_service.setdefault(d.get("service_id"), []).append(d)

    def resolve_evidence(ev: dict, default_services: list) -> dict:
        """Curated evidence may give {quote, service_id} instead of chunk_id; find the chunk holding the quote."""
        if ev.get("chunk_id"):
            return {"chunk_id": ev["chunk_id"], "quote": ev.get("quote")}
        for sid in ([resolve(ev["service_id"])] if ev.get("service_id") else default_services):
            for c in chunks_by_service.get(sid, []):
                if ev["quote"] in c["text"]:
                    return {"chunk_id": c["chunk_id"], "quote": ev["quote"]}
        return {"chunk_id": "UNRESOLVED", "quote": ev.get("quote")}
    rejected, report_notes = [], Counter()

    # state nodes ------------------------------------------------------------------
    prod_file = DATA / "curation" / "state_producers.json"
    producers = json.loads(prod_file.read_text(encoding="utf-8")) if prod_file.exists() else {}
    states = {}
    for nid, spec in STATE_LIBRARY.items():
        states[nid] = StateNode(node_id=nid, label_en=spec["label_en"], label_ar=spec.get("label_ar"))
    for nid, p in producers.items():
        st = states.get(nid) or StateNode(node_id=nid, label_en=p.get("label_en", nid), label_ar=p.get("label_ar"))
        ok = []
        for sid in p.get("services", []):
            r = resolve(sid)
            if r in services:
                ok.append(r)
            else:
                rejected.append({"type": "state_producer", "state": nid, "service": sid, "reason": "unknown service"})
        st.satisfied_by_service_ids = ok
        st.description = p.get("rationale")
        states[nid] = st

    # dependencies -------------------------------------------------------------------
    deps = {}
    for d in load_jsonl(DATA / "graph" / "pattern_dependencies.jsonl"):
        dep = Dependency.model_validate(d)
        deps[dep.dependency_id] = dep
        report_notes["pattern"] += 1
    for d in load_jsonl(DATA / "curation" / "dependencies_curated.jsonl"):
        d = dict(d)
        d["source_node"], d["target_node"] = resolve(d["source_node"]), resolve(d["target_node"])
        d["evidence"] = [resolve_evidence(e, [d["target_node"], d["source_node"]]) for e in d.get("evidence", [])]
        d.pop("_comment", None)
        bad = [e for e in d.get("evidence", []) if e.get("chunk_id") not in chunks or (e.get("quote") and e["quote"] not in chunks[e["chunk_id"]])]
        if bad:
            rejected.append({"type": "curated_dependency", "id": d.get("dependency_id"), "reason": "evidence quote not found in chunk", "bad": bad})
            continue
        try:
            dep = Dependency.model_validate(d)
        except Exception as e:  # schema violation -> reject, never silently fix
            rejected.append({"type": "curated_dependency", "id": d.get("dependency_id"), "reason": str(e)[:300]})
            continue
        # a curated edge replaces the pattern edge for the same (source, target)
        for k in [k for k, v in deps.items() if v.source_node == dep.source_node and v.target_node == dep.target_node]:
            del deps[k]
        deps[dep.dependency_id] = dep
        report_notes["curated"] += 1

    known = set(services) | set(states)
    graph = DependencyGraph(deps.values(), states.values(), {k: v.title_en or k for k, v in services.items()})
    errors = graph.validate(known)
    if errors:
        bad_ids = {e.split(":")[0] for e in errors if e.startswith("dep.") or e.startswith("cur.")}
        for e in errors:
            rejected.append({"type": "validation", "error": e})
        deps = {k: v for k, v in deps.items() if k not in bad_ids}
        graph = DependencyGraph(deps.values(), states.values(), {k: v.title_en or k for k, v in services.items()})

    # back-link dependency ids on services is done by the loader at runtime; write outputs
    write_jsonl(DATA / "graph" / "dependencies.jsonl", sorted(deps.values(), key=lambda d: d.dependency_id))
    write_jsonl(DATA / "graph" / "state_nodes.jsonl", sorted(states.values(), key=lambda s: s.node_id))

    # scenarios ----------------------------------------------------------------------
    scen_file = DATA / "curation" / "scenarios.json"
    scen_out = []
    if scen_file.exists():
        info = {sid: {"documents_status": s.documents_status.value, "eligibility_status": s.eligibility_status.value,
                      "fees_status": s.fees.status.value, "provider": s.provider_en, "metrash": s.metrash,
                      "page_en": s.official_urls.get("page_en")} for sid, s in services.items()}
        for sc in json.loads(scen_file.read_text(encoding="utf-8")):
            goals = [resolve(g) for g in sc["goal_service_ids"]]
            missing = [g for g in goals if g not in services]
            j = graph.journey([g for g in goals if g in services], sc.get("user_states", []), service_info=info)
            out = {"scenario": sc, "unresolved_goal_services": missing, "journey": j.to_dict(), "react_flow": to_react_flow(j)}
            write_json(DATA / "graph" / "scenarios" / f"{sc['id']}.json", out)
            scen_out.append({"id": sc["id"], "nodes": len(j.nodes), "edges": len(j.edges),
                             "blocking_edges": sum(e.blocking for e in j.edges),
                             "parallel_levels": len(j.parallel_groups()), "missing_knowledge": len(j.missing_knowledge),
                             "unresolved": missing})

    cycles = graph.find_cycles(include_advisory=True)
    report = {
        "generated_at": NOW.isoformat(), "dependencies": len(deps),
        "by_relationship": Counter(d.relationship.value for d in deps.values()),
        "by_method": Counter(d.extraction_method for d in deps.values()),
        "by_verification": Counter(d.verification_status.value for d in deps.values()),
        "blocking": sum(d.blocking for d in deps.values()),
        "states": len(states), "states_with_producers": sum(bool(s.satisfied_by_service_ids) for s in states.values()),
        "cycles_strict": graph.find_cycles(), "cycles_including_advisory": cycles,
        "rejected": rejected, "notes": report_notes, "scenarios": scen_out,
    }
    write_json(DATA / "reports" / "graph_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("rejected",)}, ensure_ascii=False, indent=1, default=str)[:2500])
    print("rejected:", len(rejected))


if __name__ == "__main__":
    main()
