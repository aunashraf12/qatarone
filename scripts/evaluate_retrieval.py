#!/usr/bin/env python3
"""Evaluate service search against manually labelled queries (data/eval/retrieval_queries.json).

Metrics per query: rank of first relevant result, hit@1, hit@5, hit@10, reciprocal rank, and for
multi-intent queries, the fraction of ``expected_all`` services found in the top 10.
Writes data/reports/retrieval_eval.json and data/reports/retrieval_eval.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.jsonl import DATA, write_json  # noqa: E402
from knowledge_base.loader import KnowledgeBase  # noqa: E402


def run(kb: KnowledgeBase, queries: list, alpha: float, expand: bool) -> dict:
    rows = []
    for q in queries:
        if q["type"] == "multi_intent":
            hits = kb.search_multi_intent(q["query"], limit=10)["merged"]
        else:
            hits = kb.search_services(q["query"], limit=10, alpha=alpha, expand=expand)
        ids = [h["service_id"] for h in hits]
        alias = {a: sid for sid, s in kb.services.items() for a in s.aliases}
        exp = [alias.get(e, e) for e in q["expected"]]
        missing_labels = [e for e in exp if e not in kb.services]
        rank = next((i + 1 for i, x in enumerate(ids) if x in exp), None)
        row = {"id": q["id"], "lang": q["lang"], "type": q["type"], "query": q["query"], "first_relevant_rank": rank,
               "hit@1": rank == 1, "hit@5": bool(rank and rank <= 5), "hit@10": bool(rank), "rr": 1 / rank if rank else 0.0,
               "top5": [f"{h['service_id']} ({h['score']})" for h in hits[:5]], "unknown_expected_ids": missing_labels}
        if q.get("expected_all"):
            groups = [g if isinstance(g, list) else [g] for g in q["expected_all"]]   # each item: one id or any-of list
            row["multi_intent_coverage@10"] = sum(1 for g in groups if any(alias.get(e, e) in ids for e in g)) / len(groups)
        rows.append(row)

    def agg(sel):
        return {"n": len(sel), "hit@1": round(mean(r["hit@1"] for r in sel), 3) if sel else None,
                "hit@5": round(mean(r["hit@5"] for r in sel), 3) if sel else None,
                "hit@10": round(mean(r["hit@10"] for r in sel), 3) if sel else None,
                "MRR@10": round(mean(r["rr"] for r in sel), 3) if sel else None}
    summary = {"all": agg(rows), "en": agg([r for r in rows if r["lang"] == "en"]), "ar": agg([r for r in rows if r["lang"] == "ar"])}
    for t in sorted({r["type"] for r in rows}):
        summary[t] = agg([r for r in rows if r["type"] == t])
    mi = [r["multi_intent_coverage@10"] for r in rows if "multi_intent_coverage@10" in r]
    if mi:
        summary["multi_intent_mean_coverage@10"] = round(mean(mi), 3)
    return {"summary": summary, "queries": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.8)
    args = ap.parse_args(argv)
    kb = KnowledgeBase.load()
    queries = json.loads((DATA / "eval" / "retrieval_queries.json").read_text(encoding="utf-8"))
    vec = kb._svc_vec
    res = {"vector_index": vec.meta if vec is not None else None,
           "configs": {"bm25_no_expansion": run(kb, queries, 1.0, False)["summary"],
                       "bm25_with_expansion": run(kb, queries, 1.0, True)["summary"]}}
    main_run = run(kb, queries, args.alpha, True)
    label = f"hybrid_alpha{args.alpha}_with_expansion" if vec is not None else "deployed_bm25_with_expansion_no_vector_index"
    res["configs"][label] = main_run["summary"]
    res["queries"] = main_run["queries"]
    write_json(DATA / "reports" / "retrieval_eval.json", res)
    lines = ["# Retrieval evaluation", "", f"Vector index: {res['vector_index']}", "",
             "| config | subset | n | hit@1 | hit@5 | hit@10 | MRR@10 |", "|---|---|---|---|---|---|---|"]
    for cfg, summ in res["configs"].items():
        for sub, m in summ.items():
            if isinstance(m, dict):
                lines.append(f"| {cfg} | {sub} | {m['n']} | {m['hit@1']} | {m['hit@5']} | {m['hit@10']} | {m['MRR@10']} |")
            else:
                lines.append(f"| {cfg} | {sub} | | | | {m} | |")
    lines += ["", "## Per-query (main config)", "", "| id | lang | type | query | first relevant rank | top-1 |", "|---|---|---|---|---|---|"]
    for r in main_run["queries"]:
        lines.append(f"| {r['id']} | {r['lang']} | {r['type']} | {r['query']} | {r['first_relevant_rank'] or 'miss'} | {r['top5'][0] if r['top5'] else ''} |")
    (DATA / "reports" / "retrieval_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(res["configs"], indent=1))
    misses = [r for r in main_run["queries"] if not r["hit@5"]]
    for r in misses:
        print("MISS@5", r["id"], r["query"], "->", r["top5"][:3])


if __name__ == "__main__":
    main()
