#!/usr/bin/env python3
"""Evaluate realistic life-event scenarios end to end (discovery -> agency -> URLs -> evidence -> dependencies).

For each scenario in data/curation/scenarios.json (EN, plus an Arabic phrasing when given):
  * discovery: multi-intent search; which expected services appear in the top 10
  * agency: provider of each expected service
  * URLs: official page / application URL present
  * evidence: documents / eligibility / fees known or explicitly unknown (never invented)
  * dependencies: reviewed (blocking) vs advisory edges in the composed journey
  * missing knowledge: what the system must tell the user it does not know
Writes data/reports/scenario_eval.json and data/reports/scenario_eval.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.jsonl import DATA, write_json  # noqa: E402
from knowledge_base.loader import KnowledgeBase  # noqa: E402


def main():
    kb = KnowledgeBase.load()
    scenarios = json.loads((DATA / "curation" / "scenarios.json").read_text(encoding="utf-8"))
    out = []
    md = ["# Scenario evaluation", "",
          "Discovery = expected services found in the top-10 multi-intent search results. "
          "Evidence columns show what the official sources publish; `unknown` means not published in the accessible source.", ""]
    for sc in scenarios:
        row = {"id": sc["id"], "query_en": sc["query_en"], "query_ar": sc.get("query_ar")}
        for lang in ("en", "ar"):
            q = sc.get(f"query_{lang}")
            if not q:
                continue
            res = kb.search_multi_intent(q, limit=10)
            ids = [h["service_id"] for h in res["merged"]]
            row[f"found_{lang}"] = [g for g in sc["goal_service_ids"] if g in ids]
            row[f"recall@10_{lang}"] = round(len(row[f"found_{lang}"]) / len(sc["goal_service_ids"]), 3)
            row[f"top5_{lang}"] = ids[:5]
        if sc.get("intents_en"):
            # what an LLM intent decomposer would hand the KB (the KB itself never sees the scenario answer key)
            found = set()
            for intent in sc["intents_en"]:
                found |= {h["service_id"] for h in kb.search_services(intent, limit=5)}
            row["found_with_intents"] = [g for g in sc["goal_service_ids"] if g in found]
            row["recall@5_with_intents"] = round(len(row["found_with_intents"]) / len(sc["goal_service_ids"]), 3)
        services = []
        for g in sc["goal_service_ids"]:
            s = kb.services.get(g)
            if not s:
                services.append({"service_id": g, "status": "NOT IN DATASET"})
                continue
            services.append({
                "service_id": g, "title_en": s.title_en, "provider": s.provider_en, "verification": s.verification_status.value,
                "page_url": s.official_urls.get("page_en") or s.official_urls.get("catalog_page_en"),
                "apply_url": s.official_urls.get("apply_en") or s.official_urls.get("external_en"),
                "metrash": s.metrash, "fees": s.fees.status.value, "documents": s.documents_status.value,
                "eligibility": s.eligibility_status.value, "steps": s.steps_status.value,
                "requirements": len(kb.get_requirements(g)),
            })
        j = kb.build_journey([g for g in sc["goal_service_ids"] if g in kb.services], sc.get("user_states", []))
        row["services"] = services
        row["journey"] = {"nodes": len(j["nodes"]), "edges": len(j["edges"]),
                          "blocking_edges": [e["id"] for e in j["edges"] if e["blocking"]],
                          "advisory_edges": sum(1 for e in j["edges"] if not e["blocking"]),
                          "parallel_groups": j["parallel_groups"], "missing_knowledge": j["missing_knowledge"]}
        out.append(row)
        md += [f"## {sc['id']}: {sc['query_en']}", ""]
        if sc.get("query_ar"):
            md += [f"Arabic: {sc['query_ar']}", ""]
        md += [f"Discovery recall@10 from the raw message: EN {row.get('recall@10_en')} | AR {row.get('recall@10_ar', 'n/a')}; "
               f"with LLM-style intents ({'; '.join(sc.get('intents_en', []))}): recall@5 {row.get('recall@5_with_intents', 'n/a')}", "",
               "| service | agency | verification | Metrash | fees | documents | eligibility | page |", "|---|---|---|---|---|---|---|---|"]
        for s in services:
            if s.get("status"):
                md.append(f"| {s['service_id']} | NOT IN DATASET | | | | | | |")
            else:
                md.append(f"| {s['title_en']} | {s['provider']} | {s['verification']} | {s['metrash']} | {s['fees']} | "
                          f"{s['documents']} | {s['eligibility']} | {s['page_url']} |")
        md += ["", f"Journey: {row['journey']['nodes']} nodes, {row['journey']['edges']} edges, "
               f"{len(row['journey']['blocking_edges'])} reviewed blocking edges, {row['journey']['advisory_edges']} advisory edges, "
               f"{len(row['journey']['parallel_groups'])} levels. Missing knowledge items: {len(row['journey']['missing_knowledge'])}.",
               "", f"Notes: {sc.get('notes', '')}", ""]
    summary = {"scenarios": len(out),
               "mean_recall@10_en": round(sum(r.get("recall@10_en", 0) for r in out) / len(out), 3),
               "mean_recall@10_ar": round(sum(r["recall@10_ar"] for r in out if "recall@10_ar" in r) /
                                          max(1, sum(1 for r in out if "recall@10_ar" in r)), 3),
               "mean_recall@5_with_intents": round(sum(r.get("recall@5_with_intents", 0) for r in out) / len(out), 3)}
    write_json(DATA / "reports" / "scenario_eval.json", {"summary": summary, "scenarios": out})
    md.insert(2, f"Summary: {json.dumps(summary)}\n")
    (DATA / "reports" / "scenario_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    for r in out:
        print(r["id"], r.get("recall@10_en"), r.get("recall@10_ar"), r.get("recall@5_with_intents"), "blocking:", len(r["journey"]["blocking_edges"]))


if __name__ == "__main__":
    main()
