#!/usr/bin/env python3
"""Print a compact review worksheet (extracted fields next to the source passages) for given service IDs.

    python scripts/review_worksheet.py svc.request-to-renew-driving-license svc.extend-visa
    python scripts/review_worksheet.py --moi-top 40          # most-viewed MOI services with an official page

A reviewer compares each structured field with the passages, then records the decision in
data/curation/reviews.jsonl (confirm / reject requirement or dependency IDs, overrides, notes).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.loader import KnowledgeBase  # noqa: E402


def show(kb: KnowledgeBase, sid: str, max_chars: int) -> None:
    rec = kb.get_service(sid)
    if not rec:
        print(f"### {sid}: NOT FOUND\n")
        return
    print(f"### {sid}  [{rec['verification_status']}]  {rec['title_en']} | {rec['title_ar']}")
    print(f"provider={rec['provider_en']}  metrash={rec['metrash']}  fees={rec['fees']['status']} "
          f"{[i['amount_qar'] for i in rec['fees']['items']]}  unknown={rec['unknown_fields']}  flags={rec['lifecycle']['flags']}")
    for e in rec["evidence"]:
        if e["language"] == "en":
            print(f"  <{e['section']}> {e['text'][:max_chars]}".replace("\n", " / "))
    for r in rec["requirements"]:
        print(f"  REQ {r['requirement_id']} {r['kind']}/{r['necessity']} :: {(r['text_en'] or r['text_ar'] or r['document_name'] or '')[:140]}")
    for d in rec["dependencies"]:
        q = d["evidence"][0]["quote"] if d["evidence"] else ""
        print(f"  DEP {d['dependency_id']} {d['relationship']} {d['source_node']} cond={d['condition']} :: {(q or '')[:120]}")
    for c in rec["conflicts"]:
        print(f"  CONFLICT {c['conflict_id']}: {c['description']} {[x.get('value') for x in c['claims']]}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--moi-top", type=int)
    ap.add_argument("--max-chars", type=int, default=700)
    a = ap.parse_args()
    kb = KnowledgeBase.load()
    ids = list(a.ids)
    if a.moi_top:
        cands = [s for s in kb.services.values() if s.is_moi and s.verification_status.value == "source_extracted"]
        cands.sort(key=lambda s: -((s.usage.page_views if s.usage else 0) or 0))
        ids += [s.service_id for s in cands[: a.moi_top]]
    for sid in ids:
        show(kb, sid, a.max_chars)


if __name__ == "__main__":
    main()
