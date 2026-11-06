"""Integrity checks on the committed dataset (skipped when the data has not been built)."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"
pytestmark = pytest.mark.skipif(not any((DATA / "enriched" / f).exists() for f in ("services.jsonl", "services.jsonl.gz")),
                                reason="dataset not built")


def test_full_validation_passes():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from validate_dataset import validate
    rep = validate(DATA)
    assert rep["errors"] == 0, rep["error_samples"][:10]


def test_catalog_counts_match_official_source():
    rep = json.loads((DATA / "reports" / "catalog_ingest_report.json").read_text(encoding="utf-8"))
    assert rep["original_rows"] == rep["api_total_count_reported"] == rep["imported_rows"] + rep["rejected_rows"]


def test_metrash_claims_are_quoted():
    from knowledge_base.jsonl import read_jsonl
    for s in read_jsonl(DATA / "enriched" / "services.jsonl"):
        if s["metrash"] == "explicitly_supported":
            assert any(re.search(r"metrash|مطراش", e.get("quote") or "", re.I) for e in s["metrash_evidence"]), s["service_id"]


def test_blocking_edges_are_reviewed_and_quoted():
    from knowledge_base.jsonl import read_jsonl
    for d in read_jsonl(DATA / "graph" / "dependencies.jsonl"):
        if d["blocking"]:
            assert d["verification_status"] == "reviewed" and all(e.get("quote") for e in d["evidence"])


def test_eval_queries_reference_existing_services():
    from knowledge_base.loader import KnowledgeBase
    kb = KnowledgeBase.load(DATA)
    alias = {a for s in kb.services.values() for a in s.aliases}
    qs = json.loads((DATA / "eval" / "retrieval_queries.json").read_text(encoding="utf-8"))
    assert len(qs) >= 30 and sum(q["lang"] == "ar" for q in qs) >= 10
    for q in qs:
        for e in q["expected"]:
            assert e in kb.services or e in alias, (q["id"], e)


@pytest.mark.parametrize("query,expected", [
    ("أبي أجدد استمارة السيارة", "svc.request-to-renew-vehicle-registration"),
    ("ضاعت بطاقتي الشخصية", "svc.replace-lost-or-damaged-residence-permit-for-nonqataris"),
    ("renew my driving license", "svc.request-to-renew-driving-license"),
])
def test_app_search_regressions(query, expected):
    """Through the app's own knowledge.search_services (no vector index, as deployed)."""
    import sys
    sys.path.insert(0, str(ROOT))
    import knowledge
    ids = [r["id"] for r in knowledge.search_services(query, limit=3)]
    assert expected in ids, ids
