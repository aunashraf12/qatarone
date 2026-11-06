import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from knowledge_base.graph import DependencyGraph, to_react_flow
from knowledge_base.loader import KnowledgeBase
from knowledge_base.models import (Dependency, DependencyType, EvidenceRef, NodeType, StateNode, VerificationStatus)

ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture
def no_network(monkeypatch):
    def guard(*a, **k):
        raise RuntimeError("network access attempted during offline test")
    monkeypatch.setattr(socket, "socket", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


def test_offline_search_english_and_arabic(mini_kb, no_network):
    kb = KnowledgeBase.load(mini_kb)
    assert kb.search_services("renew my driving licence")[0]["service_id"] == "svc.request-to-renew-driving-license"
    assert kb.search_services("تجديد رخصة القيادة")[0]["service_id"] == "svc.request-to-renew-driving-license"
    assert kb.search_services("أبي أجدد السجل التجاري")[0]["service_id"] == "svc.apply-for-commercial-register-renewal"
    assert kb.search_services("pay my fines")[0]["service_id"] == "svc.view-and-pay-traffic-violations"   # colloquial expansion


def test_search_filters(mini_kb):
    kb = KnowledgeBase.load(mini_kb)
    assert all(h["provider_code"] == "MOCI" for h in kb.search_services("renew", {"provider": "MOCI"}))
    assert all(h["metrash"] == "explicitly_supported" for h in kb.search_services("renew", {"metrash": True}))
    assert kb.search_services("renew", {"min_verification": "reviewed"}) == []


def test_get_service_reports_unknowns_and_citations(mini_kb):
    kb = KnowledgeBase.load(mini_kb)
    rec = kb.get_service("svc.request-to-renew-driving-license")
    assert "required_documents" in rec["unknown_fields"] and "fees" not in rec["unknown_fields"]
    assert rec["evidence"] and all(e["url"] for e in rec["evidence"])
    assert {s["source_id"] for s in rec["sources"]} == {"src.hukoomi.en.dl", "src.hukoomi.ar.dl"}


def test_missing_source_handling(mini_kb):
    kb = KnowledgeBase.load(mini_kb)
    rec = kb.get_service("svc.apply-for-commercial-register-renewal")       # catalog-only, no sources
    assert rec["sources"] == [] and rec["evidence"] == []
    assert set(rec["unknown_fields"]) >= {"fees", "steps", "required_documents", "eligibility"}
    assert rec["verification_status"] == "catalog_only"
    assert kb.get_service("svc.does-not-exist") is None
    assert kb.get_service("svc.view-and-pay-traffic-violations-old")["service_id"] == "svc.view-and-pay-traffic-violations"


def test_retrieve_evidence_preserves_citations(mini_kb):
    kb = KnowledgeBase.load(mini_kb)
    ev = kb.retrieve_evidence("fees for residents", ["svc.request-to-renew-driving-license"], limit=3)
    assert ev and ev[0]["section"] == "fees" and "QR250" in ev[0]["text"]
    assert ev[0]["chunk_id"] in kb.chunks and ev[0]["source_id"] in kb.sources
    ar = kb.retrieve_evidence("الرسوم للمقيمين", language="ar")
    assert ar and ar[0]["language"] == "ar"


def test_dependencies_and_journey(mini_kb):
    kb = KnowledgeBase.load(mini_kb)
    deps = kb.get_dependencies("svc.request-to-renew-driving-license")
    assert any(d["source_node"] == "state:no_outstanding_traffic_violations" for d in deps)
    j = kb.build_journey(["svc.request-to-renew-driving-license"])
    ids = {n["id"] for n in j["nodes"]}
    assert "svc.view-and-pay-traffic-violations" in ids           # producer of the required state
    assert any(m["field"] == "documents" for m in j["missing_knowledge"])
    rf = kb.build_journey(["svc.request-to-renew-driving-license"], react_flow=True)
    assert {"nodes", "edges"} <= set(rf) and all("position" in n for n in rf["nodes"])
    satisfied = kb.build_journey(["svc.request-to-renew-driving-license"], user_states=["state:no_outstanding_traffic_violations"])
    assert "svc.view-and-pay-traffic-violations" not in {n["id"] for n in satisfied["nodes"]}


def _d(i, s, t, rel=DependencyType.required_prerequisite, st=NodeType.service):
    return Dependency(dependency_id=i, source_node=s, source_type=st, target_node=t, target_type=NodeType.service,
                      relationship=rel, explanation="x", evidence=[EvidenceRef(chunk_id="c", quote="q")],
                      verification_status=VerificationStatus.reviewed, blocking=True, extraction_method="curated")


def test_cycle_detection():
    g = DependencyGraph([_d("1", "svc.a", "svc.b"), _d("2", "svc.b", "svc.c"), _d("3", "svc.c", "svc.a")], [])
    assert g.find_cycles() == [["svc.a", "svc.b", "svc.c"]]
    assert any(e.startswith("cycle") for e in g.validate({"svc.a", "svc.b", "svc.c"}))
    ok = DependencyGraph([_d("1", "svc.a", "svc.b"), _d("2", "svc.b", "svc.c")], [])
    assert ok.find_cycles() == []


def test_cycle_through_state_producers():
    st = StateNode(node_id="state:s", label_en="s", satisfied_by_service_ids=["svc.b"])
    g = DependencyGraph([_d("1", "state:s", "svc.a", st=NodeType.state), _d("2", "svc.a", "svc.b")], [st])
    assert g.find_cycles()


def test_validate_rejects_unknown_nodes_and_duplicates():
    g = DependencyGraph([_d("1", "svc.a", "svc.zz"), _d("1", "svc.a", "svc.b")], [])
    errs = g.validate({"svc.a", "svc.b"})
    assert any("unknown node svc.zz" in e for e in errs) and any("duplicate" in e for e in errs)


def test_parallel_branches_in_journey():
    deps = [_d("1", "svc.p1", "svc.goal"), _d("2", "svc.p2", "svc.goal")]
    j = DependencyGraph(deps, []).journey(["svc.goal"])
    groups = j.parallel_groups()
    assert groups[0] == ["svc.p1", "svc.p2"] and groups[-1] == ["svc.goal"]
    rf = to_react_flow(j)
    xs = {n["id"]: n["position"]["x"] for n in rf["nodes"]}
    assert xs["svc.p1"] == xs["svc.p2"] < xs["svc.goal"]


def test_unverified_edges_hidden_by_default():
    d = Dependency(dependency_id="u", source_node="state:x", source_type=NodeType.state, target_node="svc.g",
                   target_type=NodeType.service, relationship=DependencyType.unverified_possible, explanation="?",
                   verification_status=VerificationStatus.unverified, extraction_method="pattern")
    g = DependencyGraph([d], [])
    assert g.get_dependencies("svc.g") == [] and len(g.get_dependencies("svc.g", include_unverified=True)) == 1


def test_ingest_dedup_and_flags(tmp_path):
    raw = tmp_path / "data" / "raw" / "qatar_eservices_catalog_raw.json"
    raw.parent.mkdir(parents=True)
    row = {"service_provider_english": "Ministry of Interior", "service_provider_arabic": "وزارة الداخلية",
           "title_english": "Renew X via Metrash2", "title_arabic": "تجديد", "users_by_year": "5", "page_views": 3,
           "created_date": "2021-01-01T00:00:00+00:00", "recent_updation_date": "2024-01-01T00:00:00+00:00",
           "service_mode": "Online", "page_url_english": "https://hukoomi.gov.qa/en/service/renew-x",
           "page_url_arabic": "https://hukoomi.gov.qa/ar/service/renew-x", "external_url_english": "http://portal.moi.gov.qa:8080/x",
           "external_url_arabic": "http://portal.moi.gov.qa:8080/x"}
    dup = dict(row, recent_updation_date="2025-01-01T00:00:00+00:00")
    bad = dict(row, title_english=None, title_arabic=None)
    raw.write_text(json.dumps({"retrieved_at": "2026-11-06T00:00:00Z", "records": [row, dup, bad],
                               "dataset_metadata": {"metas": {"default": {"title": "T", "license": "CC BY"}}}}), encoding="utf-8")
    env = {"QATARONE_KB_DATA": str(tmp_path / "data"), "PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "ingest_official_catalog.py")], check=True, env=env, capture_output=True)
    rep = json.loads((tmp_path / "data" / "reports" / "catalog_ingest_report.json").read_text(encoding="utf-8"))
    assert rep["original_rows"] == 3 and rep["imported_rows"] == 2 and rep["rejected_rows"] == 1
    assert rep["unique_services_after_dedup"] == 1 and list(rep["duplicate_groups"].values()) == [["cat.0000", "cat.0001"]]
    flags = dict(rep["flags"])
    for f in ("legacy_metrash2_reference", "legacy_moi_portal_url", "non_https_external_url", "nonstandard_port_external_url"):
        assert flags.get(f) == 2


def test_app_adapter_matches_existing_record_shape(mini_kb):
    from knowledge_base.adapter import search_app_records, to_app_record
    kb = KnowledgeBase.load(mini_kb)
    rec = to_app_record(kb, "svc.request-to-renew-driving-license")
    for key in ("id", "title", "agency", "summary", "source_url", "service_url", "requirements", "verified_on", "keywords"):
        assert key in rec
    assert rec["source_url"].startswith("https://hukoomi.gov.qa/") and rec["metrash"] == "explicitly_supported"
    assert any("violations" in r for r in rec["requirements"])
    cat = to_app_record(kb, "svc.apply-for-commercial-register-renewal")
    assert cat["caveats"] and cat["requirements"] == []          # catalog-only: no invented requirements
    assert search_app_records(kb, "renew driving licence")[0]["id"] == "svc.request-to-renew-driving-license"


def test_large_files_round_trip_gzip(tmp_path, monkeypatch):
    from knowledge_base import jsonl
    monkeypatch.setattr(jsonl, "GZIP_THRESHOLD", 10)
    p = tmp_path / "x.jsonl"
    jsonl.write_jsonl(p, [{"a": "تجربة"}] * 5)
    assert not p.exists() and jsonl.gz_path(p).exists() and jsonl.data_exists(p)
    assert jsonl.load_jsonl(p) == [{"a": "تجربة"}] * 5
    first = jsonl.gz_path(p).read_bytes()
    jsonl.write_jsonl(p, [{"a": "تجربة"}] * 5)
    assert jsonl.gz_path(p).read_bytes() == first             # reproducible bytes
