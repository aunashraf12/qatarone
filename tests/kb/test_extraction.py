from datetime import datetime

from knowledge_base import enrich as E
from knowledge_base.hukoomi import extract_from_html, html_to_text
from knowledge_base.models import DependencyType, FactStatus, Lang, RequirementKind


def _chunks(pages):
    out = []
    for lang, p in pages.items():
        out += E.make_chunks("svc.t", f"src.{lang}", "t", E.parse_page_sections(p), None)
    return out


def test_next_data_extraction_sections(renew_dl_pages):
    en = renew_dl_pages["en"]
    assert en["service_name"] == "Request to Renew Driving License"
    titles = [s["section"] for s in en["sections"]]
    assert titles[:3] == ["Service Description", "Steps", "Fees"]
    ps = E.parse_page_sections(en)
    assert set(ps.texts) >= {"description", "steps", "fees", "additional"}
    assert ps.meta["ProvidedBy"] == "Ministry of Interior"
    assert ps.meta["kv:Last updated"] == "20240102T030405Z"
    assert ps.apply_links[0]["href"].startswith("https://eservices.moi.gov.qa")


def test_missing_next_data_is_reported_not_guessed():
    assert extract_from_html("<html>nothing</html>", "u")["error"] == "no_next_data"


def test_html_to_text_lists_and_links():
    t, links = html_to_text('<ul><li>A <a href="https://x.gov.qa">portal</a></li><li>B</li></ul>')
    assert t.splitlines() == ["- A portal", "- B"]
    assert links == [{"href": "https://x.gov.qa", "text": "portal"}]


def test_chunks_preserve_arabic_and_citation_ids(renew_dl_pages):
    chunks = _chunks(renew_dl_pages)
    ar = [c for c in chunks if c.language == Lang.ar]
    assert ar and all(c.chunk_id.startswith("ev.t.ar.") for c in ar)
    assert any("رخصة القيادة" in c.text for c in ar)
    assert all(c.source_id in ("src.en", "src.ar") for c in chunks)


def test_fee_extraction_amounts_quotes_and_free():
    chunks = _chunks({"en": {"lang": "en", "sections": [{"section": "Fees", "component": "RichTextComponent",
                                                         "texts": [{"key": "Description", "text": "- QR500 for Qataris.\n- QR250 for residents."}]}]}})
    fees = E.extract_fees(chunks, "Paid")
    assert fees.status == FactStatus.known and [i.amount_qar for i in fees.items] == [500, 250]
    assert all(i.evidence[0].quote in chunks[0].text for i in fees.items)
    free = _chunks({"en": {"lang": "en", "sections": [{"section": "Fees", "component": "RichTextComponent",
                                                       "texts": [{"key": "Description", "text": "No fees are required for this service."}]}]}})
    f2 = E.extract_fees(free, "Free")
    assert f2.status == FactStatus.not_applicable and f2.is_free is True
    none = E.extract_fees([], None)
    assert none.status == FactStatus.unknown and none.is_free is None


def test_tiered_fee_uses_fee_not_range_bound():
    chunks = _chunks({"en": {"lang": "en", "sections": [{"section": "Fees", "component": "RichTextComponent",
                                                         "texts": [{"key": "Description", "text": "- From QR1 to QR5,000: applicable fees are QR100."}]}]}})
    assert [i.amount_qar for i in E.extract_fees(chunks, None).items] == [100]


def test_arabic_fee_amounts():
    assert E.amounts_in("500 ر.ق للقطريين") == [500.0]


def test_metrash_requires_positive_statement(renew_dl_pages):
    chunks = _chunks(renew_dl_pages)
    refs = E.metrash_evidence(chunks)
    assert refs and "Metrash" in refs[0].quote
    neg = _chunks({"en": {"lang": "en", "sections": [{"section": "Additional Information", "component": "RichTextComponent",
                                                      "texts": [{"key": "Description", "text": "This service is not available through Metrash app."}]}]}})
    assert E.metrash_evidence(neg) == []


def test_state_prerequisites_are_classified_conservatively(renew_dl_pages):
    reqs, deps = E.extract_state_requirements("svc.t", _chunks(renew_dl_pages), datetime(2026, 1, 1))
    by_state = {d.source_node: d for d in deps}
    qid = by_state["state:has_valid_qid"]
    assert qid.relationship == DependencyType.conditional_prerequisite and "portal" in qid.condition
    viol = by_state["state:no_outstanding_traffic_violations"]
    assert viol.relationship == DependencyType.required_prerequisite      # "must be paid"
    assert all(not d.blocking for d in deps)                              # pattern edges never block
    assert all(d.evidence and d.evidence[0].quote for d in deps)
    assert any(r.kind == RequirementKind.precondition_state for r in reqs)


def test_inverted_state_mention_is_not_a_prerequisite():
    chunks = _chunks({"en": {"lang": "en", "sections": [{"section": "Additional Information", "component": "RichTextComponent",
                                                         "texts": [{"key": "Description", "text": "- Vehicle Registration should be expired."}]}]}})
    _, deps = E.extract_state_requirements("svc.t", chunks, datetime(2026, 1, 1))
    assert deps[0].relationship == DependencyType.unverified_possible


def test_document_section_items_become_requirements():
    chunks = _chunks({"en": {"lang": "en", "sections": [{"section": "Required Documents", "component": "TableResolver",
                                                         "texts": [{"key": "text", "text": "Copy of passport"}, {"key": "style", "text": "Bold"},
                                                                   {"key": "text", "text": "Copy of passport"},
                                                                   {"key": "text", "text": "Attested marriage certificate"}]}]}})
    reqs = E.extract_document_requirements("svc.t", chunks)
    names = [r.document_name for r in reqs]
    assert names == ["Copy of passport", "Attested marriage certificate"]     # deduplicated, verbatim
    assert reqs[0].readiness_checkable and "expiry_date" in reqs[0].readiness_fields
    assert reqs[1].attestation_required is True


def test_retired_page_marks_service_stale(tmp_path):
    import importlib.util, sys
    from knowledge_base.models import Service
    spec = importlib.util.spec_from_file_location("enrich_services", str(__import__("pathlib").Path(__file__).resolve().parent.parent.parent / "scripts" / "enrich_services.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base = Service(service_id="svc.old-x", slug="old-x", title_en="Old X", provider_en="Ministry of Interior")
    page = {"key": "en:old-x", "lang": "en", "slug": "old-x", "http_status": 500, "error": "http_500",
            "url": "https://hukoomi.gov.qa/en/services/old-x", "retrieved_at": "2026-11-06T10:00:00+00:00"}
    from collections import Counter
    svc, sources, chunks, reqs, deps, conf = mod.build_service(base, "old-x", {"en": page}, [], Counter())
    assert svc.verification_status.value == "stale" and "official_page_unavailable_http_500" in svc.lifecycle.flags
    assert sources[0].retrieval_status == "failed" and chunks == [] and reqs == []
