"""Shared fixtures: a tiny, fully synthetic bilingual dataset (no network, no real data needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from knowledge_base import enrich as E  # noqa: E402
from knowledge_base.hukoomi import extract_from_html  # noqa: E402
from knowledge_base.jsonl import write_jsonl  # noqa: E402
from knowledge_base.models import (Dependency, DependencyType, EvidenceRef, FactStatus, KnownText, Lang,  # noqa: E402
                                   LicenseClass, NodeType, Service, Source, StateNode, VerificationStatus)


def next_data_html(title, provider, desc_html, steps_html, fees_html, extra_sections=(), lang="en", submit="https://eservices.moi.gov.qa/x"):
    """Build a Hukoomi-like page (the real site embeds sections in __NEXT_DATA__)."""
    def section(title_, comps):
        return {"componentName": "SingleColumnPlaceHolder", "fields": {"Title": {"value": title_}},
                "placeholders": {"SingleColumnPlaceHolder": comps}}
    left = [
        section("Service Description" if lang == "en" else "وصف الخدمة", [{
            "componentName": "ServiceDescription",
            "fields": {"SubTitle": desc_html, "ServiceType": "E-Service", "ProvidedBy": provider, "ServiceFee": "Paid",
                       "Link": {"href": submit, "text": "Submit"},
                       "Services": json.dumps([{"Key": "Last updated", "Value": "20240102T030405Z"}])}}]),
        section("Steps" if lang == "en" else "الخطوات", [{"componentName": "RichTextComponent",
                                                        "fields": {"Heading": {"value": "Instructions"}, "Description": {"value": steps_html}}}]),
        section("Fees" if lang == "en" else "الرسوم", [{"componentName": "RichTextComponent",
                                                     "fields": {"Heading": {"value": "Fees"}, "Description": {"value": fees_html}}}]),
    ] + list(extra_sections)
    nd = {"props": {"pageProps": {"layoutData": {"sitecore": {"route": {
        "itemLanguage": lang, "serviceName": title, "categories": ["Transportation"], "subcategories": ["Driving"],
        "fields": {"MetaKeyWord": {"value": "traffic, licence"}, "MetaDescription": {"value": "x"}},
        "placeholders": {"MainPlaceHolder": [{"componentName": "DoubleColumnPlaceHolder", "fields": {},
                                              "placeholders": {"LeftColumnPlaceHolder": left}}]}}}}}}}
    return f'<html><head></head><body><script id="__NEXT_DATA__" type="application/json">{json.dumps(nd)}</script></body></html>'


@pytest.fixture
def renew_dl_pages():
    en = next_data_html(
        "Request to Renew Driving License", "Ministry of Interior",
        "<p>Qatari citizens and residents holding smart ID cards may submit a request to renew their driving licenses.</p>",
        "<ul><li>Log in with your smartcard to the e-services portal of MOI.</li><li>Pay due fees and print receipt.</li></ul>",
        "<ul><li>QR500 for Qataris (ten years).</li><li>QR250 for residents (five years).</li></ul>",
        extra_sections=[{"componentName": "SingleColumnPlaceHolder", "fields": {"Title": {"value": "Additional Information"}},
                         "placeholders": {"x": [{"componentName": "RichTextComponent", "fields": {"Description": {"value":
                         "<ul><li>You can also renew the driving license through Metrash mobile app.</li><li>All traffic violations must be paid before renewal.</li></ul>"}}}]}}])
    ar = next_data_html(
        "طلب تجديد رخصة القيادة", "وزارة الداخلية",
        "<p>يمكن للمواطنين والمقيمين من حاملي البطاقة الذكية تقديم طلب لتجديد رخصة القيادة.</p>",
        "<ul><li>تسجيل الدخول بالبطاقة الذكية إلى بوابة الخدمات الإلكترونية.</li><li>سداد الرسوم وطباعة الإيصال.</li></ul>",
        "<ul><li>500 ر.ق للقطريين.</li><li>250 ر.ق للمقيمين.</li></ul>", lang="ar")
    pages = {}
    for lang, html in (("en", en), ("ar", ar)):
        rec = extract_from_html(html, f"https://hukoomi.gov.qa/{lang}/services/request-to-renew-driving-license")
        rec.update({"key": f"{lang}:request-to-renew-driving-license", "lang": lang, "slug": "request-to-renew-driving-license",
                    "http_status": 200, "retrieved_at": "2026-11-06T10:00:00+00:00", "html_sha256": "x", "sitemap_lastmod": None})
        pages[lang] = rec
    return pages


def _src(sid, lang="en"):
    return Source(source_id=sid, url=f"https://hukoomi.gov.qa/{lang}/services/x", source_type="service_page",
                  license_class=LicenseClass.official_web_page, language=Lang(lang))


@pytest.fixture
def mini_kb(tmp_path, renew_dl_pages):
    """Write a small dataset to tmp_path/data and return the directory."""
    data = tmp_path / "data"
    sid = "svc.request-to-renew-driving-license"
    chunks = []
    for lang, p in renew_dl_pages.items():
        ps = E.parse_page_sections(p)
        chunks += E.make_chunks(sid, f"src.hukoomi.{lang}.dl", "request-to-renew-driving-license", ps, None)
    desc = next(c for c in chunks if c.section == "description" and c.language == Lang.en)
    fees = E.extract_fees([c for c in chunks if c.language == Lang.en], "Paid")
    reqs, deps = E.extract_state_requirements(sid, chunks, __import__("datetime").datetime(2026, 11, 6))
    # simulate a reviewer confirming the mined "violations must be paid" edge
    deps = [d.model_copy(update={"verification_status": VerificationStatus.reviewed, "blocking": True,
                                 "extraction_method": "curated"})
            if d.source_node == "state:no_outstanding_traffic_violations" else d for d in deps]
    svc = Service(service_id=sid, slug="request-to-renew-driving-license", title_en="Request to Renew Driving License",
                  title_ar="طلب تجديد رخصة القيادة", provider_en="Ministry of Interior", provider_code="MOI", is_moi=True, tier=1,
                  description_en=KnownText(status=FactStatus.known, value_en=desc.text, evidence=[EvidenceRef(chunk_id=desc.chunk_id, quote=desc.text)]),
                  fees=fees, metrash="explicitly_supported", metrash_evidence=E.metrash_evidence(chunks),
                  source_ids=["src.hukoomi.en.dl", "src.hukoomi.ar.dl"], verification_status=VerificationStatus.source_extracted,
                  requirement_ids=[r.requirement_id for r in reqs], confidence=0.8, official_urls={"page_en": "https://hukoomi.gov.qa/en/services/request-to-renew-driving-license"})
    svc2 = Service(service_id="svc.view-and-pay-traffic-violations", title_en="View and Pay Traffic Violations",
                   title_ar="الاستعلام عن المخالفات المرورية ودفعها", provider_en="Ministry of Interior", is_moi=True, tier=1,
                   aliases=["svc.view-and-pay-traffic-violations-old"])
    svc3 = Service(service_id="svc.apply-for-commercial-register-renewal", title_en="Apply for Commercial Register Renewal",
                   title_ar="طلب تجديد السجل التجاري", provider_en="Ministry of Commerce and Industry", provider_code="MOCI", tier=2)
    state = StateNode(node_id="state:no_outstanding_traffic_violations", label_en="No outstanding traffic violations",
                      satisfied_by_service_ids=["svc.view-and-pay-traffic-violations"])
    states = [state] + [StateNode(node_id=n, label_en=n) for n in {d.source_node for d in deps} if n != state.node_id]
    write_jsonl(data / "enriched" / "services.jsonl", [svc, svc2, svc3])
    write_jsonl(data / "enriched" / "requirements.jsonl", reqs)
    write_jsonl(data / "evidence" / "chunks.jsonl", chunks)
    write_jsonl(data / "provenance" / "sources.jsonl", [_src("src.hukoomi.en.dl"), _src("src.hukoomi.ar.dl", "ar")])
    write_jsonl(data / "graph" / "dependencies.jsonl", deps)
    write_jsonl(data / "graph" / "state_nodes.jsonl", states)
    return data
