#!/usr/bin/env python3
"""TASK B - enrich catalog services from official Hukoomi service pages (EN + AR).

Inputs
  data/catalog/services.jsonl, data/catalog/catalog_records.jsonl   (from ingest_official_catalog.py)
  data/raw/hukoomi_pages.jsonl          parsed pages (browser crawler or discover_sources.py --crawl)
  data/curation/reviews.jsonl           human review decisions (optional)

Outputs
  data/enriched/services.jsonl          every service (catalog-only ones included, clearly labelled)
  data/enriched/requirements.jsonl      eligibility / document / precondition requirements
  data/evidence/chunks.jsonl            source-linked passages (citation + semantic retrieval units)
  data/graph/pattern_dependencies.jsonl state -> service prerequisites mined from official text
  data/provenance/sources.jsonl         dataset + every page fetched
  data/conflicts/conflicts.jsonl        contradictions requiring review
  data/reports/enrichment_report.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base import enrich as E  # noqa: E402
from knowledge_base.jsonl import DATA, load_jsonl, write_json, write_jsonl  # noqa: E402
from knowledge_base.models import (Channel, Conflict, EvidenceRef, FactStatus, Fees, KnownText, Lang, LicenseClass,  # noqa: E402
                                   Lifecycle, Service, Source, Step, VerificationStatus)
from knowledge_base.providers import is_health, is_moi, provider_code, tier_for  # noqa: E402
from knowledge_base.textutil import canonical_url, dedupe, hukoomi_slug, nfc, service_id_from_slug  # noqa: E402

NOW = datetime.now(timezone.utc)
HUKOOMI_ATTRIB = "Hukoomi - Qatar Government Portal (hukoomi.gov.qa). Facts and short passages quoted for citation; content remains the property of its publisher."


def _dt(v):
    if not v:
        return None
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def page_ok(p) -> bool:
    return bool(p) and not p.get("error") and bool(p.get("sections"))


def build_service(base: Service | None, slug: str, pages: dict, cat_recs: list, notes: Counter):
    sid = service_id_from_slug(slug)
    en, ar = pages.get("en"), pages.get("ar")
    ps_en = E.parse_page_sections(en) if page_ok(en) else None
    ps_ar = E.parse_page_sections(ar) if page_ok(ar) else None

    sources, chunks = [], []
    for lang, p, ps in (("en", en, ps_en), ("ar", ar, ps_ar)):
        if not p:
            continue
        src_id = f"src.hukoomi.{lang}.{slug}"
        sources.append(Source(
            source_id=src_id, url=canonical_url(p.get("final_url") or p.get("url") or f"https://hukoomi.gov.qa/{lang}/services/{slug}"),
            title=p.get("service_name"), publisher="Hukoomi (Qatar Government Portal)", language=Lang(lang),
            source_type="service_page", license_class=LicenseClass.official_web_page, attribution=HUKOOMI_ATTRIB,
            retrieved_at=_dt(p.get("retrieved_at")), source_updated_at=_dt(p.get("sitemap_lastmod")),
            content_sha256=p.get("html_sha256"), http_status=p.get("http_status"),
            retrieval_status="ok" if page_ok(p) else "failed",
            retrieval_method=p.get("retrieval_method") or "hukoomi __NEXT_DATA__ parse",
            notes=p.get("error")))
        if ps:
            chunks.extend(E.make_chunks(sid, src_id, slug, ps, _dt(p.get("retrieved_at"))))

    ch_en = [c for c in chunks if c.language == Lang.en]
    ch_ar = [c for c in chunks if c.language == Lang.ar]
    meta_en = ps_en.meta if ps_en else {}
    meta_ar = ps_ar.meta if ps_ar else {}

    svc = base.model_copy(deep=True) if base else Service(service_id=sid, slug=slug)
    if not base:
        notes["hukoomi_only_services"] += 1
        svc.lifecycle.flags.append("not_in_open_data_catalog")
    svc.source_ids = dedupe(svc.source_ids + [s.source_id for s in sources])

    # identity ------------------------------------------------------------
    t_en = nfc((en or {}).get("service_name") or "") or None
    t_ar = nfc((ar or {}).get("service_name") or "") or None
    if t_en and svc.title_en and t_en.lower() != svc.title_en.lower():
        svc.alt_names.append(svc.title_en)
        svc.lifecycle.flags.append("title_changed_since_catalog")
        svc.title_en = t_en
    svc.title_en = svc.title_en or t_en
    if t_ar and svc.title_ar and t_ar != svc.title_ar:
        svc.alt_names.append(svc.title_ar)
        svc.title_ar = t_ar
    svc.title_ar = svc.title_ar or t_ar
    prov_page = meta_en.get("ProvidedBy")
    if prov_page and not svc.provider_en:
        svc.provider_en = prov_page
    if prov_page and svc.provider_en and prov_page.lower() != svc.provider_en.lower():
        svc.lifecycle.flags.append("provider_name_differs_from_catalog")
        svc.alt_names.append(f"provider: {prov_page}")
    svc.provider_ar = svc.provider_ar or meta_ar.get("ProvidedBy")
    svc.provider_code = provider_code(svc.provider_en)
    svc.is_moi = is_moi(svc.provider_en) or (prov_page or "").lower() == "ministry of interior"
    svc.tier = 1 if svc.is_moi else tier_for(svc.provider_en)
    cats_en = (en or {}).get("categories") or []
    cats_ar = (ar or {}).get("categories") or []
    svc.category_en = cats_en[0] if cats_en else svc.category_en
    svc.category_ar = cats_ar[0] if cats_ar else svc.category_ar
    svc.subcategories_en = (en or {}).get("subcategories") or []
    svc.subcategories_ar = (ar or {}).get("subcategories") or []
    svc.is_health = is_health(svc.provider_en, svc.title_en, svc.category_en)
    svc.service_type = meta_en.get("ServiceType") or svc.service_type
    kw = [k.strip() for p in (en, ar) if p for k in re.split(r"[,،]", p.get("meta_keywords") or "") if len(k.strip()) > 2]
    svc.search_terms = dedupe(svc.search_terms + kw + svc.subcategories_en + svc.subcategories_ar)
    svc.alt_names = dedupe(svc.alt_names)

    # urls / channels ----------------------------------------------------------
    if en: svc.official_urls["page_en"] = canonical_url(en.get("final_url") or en.get("url"))
    if ar: svc.official_urls["page_ar"] = canonical_url(ar.get("final_url") or ar.get("url"))
    channels = []
    for lang, ps, chs in (("en", ps_en, ch_en), ("ar", ps_ar, ch_ar)):
        if not ps:
            continue
        for l in ps.apply_links:
            href = l.get("href") or ""
            kind = E.classify_link(href)
            if href.startswith("/"):
                href = "https://hukoomi.gov.qa" + href
            svc.official_urls.setdefault(f"apply_{lang}", href)
            if lang == "en":
                channels.append(Channel(channel=kind, name=l.get("text") or None, url=href,
                                        evidence=[EvidenceRef(chunk_id=chs[0].chunk_id)] if chs else []))
    ext = svc.official_urls.get("external_en")
    apply_en = svc.official_urls.get("apply_en")
    if ext and apply_en and "mobile-apps" not in apply_en:
        from urllib.parse import urlparse
        if urlparse(ext).netloc != urlparse(apply_en).netloc:
            svc.lifecycle.flags.append("apply_url_changed_since_catalog")
    mref = E.metrash_evidence(chunks)
    if mref:
        svc.metrash, svc.metrash_evidence = "explicitly_supported", mref
        if not any(c.channel == "metrash" for c in channels):
            channels.append(Channel(channel="metrash", name="Metrash mobile app", evidence=mref[:1]))
    if E.find_sentences(ch_en, re.compile(r"service cent(er|re)s?|visit (any|one) of|customer service", re.I)):
        c, s = E.find_sentences(ch_en, re.compile(r"service cent(er|re)s?|visit (any|one) of|customer service", re.I))[0]
        channels.append(Channel(channel="service_center", name="Service centre (in person)", evidence=[E.ref(c, s)]))
    seen = set()
    svc.channels = [c for c in channels if not ((c.channel, c.url) in seen or seen.add((c.channel, c.url)))]

    # description ----------------------------------------------------------
    for lang, chs, attr in ((Lang.en, ch_en, "description_en"), (Lang.ar, ch_ar, "description_ar")):
        d = [c for c in chs if c.section == "description"]
        if d:
            setattr(svc, attr, KnownText(status=FactStatus.known, **{f"value_{lang.value}": d[0].text},
                                         evidence=[E.ref(d[0], d[0].text)]))
    # steps -----------------------------------------------------------------
    st_en, st_ar = E.extract_steps(ch_en), E.extract_steps(ch_ar)
    steps = []
    pair = len(st_en) == len(st_ar)
    phase, n = None, 0
    for i, (line, c) in enumerate(st_en or st_ar):
        if E.is_phase_header(line):
            phase = E.clean_step(line).rstrip(":").strip()
            continue
        n += 1
        s = Step(order=n, phase=phase, evidence=[E.ref(c, line)])
        if st_en:
            s.text_en = E.clean_step(line)
            if pair:
                s.text_ar = E.clean_step(st_ar[i][0])
                s.evidence.append(E.ref(st_ar[i][1], st_ar[i][0]))
        else:
            s.text_ar = E.clean_step(line)
        steps.append(s)
    svc.application_steps = steps
    svc.steps_status = FactStatus.known if steps else FactStatus.unknown

    # fees --------------------------------------------------------------------
    fees_en = E.extract_fees(ch_en, meta_en.get("ServiceFee"))
    fees_ar = E.extract_fees(ch_ar, meta_ar.get("ServiceFee"))
    fees = fees_en if fees_en.status != FactStatus.unknown else fees_ar
    if fees_en.status != FactStatus.unknown and fees_ar.raw_ar:
        fees.raw_ar = fees_ar.raw_ar
        fees.evidence = fees.evidence + fees_ar.evidence[:2]
    conflicts = E.fee_conflicts(sid, fees_en, fees_ar, meta_en.get("ServiceFee"), NOW)
    conflicts += E.fee_section_conflicts(sid, chunks, fees_en if fees_en.status != FactStatus.unknown else fees_ar, NOW)
    if conflicts:
        fees.status = FactStatus.conflicting
    svc.fees = fees

    # processing time / validity -------------------------------------------------
    for attr, rx in (("processing_time", E._PROC_TIME), ("validity", E._VALIDITY)):
        m_en, m_ar = E.first_match(chunks, rx, Lang.en), E.first_match(chunks, rx, Lang.ar)
        if m_en or m_ar:
            ev = [E.ref(m[0], m[1]) for m in (m_en, m_ar) if m]
            setattr(svc, attr, KnownText(status=FactStatus.known, value_en=m_en[1] if m_en else None,
                                         value_ar=m_ar[1] if m_ar else None, evidence=ev))
    add_en = [c.text for c in ch_en if c.section == "additional"]
    add_ar = [c.text for c in ch_ar if c.section == "additional"]
    svc.additional_info_en = "\n".join(add_en) or None
    svc.additional_info_ar = "\n".join(add_ar) or None

    # applicants, requirements, dependencies -------------------------------------
    types, trefs = E.extract_applicants(chunks)
    svc.applicant_types, svc.applicant_types_evidence = types, trefs
    reqs = E.extract_document_requirements(sid, chunks) + E.extract_eligibility(sid, chunks)
    sreqs, deps = E.extract_state_requirements(sid, chunks, NOW)
    reqs += sreqs
    svc.requirement_ids = [r.requirement_id for r in reqs]
    has_doc_section = any(c.section == "documents" for c in chunks)
    has_elig_section = any(c.section in ("eligibility", "conditions") for c in chunks)
    svc.documents_status = FactStatus.known if has_doc_section else FactStatus.unknown
    svc.eligibility_status = FactStatus.known if has_elig_section else FactStatus.unknown
    svc.dependency_ids = [d.dependency_id for d in deps]

    # lifecycle / verification ----------------------------------------------------
    lu = E.parse_last_updated(meta_en.get("kv:Last updated"))
    svc.lifecycle.page_last_updated = lu
    svc.lifecycle.in_current_portal = bool((en or {}).get("sitemap_lastmod") is not None or (en and en.get("in_sitemap", True)))
    if ps_en or ps_ar:
        svc.verification_status = VerificationStatus.source_extracted
        filled = sum([bool(steps), fees.status != FactStatus.unknown, has_doc_section or has_elig_section,
                      bool(ps_en and ps_ar)])
        svc.confidence = round(min(0.85, 0.55 + 0.075 * filled), 2)
        svc.last_verified_at = max((s.retrieved_at for s in sources if s.retrieved_at), default=None)
    elif en and en.get("http_status") in (404, 410, 500):
        # Hukoomi answers retired/renamed service URLs with HTTP 500 (no redirect)
        svc.verification_status = VerificationStatus.stale
        svc.lifecycle.flags.append(f"official_page_unavailable_http_{en.get('http_status')}")
        svc.confidence = 0.1
    svc.lifecycle.flags = sorted(set(svc.lifecycle.flags))
    return svc, sources, chunks, reqs, deps, conflicts


def main():
    cat_services = {s["service_id"]: Service.model_validate(s) for s in load_jsonl(DATA / "catalog" / "services.jsonl")}
    cat_records = load_jsonl(DATA / "catalog" / "catalog_records.jsonl")
    recs_by_sid = defaultdict(list)
    for r in cat_records:
        recs_by_sid[r["service_id"]].append(r)
    pages = defaultdict(dict)
    for p in load_jsonl(DATA / "raw" / "hukoomi_pages.jsonl"):
        pages[(p.get("slug") or "").lower()][p.get("lang")] = p
    sm = {}
    smf = DATA / "raw" / "hukoomi_sitemap_services.json"
    if smf.exists():
        sm = {hukoomi_slug(e["loc"]): e.get("lastmod") for e in json.loads(smf.read_text(encoding="utf-8")).get("entries", [])}

    reviews = {r["service_id"]: r for r in load_jsonl(DATA / "curation" / "reviews.jsonl")}
    notes = Counter()
    out_services, all_sources, all_chunks, all_reqs, all_deps, all_conf = {}, [], [], [], [], []
    dataset_src = load_jsonl(DATA / "provenance" / "dataset_source.jsonl")
    all_sources.extend(Source.model_validate(s) for s in dataset_src)

    # -- match current portal pages to catalog services (slugs were renamed, e.g. *-metrash2 -> *-metrash)
    def norm_slug(x):
        return re.sub(r"m(e)?trash-?2", "metrash", x or "")

    def norm_title(x):
        return re.sub(r"[^a-z0-9]+", " ", re.sub(r"m(e)?trash\s*2", "metrash", (x or "").lower())).strip()

    redirected = defaultdict(list)                # current slug -> old slugs that redirected to it
    for slug, langs in list(pages.items()):       # pages fetched under an old slug that redirected
        finals = {hukoomi_slug(p.get("final_url") or "") for p in langs.values()} - {None, slug}
        if len(finals) == 1:
            fs = finals.pop()
            for lang, p in langs.items():
                pages.setdefault(fs, {}).setdefault(lang, p)
            redirected[fs].append(slug)
            del pages[slug]
            notes["redirected_old_slug"] += 1
    cat_by_slug = {s.slug: s for s in cat_services.values() if s.slug}
    cat_by_norm = {norm_slug(k): v for k, v in cat_by_slug.items()}
    cat_by_title = {}
    for s in cat_services.values():
        cat_by_title.setdefault(norm_title(s.title_en), s)
    page_to_cat, matched_cat = {}, set()
    unloadable = []
    for slug in sorted(pages):
        title = (pages[slug].get("en") or {}).get("service_name")
        c = cat_by_slug.get(slug) or next((cat_by_slug[o] for o in redirected.get(slug, []) if o in cat_by_slug), None) \
            or cat_by_norm.get(norm_slug(slug)) or (cat_by_title.get(norm_title(title)) if title else None)
        if c is None:
            cands = [v for k, v in cat_by_slug.items() if (k.startswith(slug) or slug.startswith(k)) and abs(len(k) - len(slug)) <= 2]
            c = cands[0] if len(cands) == 1 else None
        if c is not None and c.service_id not in matched_cat:
            page_to_cat[slug] = c
            matched_cat.add(c.service_id)
            notes["matched_exact_slug" if c.slug == slug else "matched_renamed_slug_or_title"] += 1

    for slug in sorted(pages):
        if not any(page_ok(p) or p.get("http_status") for p in pages[slug].values()):
            continue
        base = page_to_cat.get(slug)
        if base is None and service_id_from_slug(slug) in matched_cat:
            continue
        if base is None and not any(page_ok(p) for p in pages[slug].values()):
            # sitemap page that failed to load and has no directory record: nothing verifiable to store
            unloadable.append({"slug": slug, "http_status": [p.get("http_status") for p in pages[slug].values()],
                               "errors": [p.get("error") for p in pages[slug].values()]})
            notes["portal_page_failed_no_catalog_record"] += 1
            continue
        svc, sources, chunks, reqs, deps, conf = build_service(base, slug, pages[slug], [], notes)
        if base is not None:
            svc.service_id = base.service_id
            if base.slug != slug:
                svc.aliases = dedupe(svc.aliases + [service_id_from_slug(slug)])
                svc.lifecycle.flags = sorted(set(svc.lifecycle.flags + ["slug_renamed_since_catalog"]))
            svc.slug = slug
            sid_new = service_id_from_slug(slug)
            for c in chunks:
                c.service_id = base.service_id
            for r in reqs:
                r.service_id = base.service_id
                r.requirement_id = r.requirement_id.replace(f"req.{sid_new}.", f"req.{base.service_id}.")
            for d in deps:
                d.target_node = base.service_id
                d.dependency_id = d.dependency_id.replace(f"dep.{sid_new}.", f"dep.{base.service_id}.")
            for cf in conf:
                cf.service_id = base.service_id
                cf.conflict_id = cf.conflict_id.replace(f"conf.{sid_new}.", f"conf.{base.service_id}.")
            svc.requirement_ids = [r.requirement_id for r in reqs]
            svc.dependency_ids = [d.dependency_id for d in deps]
        if sm:
            svc.lifecycle.in_current_portal = slug in sm
            if slug not in sm:
                svc.lifecycle.flags = sorted(set(svc.lifecycle.flags + ["not_in_current_hukoomi_sitemap"]))
        if svc.service_id in out_services:
            notes["duplicate_page_for_service"] += 1
            continue
        out_services[svc.service_id] = svc
        all_sources += sources; all_chunks += chunks; all_reqs += reqs; all_deps += deps; all_conf += conf

    for sid, s in cat_services.items():
        if sid in out_services:
            continue
        svc = s.model_copy(deep=True)
        if sm:
            svc.lifecycle.in_current_portal = False if (s.slug and s.slug not in sm) else svc.lifecycle.in_current_portal
            if s.slug and s.slug not in sm:
                svc.lifecycle.flags = sorted(set(svc.lifecycle.flags + ["not_in_current_hukoomi_sitemap"]))
        out_services[sid] = svc
        notes["catalog_only_no_page"] += 1

    # catalog-only services without a Hukoomi slug
    for sid, s in cat_services.items():
        out_services.setdefault(sid, s)

    # human reviews -----------------------------------------------------------------
    chunk_ids = {c.chunk_id for c in all_chunks}
    for sid, rv in reviews.items():
        svc = out_services.get(sid)
        if not svc:
            notes["review_for_unknown_service"] += 1
            continue
        if svc.verification_status == VerificationStatus.catalog_only:
            notes["review_skipped_no_source"] += 1
            continue
        svc.verification_status = VerificationStatus.reviewed
        svc.confidence = max(svc.confidence, float(rv.get("confidence", 0.95)))
        svc.last_verified_at = _dt(rv.get("reviewed_at")) or svc.last_verified_at
        svc.review_notes = rv.get("notes")
        for k, v in (rv.get("overrides") or {}).items():
            if k == "metrash" and v == "not_stated":
                svc.metrash, svc.metrash_evidence = "not_stated", []
            elif k == "applicant_types":
                svc.applicant_types = v
            elif k == "add_search_terms":
                svc.search_terms = dedupe(svc.search_terms + v)
            elif k == "steps_invalid" and v:
                # official page shows content that does not belong to this service -> do not expose it as steps
                svc.application_steps, svc.steps_status = [], FactStatus.unknown
                svc.lifecycle.flags = sorted(set(svc.lifecycle.flags + ["official_page_content_mismatch"]))
                all_conf.append(Conflict(conflict_id=f"conf.{sid}.content_mismatch", service_id=sid, field="application_steps",
                                         description=str(v), claims=[{"source_id": x} for x in svc.source_ids if x.startswith("src.hukoomi")],
                                         resolution="manual", requires_review=True, detected_at=NOW))
            elif k == "fees_unknown" and v:
                svc.fees = Fees(status=FactStatus.unknown)
                svc.lifecycle.flags = sorted(set(svc.lifecycle.flags + ["fees_withheld_by_reviewer"]))
        for r in all_reqs:
            if r.service_id == sid and r.requirement_id not in set(rv.get("reject_requirements") or []):
                if rv.get("confirm_all_requirements") or r.requirement_id in set(rv.get("confirm_requirements") or []):
                    r.verification_status = VerificationStatus.reviewed
        rejected = set(rv.get("reject_requirements") or [])
        if rejected:
            all_reqs = [r for r in all_reqs if r.requirement_id not in rejected]
            svc.requirement_ids = [x for x in svc.requirement_ids if x not in rejected]
        rejected_d = set(rv.get("reject_dependencies") or [])
        if rejected_d:
            all_deps = [d for d in all_deps if d.dependency_id not in rejected_d]
            svc.dependency_ids = [x for x in svc.dependency_ids if x not in rejected_d]

    services = sorted(out_services.values(), key=lambda s: s.service_id)
    write_jsonl(DATA / "enriched" / "services.jsonl", services)
    write_jsonl(DATA / "enriched" / "requirements.jsonl", sorted(all_reqs, key=lambda r: r.requirement_id))
    write_jsonl(DATA / "evidence" / "chunks.jsonl", sorted(all_chunks, key=lambda c: c.chunk_id))
    write_jsonl(DATA / "graph" / "pattern_dependencies.jsonl", sorted(all_deps, key=lambda d: d.dependency_id))
    write_jsonl(DATA / "provenance" / "sources.jsonl", sorted(all_sources, key=lambda s: s.source_id))
    write_jsonl(DATA / "conflicts" / "conflicts.jsonl", sorted(all_conf, key=lambda c: c.conflict_id))
    write_jsonl(DATA / "reports" / "unloadable_portal_pages.jsonl", unloadable)

    vs = Counter(s.verification_status.value for s in services)
    nonhealth_enriched = [s for s in services if s.verification_status in (VerificationStatus.source_extracted, VerificationStatus.reviewed) and not s.is_health]
    report = {
        "generated_at": NOW.isoformat(), "services_total": len(services), "verification_status": vs,
        "enriched_non_health": len(nonhealth_enriched),
        "enriched_moi": sum(1 for s in nonhealth_enriched if s.is_moi),
        "moi_total": sum(1 for s in services if s.is_moi),
        "metrash_explicit": sum(1 for s in services if s.metrash == "explicitly_supported"),
        "metrash_explicit_moi": sum(1 for s in services if s.metrash == "explicitly_supported" and s.is_moi),
        "with_steps": sum(1 for s in services if s.steps_status == FactStatus.known),
        "fees": Counter(s.fees.status.value for s in services),
        "with_documents_section": sum(1 for s in services if s.documents_status == FactStatus.known),
        "with_eligibility_section": sum(1 for s in services if s.eligibility_status == FactStatus.known),
        "processing_time_known": sum(1 for s in services if s.processing_time.status == FactStatus.known),
        "evidence_chunks": len(all_chunks), "chunks_by_lang": Counter(c.language.value for c in all_chunks),
        "requirements": len(all_reqs), "requirements_by_kind": Counter(r.kind.value for r in all_reqs),
        "pattern_dependencies": len(all_deps), "pattern_dependency_types": Counter(d.relationship.value for d in all_deps),
        "conflicts": len(all_conf), "sources": len(all_sources),
        "source_retrieval_status": Counter(s.retrieval_status for s in all_sources),
        "flags": Counter(f for s in services for f in s.lifecycle.flags), "notes": notes,
        "tiers_enriched": Counter(s.tier for s in nonhealth_enriched),
    }
    write_json(DATA / "reports" / "enrichment_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
