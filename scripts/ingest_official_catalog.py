#!/usr/bin/env python3
"""TASK A - ingest the official 'Government E-Services Directory with Usage Statistics'.

Source: https://www.data.gov.qa/explore/dataset/government-e-services-directory-with-usage-statistics/
Licence: CC BY 4.0 (publisher: Ministry of Communications and Technology)

Two ways to obtain the raw bundle (both produce ``data/raw/qatar_eservices_catalog_raw.json``):

1. ``--fetch``: call the documented Opendatasoft Explore API v2.1 ``/exports/json`` endpoint
   directly (needs outbound access to www.data.gov.qa).
2. ``scripts/browser/fetch_catalog.js``: run in a normal browser session on www.data.gov.qa
   when server-side egress is blocked (this is how the committed snapshot was obtained).

Outputs
  data/catalog/catalog_records.jsonl   normalised rows (CatalogRecord) - one per original row
  data/catalog/services.jsonl          catalog-level Service records (deduplicated)
  data/provenance/sources.jsonl        (dataset source entry; merged with other sources later)
  data/reports/catalog_ingest_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.jsonl import DATA, write_json, write_jsonl  # noqa: E402
from knowledge_base.models import (CatalogRecord, LicenseClass, Lifecycle, Service, ServiceMode, Source,  # noqa: E402
                                   UsageStats, VerificationStatus)
from knowledge_base.providers import is_health, is_moi, provider_code, tier_for  # noqa: E402
from knowledge_base.textutil import canonical_url, clean_catalog_text, hukoomi_slug, service_id_from_slug, sha256_text, slugify  # noqa: E402

DATASET_ID = "government-e-services-directory-with-usage-statistics"
API_BASE = f"https://www.data.gov.qa/api/explore/v2.1/catalog/datasets/{DATASET_ID}"
DATASET_SOURCE_ID = "src.datagovqa.eservices_directory"
RAW_PATH = DATA / "raw" / "qatar_eservices_catalog_raw.json"
UA = "QatarOne-KB/1.0 (open-data ingestion; hackathon research)"

MODE_MAP = {"Online": ServiceMode.online, "Offline": ServiceMode.offline,
            "Hybrid (Online and Offline)": ServiceMode.hybrid}


def fetch_bundle(path: Path) -> dict:
    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    meta = get(API_BASE)
    time.sleep(1)
    records = get(API_BASE + "/exports/json")
    bundle = {"retrieved_at": datetime.now(timezone.utc).isoformat(),
              "retrieval_method": "Opendatasoft Explore API v2.1 exports/json (python urllib)",
              "source_url": API_BASE + "/exports/json", "dataset_metadata": meta,
              "record_count": len(records), "records": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    return bundle


def _dt(v):
    if not v:
        return None
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def _int(v):
    try:
        return int(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def flags_for(r: dict) -> list[str]:
    f = []
    ext_en, ext_ar = r.get("external_url_english") or "", r.get("external_url_arabic") or ""
    urls = " ".join(str(r.get(k) or "") for k in r if "url" in k).lower()
    blob = (urls + " " + (r.get("title_english") or "")).lower()
    if not ext_en and not ext_ar:
        f.append("external_url_missing")
    if "metrash2" in blob or "metrash 2" in blob:
        f.append("legacy_metrash2_reference")
    if "portal.moi.gov.qa" in urls:
        f.append("legacy_moi_portal_url")
    for u in (ext_en, ext_ar):
        if u.startswith("http://"):
            f.append("non_https_external_url")
            break
    for u in (ext_en, ext_ar):
        p = urlparse(u)
        if p.port not in (None, 80, 443):
            f.append("nonstandard_port_external_url")
            break
    if "hukoomi.gov.qa" in ext_en:
        f.append("external_url_is_hukoomi")
    if ext_en and ext_ar and urlparse(ext_en).netloc != urlparse(ext_ar).netloc:
        f.append("en_ar_external_host_mismatch")
    if not r.get("service_mode"):
        f.append("service_mode_missing")
    upd = _dt(r.get("recent_updation_date"))
    if upd and upd.year < 2023:
        f.append("catalog_entry_not_updated_since_2022")
    if any(clean_catalog_text(r.get(k)) != (r.get(k) or "").strip() for k in ("title_english", "title_arabic") if r.get(k)):
        f.append("text_repaired_mojibake_or_escape")
    if not hukoomi_slug(r.get("page_url_english") or ""):
        f.append("no_hukoomi_page")
    return sorted(set(f))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download a fresh snapshot via the API first")
    ap.add_argument("--raw", default=str(RAW_PATH))
    args = ap.parse_args(argv)

    raw_path = Path(args.raw)
    bundle = fetch_bundle(raw_path) if args.fetch else json.loads(raw_path.read_text(encoding="utf-8"))
    rows = bundle["records"]
    meta = (bundle.get("dataset_metadata") or {}).get("metas", {}).get("default", {})
    retrieved_at = _dt(bundle.get("retrieved_at"))

    ds_source = Source(
        source_id=DATASET_SOURCE_ID, url=f"https://www.data.gov.qa/explore/dataset/{DATASET_ID}/",
        title=meta.get("title") or "Government E-Services Directory with Usage Statistics",
        publisher=meta.get("publisher"), source_type="open_dataset", license_class=LicenseClass.open_data_cc_by,
        license=meta.get("license"), license_url=meta.get("license_url"),
        attribution=f"{meta.get('title')} - {meta.get('publisher')}, Qatar Open Data Portal (data.gov.qa), {meta.get('license')}",
        retrieved_at=retrieved_at, source_updated_at=_dt(meta.get("modified")),
        content_sha256=sha256_text(json.dumps(rows, ensure_ascii=False, sort_keys=True)),
        retrieval_method=bundle.get("retrieval_method"), retrieval_status="ok",
        notes=f"export endpoint: {bundle.get('source_url')}; records: {len(rows)}")

    records, rejected = [], []
    for i, r in enumerate(rows):
        slug = hukoomi_slug(r.get("page_url_english") or "") or hukoomi_slug(r.get("page_url_arabic") or "")
        if not (r.get("title_english") or r.get("title_arabic")):
            rejected.append({"row_index": i, "reason": "no title", "row": r})
            continue
        sid = service_id_from_slug(slug) if slug else "svc.x-" + slugify(f"{r.get('service_provider_english')}-{r.get('title_english')}")
        mode_raw = r.get("service_mode")
        records.append(CatalogRecord(
            record_id=f"cat.{i:04d}", row_index=i, service_id=sid,
            provider_en=clean_catalog_text(r.get("service_provider_english")) or None,
            provider_ar=clean_catalog_text(r.get("service_provider_arabic")) or None,
            title_en=clean_catalog_text(r.get("title_english")) or None, title_ar=clean_catalog_text(r.get("title_arabic")) or None,
            service_mode=MODE_MAP.get(mode_raw, ServiceMode.unknown), service_mode_raw=mode_raw,
            page_url_en=r.get("page_url_english"), page_url_ar=r.get("page_url_arabic"),
            external_url_en=r.get("external_url_english"), external_url_ar=r.get("external_url_arabic"),
            users_by_year=_int(r.get("users_by_year")), page_views=_int(r.get("page_views")),
            created_date=_dt(r.get("created_date")), recent_updation_date=_dt(r.get("recent_updation_date")),
            flags=flags_for(r), source_id=DATASET_SOURCE_ID,
            raw_sha256=sha256_text(json.dumps(r, ensure_ascii=False, sort_keys=True))))

    # deduplicate by service_id (same Hukoomi page) and by canonical external URL+title
    by_sid: dict[str, list[CatalogRecord]] = {}
    for rec in records:
        by_sid.setdefault(rec.service_id, []).append(rec)
    dup_groups = {k: [r.record_id for r in v] for k, v in by_sid.items() if len(v) > 1}

    services = []
    for sid, recs in by_sid.items():
        rec = max(recs, key=lambda r: (r.recent_updation_date or datetime.min.replace(tzinfo=timezone.utc)))
        urls = {}
        if rec.page_url_en: urls["catalog_page_en"] = canonical_url(rec.page_url_en)
        if rec.page_url_ar: urls["catalog_page_ar"] = canonical_url(rec.page_url_ar)
        if rec.external_url_en: urls["external_en"] = rec.external_url_en
        if rec.external_url_ar: urls["external_ar"] = rec.external_url_ar
        services.append(Service(
            service_id=sid, slug=sid.removeprefix("svc."), title_en=rec.title_en, title_ar=rec.title_ar,
            provider_en=rec.provider_en, provider_ar=rec.provider_ar, provider_code=provider_code(rec.provider_en),
            is_moi=is_moi(rec.provider_en), is_health=is_health(rec.provider_en, rec.title_en),
            tier=tier_for(rec.provider_en), service_mode=rec.service_mode, official_urls=urls,
            source_ids=[DATASET_SOURCE_ID], catalog_record_ids=[r.record_id for r in recs],
            usage=UsageStats(users_by_year=rec.users_by_year, page_views=rec.page_views, as_of=ds_source.source_updated_at),
            lifecycle=Lifecycle(catalog_created_at=rec.created_date, catalog_updated_at=rec.recent_updation_date,
                                flags=sorted({f for r in recs for f in r.flags})),
            verification_status=VerificationStatus.catalog_only, confidence=0.3))

    services.sort(key=lambda s: s.service_id)
    write_jsonl(DATA / "catalog" / "catalog_records.jsonl", records)
    write_jsonl(DATA / "catalog" / "services.jsonl", services)
    write_jsonl(DATA / "provenance" / "dataset_source.jsonl", [ds_source])
    if rejected:
        write_jsonl(DATA / "reports" / "catalog_rejected.jsonl", rejected)

    flag_counts = Counter(f for r in records for f in r.flags)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": ds_source.model_dump(mode="json"),
        "api_total_count_reported": bundle.get("record_count"),
        "original_rows": len(rows), "imported_rows": len(records), "rejected_rows": len(rejected),
        "unique_services_after_dedup": len(services), "duplicate_groups": dup_groups,
        "providers": Counter(r.provider_en for r in records).most_common(),
        "service_modes": Counter(r.service_mode_raw for r in records).most_common(),
        "flags": flag_counts.most_common(),
        "tiers": Counter(s.tier for s in services), "moi_services": sum(s.is_moi for s in services),
        "health_services": sum(s.is_health for s in services),
        "arabic_title_coverage": sum(1 for r in records if r.title_ar) / max(1, len(records)),
    }
    write_json(DATA / "reports" / "catalog_ingest_report.json", report)
    print(json.dumps({k: report[k] for k in ("original_rows", "imported_rows", "rejected_rows",
                                             "unique_services_after_dedup", "moi_services", "health_services")}, indent=1))
    print("flags:", dict(flag_counts))


if __name__ == "__main__":
    main()
