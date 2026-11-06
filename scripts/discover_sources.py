#!/usr/bin/env python3
"""Discover official source pages to enrich, and (optionally) crawl them.

Discovery inputs (all official):
  * data/catalog/catalog_records.jsonl  - Hukoomi page URLs listed in the open-data directory
  * the current Hukoomi sitemap (https://hukoomi.gov.qa/en/df/sitemap.xml), either fetched with
    ``--fetch-sitemap`` or read from ``data/raw/hukoomi_sitemap_services.json`` (written by the
    browser crawler).

Outputs:
  data/provenance/crawl_targets.jsonl   one target per (service slug, language)
  data/reports/discovery_report.json    catalog vs. current-portal reconciliation

With ``--crawl`` the targets are fetched with the polite crawler (robots.txt, allow-list, rate limit,
retries, resumable state, change detection) and parsed into ``data/raw/hukoomi_pages.jsonl`` - the
same format the browser crawler (scripts/browser/hukoomi_crawler.js) produces.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knowledge_base.crawler import PoliteCrawler, domain_allowed  # noqa: E402
from knowledge_base.hukoomi import extract_from_html  # noqa: E402
from knowledge_base.jsonl import DATA, load_jsonl, write_json, write_jsonl  # noqa: E402
from knowledge_base.textutil import hukoomi_slug  # noqa: E402

SITEMAP_URL = "https://hukoomi.gov.qa/en/df/sitemap.xml"
SITEMAP_CACHE = DATA / "raw" / "hukoomi_sitemap_services.json"


def load_sitemap(fetch: bool) -> dict:
    if fetch:
        crawler = PoliteCrawler(DATA / "cache" / "sitemap_state.json", DATA / "reports" / "crawl_log.jsonl")
        res = crawler.fetch(SITEMAP_URL)
        if res.error:
            raise SystemExit(f"sitemap fetch failed: {res.error}")
        xml = res.body.decode("utf-8", "replace")
        entries = []
        for block in re.findall(r"<url>(.*?)</url>", xml, re.S):
            loc = re.search(r"<loc>([^<]+)", block)
            mod = re.search(r"<lastmod>([^<]+)", block)
            if loc and re.match(r"^https://hukoomi\.gov\.qa/en/services/[^/]+$", loc.group(1)):
                entries.append({"loc": loc.group(1), "lastmod": mod.group(1) if mod else None})
        data = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "sitemap_url": SITEMAP_URL, "entries": entries}
        write_json(SITEMAP_CACHE, data)
        return data
    if SITEMAP_CACHE.exists():
        return json.loads(SITEMAP_CACHE.read_text(encoding="utf-8"))
    return {"entries": []}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch-sitemap", action="store_true")
    ap.add_argument("--crawl", action="store_true", help="fetch targets with the polite crawler")
    ap.add_argument("--refresh", action="store_true", help="re-fetch pages already crawled (change detection)")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)

    cat = load_jsonl(DATA / "catalog" / "catalog_records.jsonl")
    sm = load_sitemap(args.fetch_sitemap)
    sm_slugs = {hukoomi_slug(e["loc"]): e.get("lastmod") for e in sm.get("entries", [])}
    cat_slugs = {}
    for r in cat:
        s = hukoomi_slug(r.get("page_url_en") or "")
        if s:
            cat_slugs[s] = r["record_id"]

    targets = []
    for slug in sorted(set(sm_slugs) | set(cat_slugs)):
        for lang in ("en", "ar"):
            url = f"https://hukoomi.gov.qa/{lang}/services/{slug}"
            targets.append({"key": f"{lang}:{slug}", "lang": lang, "slug": slug, "url": url,
                            "in_sitemap": slug in sm_slugs, "in_catalog": slug in cat_slugs,
                            "sitemap_lastmod": sm_slugs.get(slug), "allowlisted": domain_allowed(url)})
    write_jsonl(DATA / "provenance" / "crawl_targets.jsonl", targets)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sitemap_retrieved_at": sm.get("retrieved_at"), "sitemap_service_pages": len(sm_slugs),
        "catalog_service_pages": len(cat_slugs),
        "in_both": len(set(sm_slugs) & set(cat_slugs)),
        "catalog_only_not_in_current_sitemap": sorted(set(cat_slugs) - set(sm_slugs)),
        "sitemap_only_not_in_catalog": len(set(sm_slugs) - set(cat_slugs)),
        "targets": len(targets),
    }
    write_json(DATA / "reports" / "discovery_report.json", report)
    print({k: v if not isinstance(v, list) else len(v) for k, v in report.items()})

    if args.crawl:
        out_path = DATA / "raw" / "hukoomi_pages.jsonl"
        existing = {r["key"]: r for r in load_jsonl(out_path)}
        crawler = PoliteCrawler(DATA / "cache" / "crawl_state.json", DATA / "reports" / "crawl_log.jsonl")

        def handle(t, res):
            rec = {"key": t["key"], "lang": t["lang"], "slug": t["slug"], "http_status": res.status,
                   "retrieved_at": datetime.now(timezone.utc).isoformat(), "html_sha256": res.sha256,
                   "sitemap_lastmod": t.get("sitemap_lastmod")}
            rec.update(extract_from_html(res.body.decode("utf-8", "replace"), res.final_url))
            existing[t["key"]] = rec

        stats = crawler.crawl(targets, handle, refresh=args.refresh, limit=args.limit)
        write_jsonl(out_path, sorted(existing.values(), key=lambda r: r["key"]))
        failed = [v for v in crawler.state.values() if not v.get("ok")]
        write_jsonl(DATA / "reports" / "crawl_failures.jsonl", failed)
        print("crawl:", stats)


if __name__ == "__main__":
    main()
