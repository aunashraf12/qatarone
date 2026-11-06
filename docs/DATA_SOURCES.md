# Data Sources

Only primary government sources substantiate service facts. Every record keeps its source ID, URL,
retrieval time and content hash (`data/provenance/sources.jsonl`).

## 1. Government E-Services Directory with Usage Statistics (open data)

| | |
|---|---|
| Publisher | Ministry of Communications and Technology, via the Qatar Open Data Portal |
| Dataset page | https://www.data.gov.qa/explore/dataset/government-e-services-directory-with-usage-statistics/ |
| Access method | Opendatasoft Explore API v2.1 – `GET /api/explore/v2.1/catalog/datasets/government-e-services-directory-with-usage-statistics/exports/json` (all rows) and the dataset metadata endpoint |
| Licence | **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/) – attribution: "Government E-Services Directory with Usage Statistics – Ministry of Communications and Technology, Qatar Open Data Portal (data.gov.qa), CC BY" |
| Dataset last modified | 2025-06-10 (from dataset metadata) |
| Snapshot | `data/raw/qatar_eservices_catalog_raw.json`, retrieved 2026-11-06 10:55 UTC, 1,692 rows, SHA-256 `089c97f5…4d4002` |
| Source ID | `src.datagovqa.eservices_directory` · licence class `open_data_cc_by` |

The raw bundle is committed unchanged (open licence) together with the normalised rows.

**robots.txt note.** `data.gov.qa/robots.txt` disallows `/api/` for generic crawlers. We did not crawl: the snapshot
is one user-directed call to the documented export endpoint the portal publishes for re-use of this
CC BY dataset (the same request a person makes by clicking "Export → JSON"). Refreshes should stay at that cadence.

**Access note.** The build container had no outbound route to `*.gov.qa`, so the export was executed from a
normal browser session (`scripts/browser/fetch_catalog.js`). `scripts/ingest_official_catalog.py --fetch`
performs the identical request where egress is available.

**Known limitations of the directory** (detected and flagged, never "fixed" by guessing):
* It is a historical snapshot (last modified June 2025); entries refer to Metrash2 naming and old portals
  (`portal.moi.gov.qa`, `http://` and non-standard ports) – see the `flags` on each record.
* 261 Hukoomi page slugs in the directory are absent from the current Hukoomi sitemap (renamed or retired).
* 86 titles contained mojibake (`â€“`) or CSV-escaped commas (`\,`) – repaired, flagged `text_repaired_mojibake_or_escape`.
* Usage numbers (`users_by_year`, `page_views`) are kept but only used as a tiny ranking prior.

## 2. Hukoomi – Qatar Government Portal service pages (EN + AR)

| | |
|---|---|
| Publisher | Hukoomi (Qatar e-Government portal) – content per service attributed to the providing ministry/agency |
| Discovery | Current sitemap `https://hukoomi.gov.qa/en/df/sitemap.xml` (2,072 `/en/services/*` pages) ∪ directory page URLs |
| Pages | `https://hukoomi.gov.qa/{en,ar}/services/<slug>` – both languages fetched |
| robots.txt | allows `/en/services/*` and `/ar/services/*` (disallows `/login/`, `/404/`, `/500/`, sitecore paths) |
| Method | GET only, no login, credentials omitted; content parsed from the page's `__NEXT_DATA__` JSON (`knowledge_base/hukoomi.py`) |
| Politeness | 4 concurrent workers × ≥350 ms pause (~1 req/s overall), 25 s timeout, 1 retry, resumable state |
| Source IDs | `src.hukoomi.<en|ar>.<slug>` · licence class `official_web_page` |

**Reuse.** Hukoomi content is not published under an open licence in the material we reviewed. We therefore:
* store facts in structured form plus **section-level passages** (evidence chunks) needed for citation, each
  with URL + retrieval date + attribution to the publishing ministry;
* do **not** store or commit raw HTML; the full parsed crawl (`data/raw/hukoomi_pages.jsonl`) is kept local and
  git-ignored; it can be regenerated with `scripts/browser/hukoomi_crawler.js` or `discover_sources.py --crawl`.
Before any public redistribution of `data/evidence/chunks.jsonl`, confirm Hukoomi's terms of use.

**Access note.** As with data.gov.qa, the container could not reach Hukoomi; the crawl ran in a
user-directed browser session using `scripts/browser/hukoomi_crawler.js` (same-origin fetches from
hukoomi.gov.qa, identical output format to the Python crawler).

## 3. Sources investigated but not used for facts

| source | status |
|---|---|
| portal.moi.gov.qa / www.moi.gov.qa | Not reachable from the build environment; MOI service facts are taken from the MOI-provided Hukoomi pages. Directory links to `portal.moi.gov.qa` are flagged `legacy_moi_portal_url`. |
| eservices.moi.gov.qa, Metrash | Authenticated transaction channels – never accessed. Recorded only as application URLs / channels mentioned by official pages. |
| www.moci.gov.qa, www.mol.gov.qa, www.moj.gov.qa, www.km.com.qa, ministry sites | Not crawled in this build (egress); their services are covered through the Hukoomi pages they publish. `knowledge_base/crawler.py` already allow-lists these domains for future refreshes. |
| External application URLs (~190 hosts) | Liveness could not be checked (browser CSP blocks cross-origin probes; no server egress). Stored as-is, never marked "verified". |
| News, blogs, social media | Not used. |

## 4. Curation layer (`data/curation/`)

Authored in this project and labelled `extraction_method: curated`:
* `reviews.jsonl` – services whose extracted fields were checked against the official text (see DATA_QUALITY.md
  for what "reviewed" means and who reviewed);
* `dependencies_curated.jsonl` – prerequisite edges; each carries a verbatim quote that the build verifies
  against the stored official passage (edges whose quote is not found are rejected);
* `state_producers.json` – which services can produce a user state, with rationale;
* `scenarios.json`, `data/eval/retrieval_queries.json` – evaluation fixtures.

## 5. Open-licence vs. other material

| file | content | licence class |
|---|---|---|
| data/raw/qatar_eservices_catalog_raw.json, data/catalog/* | open-data rows (+ derived) | CC BY 4.0 (attribute as above) |
| data/evidence/chunks.jsonl, data/enriched/* (descriptions, steps, fees text) | short passages / facts from Hukoomi | official web page, attribution kept; check terms before redistribution |
| data/curation/*, data/graph/*, data/eval/*, code | project-authored | project licence |
