# Dataset Architecture

QatarOne-KB is a local-first, evidence-first knowledge base of Qatar government services. It is designed
so an LLM never has to (and is never allowed to) invent a requirement: every structured fact points to a
passage of an official source, and every gap is an explicit `unknown`.

```
 data.gov.qa open dataset (CC BY)          Hukoomi sitemap + service pages (EN/AR)
          │  ingest_official_catalog.py              │  discover_sources.py / browser crawler
          ▼                                          ▼
 data/raw/qatar_eservices_catalog_raw.json   data/raw/hukoomi_pages.jsonl (local only)
          │                                          │
          ▼                                          ▼
 data/catalog/{catalog_records,services}.jsonl ──► enrich_services.py ──► data/enriched/services.jsonl
                                                      │                    data/enriched/requirements.jsonl
                                                      │                    data/evidence/chunks.jsonl
                                                      │                    data/provenance/sources.jsonl
                                                      │                    data/conflicts/conflicts.jsonl
                                                      ▼                    data/graph/pattern_dependencies.jsonl
 data/curation/{reviews, dependencies_curated, state_producers, scenarios} ─► build_dependency_graph.py
                                                      ▼
                         data/graph/{dependencies, state_nodes}.jsonl, data/graph/scenarios/*.json
                                                      ▼
            validate_dataset.py · build_embeddings.py · evaluate_retrieval.py · evaluate_scenarios.py
                                                      ▼
                              knowledge_base/ (loader · search · vector · graph)
```

## Layout

```
knowledge_base/          Python library (import this)
  models.py              Pydantic v2 schema (Service, Source, EvidenceChunk, Requirement, Dependency, Conflict, StateNode, CatalogRecord)
  loader.py              KnowledgeBase: search_services / search_multi_intent / get_service / retrieve_evidence /
                         get_requirements / get_dependencies / build_journey
  search.py              BM25 (field-weighted, bilingual) + score fusion
  synonyms.py            curated colloquial / Arabic query expansion (search only)
  vector.py              local vector index (sentence-transformers + FAISS, or NumPy hash fallback)
  graph.py               dependency graph, Tarjan cycle detection, journey composition, React Flow export
  enrich.py              section parsing, chunking, fee/steps/Metrash/requirement/prerequisite extraction
  hukoomi.py             __NEXT_DATA__ parser for Hukoomi pages (Python port of the browser crawler)
  crawler.py             polite crawler (allow-list, robots.txt, rate limit, retries, hashing, resumable)
  textutil.py providers.py jsonl.py
scripts/                 pipeline steps (each is idempotent and re-runnable)
  ingest_official_catalog.py  discover_sources.py  enrich_services.py  build_dependency_graph.py
  build_embeddings.py  validate_dataset.py  evaluate_retrieval.py  evaluate_scenarios.py  run_pipeline.py
  browser/fetch_catalog.js  browser/hukoomi_crawler.js   (collectors for egress-restricted build machines)
data/
  raw/                   official snapshots (catalog JSON committed; page crawl kept local - see DATA_SOURCES.md)
  catalog/               normalised open-data rows + catalog-level services
  enriched/              services.jsonl (all services) + requirements.jsonl
  evidence/              chunks.jsonl (citation + retrieval units)
  graph/                 dependencies.jsonl, state_nodes.jsonl, pattern_dependencies.jsonl, scenarios/*.json
  provenance/            sources.jsonl, dataset_source.jsonl, crawl_targets.jsonl
  conflicts/             conflicts.jsonl
  curation/              human/agent review layer (reviews, curated edges, state producers, scenarios)
  eval/                  labelled retrieval queries
  reports/               ingest / discovery / enrichment / graph / validation / retrieval / scenario reports
  index/                 vector indexes (git-ignored build artifacts)
tests/                   pytest suite (offline)
docs/                    this documentation
```

## Storage

All records are UTF-8 JSONL (Arabic unescaped). Files larger than 5 MB are written as `<name>.jsonl.gz` (reproducible
gzip, `mtime=0`) so every file stays below the 10 MB limit above which Hugging Face Spaces require Git LFS; all
readers (`knowledge_base.jsonl.read_jsonl`) accept either form. Currently compressed: `enriched/services.jsonl.gz`,
`evidence/chunks.jsonl.gz`.

## Entities

| entity | key | purpose |
|---|---|---|
| `CatalogRecord` | `record_id` (`cat.NNNN` = row index) | normalised copy of one open-data row, with quality `flags` and `raw_sha256` of the original row |
| `Service` | `service_id` (`svc.<hukoomi-slug>`) | one government service; identity, provider, tier, channels, steps, fees, statuses, lifecycle, verification |
| `Source` | `source_id` (`src.datagovqa.*`, `src.hukoomi.<lang>.<slug>`) | provenance: URL, language, licence class, retrieval time, content hash, HTTP status |
| `EvidenceChunk` | `chunk_id` (`ev.<slug>.<lang>.<section>.<n>`) | a section of an official page; unit of citation and retrieval |
| `Requirement` | `requirement_id` | eligibility / document / precondition-state / account requirement with `necessity`, `condition`, readiness hooks, evidence |
| `StateNode` | `state:*` | a user state (e.g. `state:has_valid_qid`) + curated list of services that can produce it |
| `Dependency` | `dep.*` (mined) / `cur.*` (curated) | directed prerequisite edge with type, condition, quoted evidence, verification status, `blocking` |
| `Conflict` | `conf.*` | contradictory official statements kept side by side |

### Service IDs
`svc.` + the Hukoomi slug from the open-data catalog. When Hukoomi later renamed a page
(e.g. `…-through-metrash2` → `…-through-metrash`) the catalog ID is kept as canonical and the current slug is
stored in `slug` + `aliases`, so IDs remain stable across refreshes. Hukoomi pages not present in the catalog
get IDs from their current slug and the flag `not_in_open_data_catalog`.

### Unknown vs not required
Facts use `FactStatus`: `known`, `unknown`, `not_applicable` (source explicitly says none), `conflicting`.
`Fees.is_free` is `True` only when a source says no fee applies; otherwise `None`. `documents_status` is
`unknown` unless the page has a *Required Documents* section — documents mentioned elsewhere become pattern
requirements without changing that status. Validators refuse `known`/`not_applicable` without evidence.

### Dependency semantics
* `required_prerequisite` – an official sentence with an explicit modal ("must", "shall", "should", "يجب", "يشترط"…)
* `conditional_prerequisite` – as above but with a condition (`condition` holds it)
* `documentary_requirement` – a document listed under Required Documents / "Submit/attach …" steps
* `recommended_sequence`, `related_independent` – non-blocking ordering / relatedness
* `unverified_possible` – the state is mentioned but the text does not establish a requirement
* `blocking=True` is allowed only for `verification_status=reviewed` edges with verbatim quotes (schema-enforced).
  Pattern-mined edges are advisory until reviewed.

Edges go `prerequisite → dependent`. Most edges are `state → service`; service-to-service paths arise from
`StateNode.satisfied_by_service_ids` ("produces" edges) or from explicit curated `service → service` edges.
This keeps the difference between *a user state* (holding a QID) and *a service* (applying for an RP) explicit.

## Ingestion pipeline
1. **Catalog** – the Opendatasoft Explore API v2.1 `exports/json` endpoint returns all rows in one call.
   Rows are preserved verbatim in the raw bundle and normalised (Unicode NFC, mojibake repair, CSV-escaped
   commas), deduplicated by Hukoomi slug (most recently updated row wins; all row IDs kept) and flagged
   (`legacy_metrash2_reference`, `legacy_moi_portal_url`, `non_https_external_url`, `nonstandard_port_external_url`,
   `external_url_missing`, `external_url_is_hukoomi`, `service_mode_missing`, `text_repaired_mojibake_or_escape`).
2. **Discovery** – catalog page URLs ∪ current Hukoomi sitemap (`/en/df/sitemap.xml`) → `crawl_targets.jsonl`
   (EN + AR per slug). Catalog slugs missing from the sitemap are probed too (redirects are followed and recorded).
3. **Crawl** – Hukoomi renders service content client-side from `__NEXT_DATA__`; parsing that JSON gives exact
   section boundaries. SHA-256 of each HTML response is stored for change detection.
4. **Enrichment** – sections → evidence chunks; then conservative extractors for description, steps (with
   *Applying Online / Offline* phases), fees (amounts only next to a currency marker; tiered tables handled),
   processing time, validity, Metrash (positive statements only), channels (portal links), applicant types,
   documents, eligibility and user-state prerequisites. EN/AR fee mismatches and header-vs-section fee
   contradictions become `Conflict`s.
5. **Curation** – `reviews.jsonl` promotes services to `reviewed`, can reject mined items or withhold content
   that does not belong to the page; `dependencies_curated.jsonl` adds reviewed edges whose quotes are resolved
   to chunks and verified verbatim; `state_producers.json` links states to the services that produce them.
6. **Graph** – merge, validate (unknown nodes, duplicates, self-loops, blocking rules, Tarjan cycles), export
   scenario journeys (+ React Flow JSON).
7. **Validation & evaluation** – schema + referential + citation integrity; retrieval and scenario evaluation.

## Retrieval
* **Catalog search**: field-weighted BM25 over EN+AR titles (×3), aliases/keywords (×2), provider, category,
  description. Tokeniser folds Arabic (hamza/alef, ta marbuta, ya, diacritics, tatweel), strips the article,
  light-stems English. Curated expansions map colloquial phrases (*istimara*, *iqama*, *أبي أجدد*, *ضاعت*) to
  official vocabulary at half weight.
* **Multi-intent**: `search_multi_intent` splits on conjunctions/punctuation (EN + Arabic و), searches each clause
  and merges round-robin.
* **Semantic**: `build_embeddings.py` builds vectors for services and chunks with a Hugging Face
  sentence-transformers model (default `paraphrase-multilingual-MiniLM-L12-v2`) and FAISS when installed;
  otherwise a hashed character-n-gram TF-IDF fallback (NumPy). Scores are min-max fused with BM25
  (`alpha`, default 0.8 for services - picked on the 41-query eval set, so treat as provisional - and 0.6 for passages).
* **Structured**: `get_service`, `get_requirements`, `get_dependencies`, `build_journey` – IDs in, records out.
