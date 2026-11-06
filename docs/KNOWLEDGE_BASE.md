# QatarOne Knowledge Base (government-services data layer)

The government data and retrieval layer for **QatarOne**, an AI navigator for Qatar government services
(QAI × Hugging Face hackathon). It turns the official open-data e-services directory and the official Hukoomi
service pages into a bilingual (EN/AR), source-cited, machine-readable dataset. On top of that dataset it
provides catalog, semantic and structured retrieval and an evidence-backed dependency graph for workflow
generation.

> **Not an official product.** QatarOne has no authorised integration with Metrash or MOI systems and does
> not submit transactions. Application links point to official portals. "Metrash" is only shown where an
> official page says the service is available there.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q
python - <<'PY'
from knowledge_base import KnowledgeBase
kb = KnowledgeBase.load()
print(kb.search_services("أبي أجدد استمارة السيارة", limit=3))
rec = kb.get_service("svc.request-to-renew-driving-license")
print(rec["fees"]["items"], rec["unknown_fields"])
print(kb.retrieve_evidence("renewal window", [rec["service_id"]], limit=2))
print(kb.build_journey(["svc.request-to-issue-or-reactivate-residence-permit-by-visa-number"])["parallel_groups"])
PY
```

## What's inside

| layer | files |
|---|---|
| Official catalog (CC BY) | `data/raw/qatar_eservices_catalog_raw.json`, `data/catalog/*.jsonl` |
| Enriched services | `data/enriched/services.jsonl`, `data/enriched/requirements.jsonl` |
| Evidence passages | `data/evidence/chunks.jsonl` |
| Provenance | `data/provenance/sources.jsonl` |
| Dependency graph | `data/graph/dependencies.jsonl`, `data/graph/state_nodes.jsonl`, `data/graph/scenarios/*.json` (React Flow) |
| Conflicts | `data/conflicts/conflicts.jsonl` |
| Reports | `data/reports/*` (ingest, discovery, enrichment, graph, validation, retrieval eval, scenario eval) |
| Library | `knowledge_base/` |
| Pipelines | `scripts/` (+ `scripts/browser/` collectors) |

## Documentation

* [docs/DATASET_ARCHITECTURE.md](DATASET_ARCHITECTURE.md): schema, pipeline and retrieval design
* [docs/DATA_SOURCES.md](DATA_SOURCES.md): sources, licences, access method, robots/terms notes
* [docs/DATASET_COVERAGE.md](DATASET_COVERAGE.md): counts by provider, tier, verification and field
* [docs/DATA_QUALITY.md](DATA_QUALITY.md): validation, conflicts, known gaps, evaluation results
* [docs/INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md): API, contracts for agents and how to rebuild

## Rebuild

```bash
python scripts/run_pipeline.py                 # offline, from data/raw snapshots
python scripts/run_pipeline.py --embeddings    # also build vector indexes
python scripts/run_pipeline.py --refresh       # re-download + re-crawl (requires access to *.gov.qa)
```

## Attribution

Contains the "Government E-Services Directory with Usage Statistics" dataset (Ministry of Communications and
Technology, Qatar Open Data Portal, CC BY 4.0). Service passages are quoted from Hukoomi (hukoomi.gov.qa) with
URL and retrieval date, and are attributed to the providing ministry or agency.
