# Integration Guide

How other QatarOne components (LLM orchestrator, workflow engine, frontend, document-readiness module)
consume the knowledge base. Everything runs locally and offline; no paid API is needed.

## 1. Install and load

```bash
pip install -r requirements.txt          # pydantic (+ pytest). Optional: numpy, sentence-transformers, faiss-cpu
```

```python
from knowledge_base import KnowledgeBase
kb = KnowledgeBase.load()                 # reads ./data, or the directory in $QATARONE_KB_DATA
kb.stats()
```

Module-level shortcuts (share one lazily-loaded instance):

```python
from knowledge_base import search_services, get_service, retrieve_evidence, get_requirements, get_dependencies, build_journey
```

## 2. The contract: never answer from memory

The intended loop for an AI agent:

1. **LLM interprets** the user's message into intents (or call `kb.search_multi_intent(message)`).
2. **KB retrieves** candidate services → the LLM (or the user) picks the right ones.
3. **KB returns facts**: `get_service(id)` → structured fields, each with `status` and evidence.
4. **LLM explains** using only those fields + `retrieve_evidence(...)` passages, citing `url`.
5. Whatever is in `unknown_fields` must be said to be unknown ("not published in the official source") –
   never filled in from model memory or from a similar service.

Field semantics you must respect:

| value | meaning | what to say |
|---|---|---|
| `status: known` | stated in an official source; see `evidence[].chunk_id/quote` | state it, cite it |
| `status: not_applicable` | source explicitly says none (e.g. "No fees are required") | "no fee", cite it |
| `status: unknown` | not found in any accessible official source | "not published / please confirm with <provider>" |
| `status: conflicting` | official sources disagree → `rec["conflicts"]` | show both values + sources, ask user to confirm |
| `metrash: explicitly_supported` | an official sentence says the service is available through Metrash | may mention Metrash, cite quote |
| `metrash: not_stated` | no such sentence | do **not** claim Metrash availability |
| `verification_status` | `reviewed` > `source_extracted` > `catalog_only` > `stale` | lower = more caveats |

QatarOne has **no authorised Metrash/MOI integration**. Present application URLs as links for the user;
never claim the app can submit transactions.

## 3. Search

```python
kb.search_services("renew my istimara", limit=5)
kb.search_services("تجديد رخصة القيادة", filters={"is_moi": True})
kb.search_services("work visa", filters={"provider": "MOI", "exclude_health": True, "current_only": True,
                                         "min_verification": "source_extracted", "metrash": True})
kb.search_multi_intent("I moved for a new job, need my QID, want to bring my wife and register a car")
# -> {"intents": [{"clause": ..., "results": [...]}, ...], "merged": [...]}
```

Each hit: `service_id, title_en, title_ar, provider_en, provider_code, category_en, is_moi, metrash,
verification_status, confidence, page_en, score, lexical, vector`.

Filters: `provider` (code or English name), `tier` (1/2/3 or list), `is_moi`, `exclude_health`, `metrash`,
`min_verification` (`catalog_only|source_extracted|reviewed`), `applicant_type`
(`citizen|resident|visitor|gcc_national|business|government_entity|sponsor`), `category`, `current_only`.

Ranking = BM25 over bilingual, Arabic-folded tokens + curated colloquial expansion
(`knowledge_base/synonyms.py`, e.g. *istimara*, *iqama*, *ضاعت بطاقتي*) fused with vector similarity when an index
exists (`alpha` weight). Services absent from the current Hukoomi portal and catalog-only services are slightly down-weighted.

## 4. A complete service record

```python
rec = kb.get_service("svc.request-to-renew-driving-license")
rec["title_en"], rec["provider_en"], rec["official_urls"]       # page_en/page_ar/apply_en/external_en ...
rec["application_steps"]       # [{order, phase, text_en, text_ar, evidence}]
rec["fees"]                    # {status, is_free, is_paid, variable, items:[{amount_qar, description, evidence}]}
rec["requirements"]            # eligibility / document / precondition_state / account
rec["dependencies"]            # incoming prerequisite edges (unverified ones included here, flagged)
rec["sources"], rec["evidence"]  # provenance + every passage with URL
rec["conflicts"], rec["unknown_fields"]
```

Legacy IDs (Hukoomi slugs renamed since the open-data snapshot, e.g. `…-through-metrash2` → `…-through-metrash`)
are kept in `Service.aliases`; `get_service`, `get_requirements`, `get_dependencies` and `build_journey`
resolve them automatically (`kb.resolve_id(x)`).

## 5. Evidence retrieval (RAG)

```python
kb.retrieve_evidence("fee for residents", service_ids=["svc.request-to-renew-driving-license"], limit=3)
kb.retrieve_evidence("الرسوم", language="ar", sections=["fees"])
```

Each passage: `chunk_id, service_id, section, language, text, source_id, url, source_title, retrieved_at,
license_class, score`. Cite `url` (and `retrieved_at`) next to any claim.

## 6. Requirements and dependencies → workflow graphs

```python
kb.get_requirements(service_id)                       # list of Requirement dicts
kb.get_dependencies(service_id)                       # verified + conditional + documentary edges
kb.get_dependencies(service_id, include_unverified=True)
journey = kb.build_journey(
    ["svc.request-to-issue-or-reactivate-residence-permit-by-visa-number", "svc.request-to-add-or-update-national-address-for-individuals"],
    user_states=["state:has_metrash_account"])        # states the user already satisfies
journey["nodes"], journey["edges"], journey["parallel_groups"], journey["missing_knowledge"]
rf = kb.build_journey([...], react_flow=True)         # {"nodes":[{id,type,position,data}], "edges":[...]} for React Flow
```

Rules for the workflow engine:

* Only `edge["blocking"] == True` may stop a user. Blocking edges are human/agent-reviewed and carry quoted evidence.
* `conditional_prerequisite` edges carry `condition` – ask the user whether it applies.
* `unverified_possible` / pattern-mined edges are hints; show as "you may need…" or hide.
* `produces` edges (service → state) come from `data/curation/state_producers.json` and explain *how* a
  missing state can be obtained. A state with no producer is listed in `missing_knowledge`.
* `parallel_groups` are topological levels: services in the same group can be done in parallel.

User-state vocabulary (`data/graph/state_nodes.jsonl`): e.g. `state:has_valid_qid`, `state:has_metrash_account`,
`state:medical_exam_completed`, `state:vehicle_insured`, `state:has_reserved_trade_name` …

## 7. Document-readiness hooks

`Requirement.readiness_checkable` and `readiness_fields` (e.g. `["expiry_date"]` for passports/QIDs) mark
requirements a future document module can check automatically. `original_required`, `copy_accepted`,
`attestation_required` are `None` unless the source says so.

## 8. Rebuild / refresh

```bash
python scripts/run_pipeline.py                 # offline rebuild from data/raw snapshots
python scripts/run_pipeline.py --embeddings    # + vector indexes (sentence-transformers if installed)
python scripts/run_pipeline.py --refresh       # re-download catalog + polite re-crawl (needs access to *.gov.qa)
python -m pytest -q
```

Where server-side access to `*.gov.qa` is blocked, use the browser collectors in `scripts/browser/`
(`fetch_catalog.js`, `hukoomi_crawler.js`), place their downloads in `data/raw/`, then run the offline rebuild.

## 9. Wiring into the existing app

`knowledge_base/adapter.py` renders KB services in the app's existing `data/services.json` record shape
(`id, title, agency, summary, source_url, service_url, requirements, verified_on, keywords`, plus `metrash`,
`verification_status`, `unknown_fields`, `caveats`):

```python
from knowledge_base import KnowledgeBase
from knowledge_base.adapter import search_app_records, to_app_record
kb = KnowledgeBase.load()
search_app_records(kb, "renew my driving licence", limit=3)    # drop-in for knowledge.search_services results
to_app_record(kb, "svc.request-to-renew-driving-license")
```

`requirements` contains official sentences verbatim, and only mandatory or conditional ones. Missing facts appear in
`unknown_fields` / `caveats`, never as invented text. The adapter does not change `knowledge.py`; whether to use it
there is the knowledge-module owner's call.

### Fuller example

The existing app's `knowledge.py` / `workflows.py` can keep their current curated records. Suggested adapter:

```python
from knowledge_base import KnowledgeBase
_kb = KnowledgeBase.load()

def lookup_service(user_text):            # replace keyword lookup in knowledge.py
    return _kb.search_multi_intent(user_text)["merged"][:5]

def service_context(service_id):          # feed to the LLM prompt
    rec = _kb.get_service(service_id)
    return {k: rec[k] for k in ("title_en", "provider_en", "official_urls", "application_steps", "fees",
                                "requirements", "unknown_fields", "conflicts", "evidence")}

def workflow_graph(service_ids, states=()):  # for workflows.py / React Flow
    return _kb.build_journey(service_ids, states, react_flow=True)
```
