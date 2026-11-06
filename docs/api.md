# QatarOne Journey API (v1) — Frontend Integration Guide

A stateless FastAPI layer over `journey_engine`. The React app sends goals, facts and
completed tasks; the backend rebuilds the journey from **trusted** service records and
returns a React Flow–ready graph. The engine computes every task status — the client never
sets one.

> **Local prototype.** No authentication, authorization or rate limiting. Do not expose it
> publicly and never send identity numbers or document contents. Fixture rules are
> **synthetic and illustrative**, not official Qatar government guidance.

## 1. Running

```bash
pip install -r requirements.txt -r requirements-api.txt   # FastAPI/uvicorn/httpx (already present with Gradio 6)

# Strict mode (safe default): only verified rules can block tasks
uvicorn api_server.main:app --reload --port 8000

# Demo mode: also enforce the labeled synthetic fixture rules (to see blocking/ordering)
QATARONE_DEMO_MODE=true uvicorn api_server.main:app --reload --port 8000        # bash
$env:QATARONE_DEMO_MODE='true'; uvicorn api_server.main:app --reload --port 8000  # PowerShell
```

The existing Gradio prototype runs independently: `python app.py` (port 7860). They share no
process or state.

| Setting | Default | Meaning |
| --- | --- | --- |
| `QATARONE_DEMO_MODE` | `false` | `true` ⇒ `EnginePolicy.development()` (verified + synthetic enforced). Otherwise `EnginePolicy.strict()`. |
| `QATARONE_CORS_ORIGINS` | – | Extra comma-separated origins added to `http://localhost:5173`, `http://127.0.0.1:5173`. `*` is ignored. |
| `QATARONE_CATALOG_PATH` | – | `CatalogBundle` JSON from the dataset workstream. Unset ⇒ fixture catalog. |

* Interactive docs: `http://127.0.0.1:8000/docs`
* OpenAPI contract: `http://127.0.0.1:8000/openapi.json` (or `python -m api_server.export_openapi > openapi.json`;
  generate TypeScript types from it, e.g. with `openapi-typescript`).
* Graph payload schema: `docs/journey_graph.schema.json` (also `components.schemas.JourneyGraphPayload`).
* End-to-end walkthrough: `python -m api_server.demo_flow` (in-process) or
  `python -m api_server.demo_flow --base-url http://127.0.0.1:8000`.

## 2. Endpoints (base URL `http://127.0.0.1:8000/api/v1`)

| Method & path | Purpose |
| --- | --- |
| `GET /health` | `{"status":"ok","service":"qatarone-api","api_version":"v1","verification_mode":"strict"}` |
| `GET /intents` | Goal ids the current catalog supports (use these in `intents`). |
| `GET /demo/scenarios` | Synthetic scenarios (`id, title, description, intents, facts, illustrative, supported`) + `disclaimer`. |
| `POST /journeys/plan` | Create a journey from goals + facts. |
| `POST /journeys/from-message` | Create a journey from free text (offline keyword extraction; no AI call). |
| `POST /journeys/transition` | Apply one action to a journey state; returns the recalculated graph. |

### Identifiers

Use the engine's ids, not ad-hoc names: facts are dotted (`residency.has_qid`, not `has_qid`),
goals come from `GET /intents`, task ids come from `graph.nodes[].id`. Undefined facts are rejected
with `unknown_fact`. Fact values: `true/false`, string/enum option, number, string list, or `null`
(= "known not to exist"). **Unknown facts are omitted**, never sent as `false`.

### POST /journeys/plan

```json
{
  "intents": ["residency_setup", "housing_setup", "family_sponsorship", "vehicle_registration"],
  "facts": {"residency.has_qid": false, "vehicle.owns_vehicle": true, "vehicle.purchase_type": "new"},
  "completed_task_ids": []
}
```

Response (`JourneyResponse`):

```json
{
  "api_version": "v1",
  "policy": {
    "mode": "demo",
    "enforced_verification_statuses": ["synthetic", "verified"],
    "synthetic_rules_enforced": true,
    "synthetic_rules_present": true,
    "notice": "Demo mode: illustrative synthetic rules are enforced ... NOT official Qatar government requirements."
  },
  "graph": { "...": "JourneyGraphPayload — see §4" }
}
```

At least one goal must be supported (`422 no_supported_intents` otherwise); unsupported goals mixed
with supported ones are returned in `graph.unsupported_intents` with a warning.

### POST /journeys/from-message

```json
{"message": "I recently arrived in Qatar for work, rented an apartment and want to register a car."}
```

```json
{
  "recognized": true,
  "extraction": {
    "mode": "offline",
    "intents": ["housing_setup", "residency_setup", "vehicle_registration"],
    "supported_intents": ["housing_setup", "residency_setup", "vehicle_registration"],
    "facts": {"housing.renting": true, "residency.basis": "employment"}
  },
  "warnings": [],
  "policy": {"mode": "strict", "...": "..."},
  "graph": {"...": "JourneyGraphPayload"}
}
```

Only explicitly stated facts are extracted ("arrived" does not mean "no QID"). If nothing is
recognized: `recognized: false`, `graph: null`, and a `request_not_recognized` warning — show the
message and offer the goals from `GET /intents` or `GET /demo/scenarios`.

### POST /journeys/transition

Send back `graph.state` **unchanged** plus one action:

```json
{
  "state": {"journey_id": "journey_…", "requested_intents": ["residency_setup"],
            "facts": {}, "completed_task_ids": []},
  "action": {"type": "update_facts", "facts": {"residency.has_qid": false}}
}
```

| `action.type` | Fields | Effect |
| --- | --- | --- |
| `update_facts` | `facts` (object, ≥1) | Add/change facts. |
| `forget_facts` | `fact_ids` (≥1) | Return facts to unknown (idempotent). |
| `complete_task` | `task_id` | Self-report completion. Idempotent; `404 unknown_task` if not in the journey; `409 task_not_applicable` for not-applicable tasks. |
| `uncomplete_task` | `task_id` | Reopen (idempotent). |
| `set_intents` | `intents` (≥1) | Change goals; facts and completions are kept. |
| `recompute` | – | Rebuild with current catalog/policy (e.g. after reload or dataset update). |

Response (`TransitionResponse`) = `JourneyResponse` + `action` + `status_changes`:

```json
"status_changes": [
  {"task_id": "syn.residency.medical_exam",    "previous_status": "needs_info", "status": "ready"},
  {"task_id": "syn.residency.permit_issuance", "previous_status": "needs_info", "status": "blocked"}
]
```

`previous_status: null` = task entered the journey; `status: null` = task left it. Use this to
animate or toast changes ("Residence permit is now ready").

`state` also accepts `intents` as an alias of `requested_intents`. Extra fields (statuses,
services, dependencies, verification statuses) are rejected with `invalid_state` — the
backend always reloads rules from its own provider.

## 3. Errors

All errors share one shape:

```json
{"error": {"code": "unknown_task", "message": "That task is not part of this journey.",
           "details": [{"loc": "body.action.task_id", "type": "unknown_task", "msg": "Unknown task 'x'."}]}}
```

| HTTP | `code` | When |
| --- | --- | --- |
| 400 | `invalid_json` | Body is not valid JSON. |
| 404 | `unknown_task` | Task id not in the journey. |
| 404 / 405 | `not_found` / `method_not_allowed` | Wrong path/method. |
| 409 | `task_not_applicable` | Completing a not-applicable task. |
| 422 | `validation_error` | Field missing/wrong type/format. |
| 422 | `invalid_state` | `state` snapshot malformed or contains untrusted fields. |
| 422 | `unsupported_action` | Unknown or missing `action.type`. |
| 422 | `unknown_fact` / `invalid_fact_value` | Fact id not defined / value of wrong type or option. |
| 422 | `no_supported_intents` | `/plan` with only unsupported goals. |
| 500 | `internal_error` | Unexpected failure (details logged server-side, never returned). |

Display `error.message`; map `details[].loc` to form fields. Dependency cycles in the data are
**not** errors: they return 200 with `graph.cycles` and a `dependency_cycle` warning.

## 4. Rendering the graph

`graph` is the engine contract documented in `docs/journey_engine.md` §6. Redraw after **every**
response — replace your nodes/edges wholesale; do not patch statuses locally.

```ts
const nodes = graph.nodes.map(n => ({ id: n.id, type: n.type, position: n.position, data: n.data }));
const edges = graph.edges.map(e => ({
  id: e.id, source: e.source, target: e.target,
  animated: e.data.satisfied === false && e.data.enforced,
  style: { strokeDasharray: e.data.mode === "any_of" || !e.data.enforced ? "6 4" : undefined },
  label: e.data.mode === "any_of" ? "or" : undefined,
}));
```

* **Status → style:** `ready`, `blocked`, `needs_info`, `completed`, `not_applicable`
  (`not_applicable` nodes with empty `data.intents` can be hidden).
* **Why blocked:** `data.blocking_reasons[]` (`code`, `explanation`, `prerequisite_ids`, `source_ids`).
* **Questions:** `graph.questions[]` (`fact_id`, `text`, `value_type`, `options`, `blocking`) —
  render inputs by `value_type` (`boolean`, `enum` with `options`, `string`, `number`); send
  answers with `update_facts`. Blocking questions first (already sorted).
* **Next steps:** `graph.ready_task_ids` (can be done in parallel); `graph.stages` for a timeline.
* **Buttons:** `data.actions` lists allowed actions (`complete_task` / `uncomplete_task`).
* **Evidence:** resolve `source_ids` against `graph.sources[]` (`url`, `publisher`, `retrieved_on`,
  `verification_status`, `note`).
* **Positions** are a simple stage/row layout; swap in dagre/elk if preferred.
* **Persistence:** keep `graph.state` in React state (or `localStorage`) and send it with every
  transition. When server persistence arrives, the same `state` shape will be accepted.

## 5. Synthetic vs verified rules

* Each node/edge/source carries `verification_status`: `verified`, `unverified` or `synthetic`.
* When `policy.synthetic_rules_present` is true, show `policy.notice` prominently and badge
  synthetic nodes ("Illustrative"). Never present them as official requirements.
* In **strict** mode synthetic/unverified rules never block: they appear as
  `unverified_dependency` / `unverified_applicability` warnings whose message names the actual
  status (e.g. "Advisory (synthetic, not enforced): …"). With today's fixture-only data strict mode
  therefore shows little ordering — use demo mode for demos.
* Edges with `data.enforced: false` are advisory; draw them dashed/muted.

## 6. Architecture & dataset hand-off

```
React (future) → api_server (FastAPI, stateless) → journey_engine.JourneyPlanner
                                                 → ServiceDataProvider (fixtures now / official catalog later)
```

| Module | Role |
| --- | --- |
| `api_server/main.py` | `create_app(settings, provider)` factory, CORS, routers, `app` for uvicorn. |
| `api_server/config.py` | Env settings (`Settings.from_env`). |
| `api_server/schemas.py` | Request/response models; reuses `JourneyGraphPayload` and engine id patterns. |
| `api_server/services.py` | `JourneyService` (thin wrapper) and `build_provider` — **the dataset connection point**. |
| `api_server/errors.py` | Error shape and handlers. |
| `api_server/routes/` | `health`, `journeys` (+ `/intents`), `demo`. |

The dataset developer connects by either producing a `CatalogBundle` JSON and setting
`QATARONE_CATALOG_PATH`, or by returning their own `ServiceDataProvider` from
`api_server.services.build_provider`. Nothing else in the API changes. Tests inject providers
via `create_app(provider=...)`.

## 7. Limitations

* No auth, rate limiting or persistence (stateless; client holds `state`).
* Message extraction is offline keyword matching (English + a little Arabic); no LLM yet.
* Fixture rules are synthetic; strict mode will become meaningful once verified records exist.
* Facts not defined by the catalog are rejected; if a dataset references facts without
  `FactDefinition`s, add definitions so users can answer them.
* `completed_task_ids` in the state are only format-checked (unknown ids are harmless and ignored).
