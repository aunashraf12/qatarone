# QatarOne Journey Engine

A deterministic, evidence-aware, multi-intent dependency graph engine. It combines
several user goals ("I arrived for work, rented a flat, want to bring my wife and
register a car") into **one** task graph, deduplicates shared prerequisites,
evaluates conditional rules with three-valued logic, and computes which tasks are
ready, blocked, waiting for information, completed, or not applicable.

> **Data honesty.** The only records shipped today are (a) the four curated, verified
> service records in `data/services.json` (metadata + official links only) and (b)
> **synthetic, illustrative** tasks and dependencies in `journey_engine/fixtures.py`.
> No fixture rule is an official Qatar requirement. Every synthetic record has
> `verification_status: "synthetic"`, cites `src.synthetic.illustrative`, and every
> journey that relies on one carries a `synthetic_rules_in_use` warning.

---

## 1. Package layout

| Module | Responsibility |
| --- | --- |
| `journey_engine/models.py` | Pydantic models: `ServiceDefinition`, `TaskDefinition`, `Dependency`, `Condition`, `FactDefinition`, `SourceReference`, `UserContext`, `JourneyGraph`, … |
| `journey_engine/rules.py` | Three-valued evaluation of declarative conditions (no `eval`). |
| `journey_engine/graph.py` | Pure algorithms: prerequisite expansion, Tarjan SCC / cycle detection, Kahn topological sort, stage layering. |
| `journey_engine/planner.py` | `JourneyPlanner`: multi-intent composition, relevance, task-state resolution, recalculation API, `EnginePolicy`. |
| `journey_engine/adapters.py` | `ServiceDataProvider` protocol, `CatalogBundle` file format, `InMemoryCatalog`, `legacy_knowledge_bundle()`. |
| `journey_engine/serializer.py` | Frontend JSON contract (React Flow compatible) + JSON Schema. |
| `journey_engine/fixtures.py` | Synthetic illustrative records and 4 illustrative journeys. |
| `journey_engine/integration.py` | Bridges to the existing prototype (`agent.local_extract`, agent `state`). |
| `journey_engine/demo.py` | End-to-end CLI demonstration. |
| `docs/journey_graph.schema.json` | Generated JSON Schema of the frontend payload (test-guarded). |

No new dependencies: Pydantic v2 is already installed with Gradio. No database,
network, Hugging Face token, or graph server is used.

## 2. Usage

```python
from journey_engine import JourneyPlanner, fixture_catalog, to_json

planner = JourneyPlanner(fixture_catalog())          # any ServiceDataProvider
graph = planner.create_journey(
    intents=["residency_setup", "housing_setup", "family_sponsorship", "vehicle_registration"],
    facts={"housing.renting": True, "family.spouse_joining": True},
)
graph.ready_task_ids            # tasks that can start now (all mutually parallel)
graph.missing_facts             # questions, highest impact first
graph = planner.update_facts(graph, {"residency.has_qid": False, "vehicle.owns_vehicle": False})
graph = planner.complete_task(graph, "syn.residency.medical_exam")
graph = planner.set_intents(graph, ["housing_setup"])  # goals changed; facts + completions kept
payload_json = to_json(graph)                           # frontend contract
```

Also available: `forget_facts` (return facts to *unknown*), `uncomplete_task`,
`recompute(intents, context)` (rebuild from persisted state), `apply_action(graph, {...})`
(see §6) and the functional `build_journey(intents, user_facts, service_provider)`.

Demo: `python -m journey_engine.demo` (add `--json` to print the payload,
`--schema` to print the JSON Schema).

## 3. How a journey is built

A journey is a **pure function** of `(requested intents, UserContext, provider records, policy)`.
Every action produces a new `UserContext` and the graph is rebuilt, so there is no
hidden state and persistence only needs `requested_intents` + `context`.

1. **Intent resolution.** `provider.tasks_for_intent(intent)` returns the goal ("root")
   tasks. Intents with no records are reported in `unsupported_intents` with an
   `unsupported_intent` warning; the rest of the journey is still built.
2. **Prerequisite expansion.** Breadth-first over `type: task` dependencies. Each task is
   visited once, so shared prerequisites appear once (with every goal they serve in
   `intents`) and cyclic data cannot recurse forever. Referenced tasks with no record
   become `missing_record` nodes. Document requirements are compiled into fact
   dependencies `<task_id>#doc:<fact>`.
3. **Fact evaluation.** Task `applicability` and each dependency's gating `condition`
   are evaluated three-valued (§4).
4. **Relevance.** Starting from goal tasks, walk only through dependencies whose
   condition is not FALSE, and not into tasks that are ruled out. Tasks not reached
   are `not_applicable` with reason `not_required` (e.g. tenancy registration for a
   homeowner).
5. **Cycles.** Tarjan SCC finds cycles; they are reported in `cycles` and a
   `dependency_cycle` warning, the edges are flagged `cyclic`, excluded from ordering,
   and the tasks involved are `blocked` with reason `dependency_cycle`.
6. **State resolution** in topological order (prerequisites first) — §5.
7. **Aggregation.** Missing facts (deduped, sorted by blocking first then number of
   tasks affected), stages (topological layers of remaining work), evidence, and
   warnings (deduped and sorted). All lists are sorted, so output is byte-for-byte
   deterministic.

Only `Dependency` records create edges. `ServiceDefinition.related_service_ids` is
informational and never becomes an edge.

## 4. Conditions (three-valued, no `eval`)

Conditions are JSON data validated into `Condition` models and interpreted by an
explicit branch per operator in `rules.evaluate`; nothing is executed. Unknown facts are **absent** from
`UserContext.facts`; `false` and `null` (known-absent) are known values.

| op | shape | result |
| --- | --- | --- |
| `equals` / `not_equals` | `fact`, `value` | UNKNOWN if fact unknown |
| `in` | `fact`, `values` | UNKNOWN if fact unknown |
| `exists` | `fact` | UNKNOWN if unknown, FALSE if `null`, else TRUE |
| `all_of` | `conditions` | FALSE if any FALSE, else UNKNOWN if any UNKNOWN, else TRUE |
| `any_of` | `conditions` | TRUE if any TRUE, else UNKNOWN if any UNKNOWN, else FALSE |
| `not` | `conditions` (exactly 1) | swaps TRUE/FALSE, keeps UNKNOWN |

Only facts that could still change the result are reported as missing, so a decided
`all_of`/`any_of` never triggers needless questions. Booleans never equal numbers.

## 5. Task states

Evaluated per task, prerequisites first:

| State | When |
| --- | --- |
| `completed` | The user marked it completed (kept across recalculation while the task still applies). |
| `not_applicable` | An *enforced* applicability rule is FALSE (`not_applicable`), or no goal requires it (`not_required`). |
| `needs_info` | Applicability is UNKNOWN, or no enforced dependency is unmet but at least one depends on unknown facts. |
| `blocked` | An enforced dependency is unmet (see reason codes). Takes precedence over dependency-level `needs_info`; missing facts are still listed. |
| `ready` | Applicable and every enforced, active dependency is satisfied. |

Dependency semantics:

* **`type: task`, `mode: all_of`** — every *applicable* prerequisite must be completed.
  Not-applicable prerequisites are skipped (a QID holder is not blocked by QID collection).
* **`type: task`, `mode: any_of`** — alternatives: one completed applicable prerequisite
  suffices; alternatives are never all treated as mandatory. If no alternative applies the
  task is blocked with `no_applicable_alternative`.
* **`type: fact`** — `requirement` must be TRUE; FALSE blocks (`requirement_not_met`),
  UNKNOWN needs info.
* **`condition`** gates the whole dependency: FALSE ⇒ inactive; UNKNOWN and unmet ⇒
  `needs_info` (we ask rather than assume). A satisfied dependency never asks for its
  condition's facts.

Blocking reason codes: `prerequisite_incomplete`, `prerequisite_needs_info`,
`no_applicable_alternative`, `requirement_not_met`, `dependency_cycle`,
`missing_task_record`; for not-applicable tasks `not_applicable` / `not_required`.

### Verification policy

`EnginePolicy` decides which `verification_status` values may block a user or rule a task out.

* `EnginePolicy.development()` (default): `verified` + `synthetic` are enforced, so the
  illustrative journeys demonstrate blocking. Journeys using synthetic rules are flagged.
* `EnginePolicy.strict()`: only `verified` is enforced. **Use this in production** once the
  official dataset is connected.
* `unverified` is **never** enforced. An unmet unverified dependency is an
  `unverified_dependency` warning, its facts appear as non-blocking questions, and an
  unverified task's applicability cannot make it `not_applicable` (`unverified_applicability`).

The LLM and the frontend never assign states; they can only submit facts or completion events,
which are type-checked against `FactDefinition`s (`InvalidFactError` otherwise).

## 6. Frontend JSON contract

`to_json(graph)` / `to_dict(graph)` produce a `JourneyGraphPayload`
(`schema_version: "1.0.0"`). Full schema: `docs/journey_graph.schema.json`.

| Field | Meaning |
| --- | --- |
| `journey_id`, `intents`, `unsupported_intents` | Identity and resolved/unresolved goals. |
| `summary` | Counts per status. |
| `ready_task_ids` … `not_applicable_task_ids` | Ids per status. Ready tasks can be done in parallel now. |
| `topological_order`, `stages` | Valid ordering; `stages[i]` = remaining tasks that can run in parallel at step *i*. |
| `cycles` | Lists of task ids forming cycles. |
| `nodes[]` | React Flow nodes: `id`, `type` (`service_task` / `missing_record`), suggested `position` {x,y} (stage × row; replace with dagre/elk if desired), `data`. |
| `nodes[].data` | `label`, `description`, `status`, `service_id`, `service_title`, `provider`, `category`, `service_url`, `intents` (goals it serves; empty ⇒ safe to hide), `is_goal`, `stage`, `verification_status`, `record_found`, `blocking_reasons[]`, `missing_facts[]`, `requirements[]` (every dependency evaluation), `warnings[]`, `source_ids[]`, `actions[]` (`complete_task` / `uncomplete_task`). |
| `edges[]` | `id`, `source` (prerequisite), `target`, `type: "prerequisite"`, `data` {`dependency_id`, `mode` (`any_of` edges sharing a `dependency_id` are alternatives — draw them dashed), `enforced` (false ⇒ advisory), `verification_status`, `active` (`true`/`false`/`unknown`), `satisfied` (true/false, null if prerequisite not applicable), `cyclic`, `explanation`, `source_ids`}. |
| `missing_facts[]`, `questions[]` | What to ask next: `fact_id`, question text, `value_type`, `options`, `needed_by`, `blocking`. |
| `warnings[]` | `code`, `message`, optional `task_id` / `dependency_id` / `intent` / `fact_id`. |
| `sources[]` | Evidence records referenced anywhere in the graph (`url`, `publisher`, `retrieved_on`, `verification_status`, `note`). |
| `state` | `journey_id`, `requested_intents`, `facts`, `completed_task_ids` — persist this to rebuild the journey. |

User actions (send to `planner.apply_action(graph, action)`; a future HTTP endpoint can
accept the same shapes and return a fresh payload):

```json
{"action": "update_facts",    "facts": {"vehicle.owns_vehicle": false}}
{"action": "forget_facts",    "fact_ids": ["housing.renting"]}
{"action": "complete_task",   "task_id": "syn.residency.medical_exam"}
{"action": "uncomplete_task", "task_id": "syn.residency.medical_exam"}
{"action": "set_intents",     "intents": ["housing_setup", "health_card"]}
```

## 7. Integration with the existing prototype

The Gradio app, `agent.py`, `workflows.py`, `knowledge.py` and `data/services.json` are
unchanged and keep working. `journey_engine/integration.py` shows how they consume the engine:

```python
from agent import process_message
from journey_engine.integration import journey_from_agent_state, journey_from_message, journey_markdown

# 1) From the existing single-intent agent state (move_home -> housing_setup, renting -> housing.renting)
reply, plan_md, titles, state, status = process_message("I'm moving into a rented apartment", state)
graph = journey_from_agent_state(state)

# 2) Multi-intent, offline keyword extraction (reuses agent.local_extract; no HF call)
graph = journey_from_message("I just arrived for work, rented a flat and need to register a car")
markdown = journey_markdown(graph)   # drop-in content for the existing plan panel
```

Extraction only records facts the user states explicitly ("just arrived" does **not**
set `residency.has_qid`; "register a car" does **not** set `vehicle.owns_vehicle`).
The live HF path can later be extended to return a list of intents using the same
`LEGACY_INTENT_MAP`/goal ids; the planner does not care where intents come from.

## 8. Contract for the dataset workstream

The engine depends only on the `ServiceDataProvider` protocol (`adapters.py`). The simplest
hand-off is a **`CatalogBundle` JSON file** loaded with `load_catalog(path)`; every record is
validated on load (`extra` fields are rejected, so mapping mistakes surface immediately).
Alternatively implement the protocol directly over your own store.

```json
{
  "schema_version": "1.0",
  "services": [{
    "id": "moi.residence_permit", "title": "…", "provider": "Ministry of Interior",
    "category": "residency", "description": "…", "intents": ["residency_setup"],
    "required_facts": ["residency.basis"], "related_service_ids": [],
    "service_url": "https://…", "source_ids": ["src.moi.rp.2026-11"],
    "verification_status": "verified", "metadata": {}
  }],
  "tasks": [{
    "id": "moi.residence_permit.apply", "service_id": "moi.residence_permit",
    "title": "…", "description": "…", "intents": ["residency_setup"],
    "applicability": {"op": "equals", "fact": "residency.has_qid", "value": false},
    "required_documents": [{"fact": "documents.passport_valid", "label": "Valid passport",
                            "source_ids": ["src.moi.rp.2026-11"], "verification_status": "verified"}],
    "source_ids": ["src.moi.rp.2026-11"], "verification_status": "verified", "metadata": {}
  }],
  "dependencies": [{
    "id": "dep.moi.rp.after_medical", "target_task_id": "moi.residence_permit.apply",
    "type": "task", "prerequisite_task_ids": ["moph.medical_exam"], "mode": "all_of",
    "condition": null, "source_ids": ["src.moi.rp.2026-11"],
    "verification_status": "verified", "explanation": "Quote/paraphrase of the official statement"
  }],
  "facts": [{"id": "residency.has_qid", "question": "Do you already hold a QID?", "value_type": "boolean"}],
  "sources": [{"id": "src.moi.rp.2026-11", "title": "…", "publisher": "MOI", "url": "https://…",
               "retrieved_on": "2026-11-06", "verification_status": "verified"}]
}
```

Mapping rules:

* **IDs** must be stable across dataset refreshes (completed-task state is keyed by task id).
  Allowed characters: `A-Za-z0-9_.:#-`. Fact ids are lowercase dotted (`documents.passport_valid`).
* A **service** is the agency offering; a **task** is one user action. A service with one
  action may have one task. Tasks inherit a service's `intents` only if they list none.
* Express "**X requires Y**" as a `Dependency` targeting X. Use `type: task` when Y is
  another action, `type: fact` (with `requirement`) for user states, and
  `required_documents` for documents. Use `mode: any_of` for "Y1 **or** Y2".
  "Only if Z" goes into `condition` (for the dependency) or `applicability` (for the task).
* Never encode "related" or "often done together" as a dependency — use `related_service_ids`.
* `verification_status: verified` only when an official source in `sources` supports
  the specific statement; otherwise `unverified` (advisory only). Never emit `synthetic`.
* Free-text requirements that cannot be expressed as conditions stay in `metadata` /
  `description`; they will be shown, not enforced.
* Do not ask for identifiers: questions must be yes/no or categorical (e.g. "Do you hold
  a QID?", never "What is your QID number?").

To switch the app to the official data: `JourneyPlanner(load_catalog("…/catalog.json"),
EnginePolicy.strict())`. Ingestion, scraping, embeddings and semantic retrieval remain owned
by the dataset workstream.

## 9. Worked example (`python -m journey_engine.demo`)

**User:** "I just arrived in Qatar for work, rented an apartment in Lusail, need to sort out my
residency documents, want to bring my wife next month, and also need to register a car."

Detected goals: `family_sponsorship, housing_setup, residency_setup, vehicle_registration`.
Stated facts: `housing.renting=true, family.spouse_joining=true, residency.basis=employment`.

**1. Initial graph** — QID status is unknown, so residency tasks are `needs_info`; downstream
tasks are `blocked` (`prerequisite_needs_info`); vehicle tasks need `vehicle.owns_vehicle`.
Nothing is ready yet; the first question is the one that unlocks the most tasks:

```
[not_applicable] syn.housing.ownership_record          (renter: ownership alternative not required)
[needs_info    ] syn.residency.medical_exam             ? residency.has_qid
[needs_info    ] syn.residency.permit_issuance          <- medical_exam, biometrics ? residency.has_qid
[blocked       ] syn.housing.lease_registration         <- residency.qid_collection
[blocked       ] syn.family.visa_application            <- lease_registration, qid_collection ? documents.marriage_certificate_attested
[needs_info    ] syn.vehicle.inspection                 ? vehicle.owns_vehicle, vehicle.purchase_type
questions: residency.has_qid, vehicle.owns_vehicle, documents.marriage_certificate_attested, vehicle.purchase_type
```

**2. User supplies missing facts** ("No QID yet; I'm buying a new car") →
`update_facts({"residency.has_qid": false, "vehicle.owns_vehicle": true, "vehicle.purchase_type": "new"})`:

```
[ready         ] syn.residency.biometrics
[ready         ] syn.residency.medical_exam
[not_applicable] syn.vehicle.inspection                 (illustrative rule: new cars skip inspection)
[ready         ] syn.vehicle.insurance
[blocked       ] syn.vehicle.registration               <- qid_collection, insurance
ready now (parallel): biometrics, medical_exam, vehicle.insurance
```

**3. User completes prerequisites** → `complete_task(…medical_exam)`, `complete_task(…biometrics)`:

```
[completed     ] syn.residency.biometrics
[completed     ] syn.residency.medical_exam
[ready         ] syn.residency.permit_issuance          (blocked -> ready)
ready now (parallel): syn.residency.permit_issuance, syn.vehicle.insurance
```

**4. Updated output** — a blocked node in the payload:

```json
{
  "id": "syn.vehicle.registration",
  "type": "service_task",
  "position": {"x": 960, "y": 0},
  "data": {
    "label": "Register the vehicle in your name",
    "status": "blocked",
    "service_id": "syn.svc.vehicle_registration",
    "verification_status": "synthetic",
    "blocking_reasons": [{
      "code": "prerequisite_incomplete",
      "dependency_id": "syn.dep.registration_needs_checks",
      "prerequisite_ids": ["syn.vehicle.inspection", "syn.vehicle.insurance"],
      "explanation": "Prerequisite task has not been completed: Illustrative: insurance and (for used cars) inspection come first.",
      "source_ids": ["src.synthetic.illustrative"],
      "verification_status": "synthetic"
    }],
    "warnings": [{"code": "unverified_dependency",
                  "message": "Advisory (unverified, not enforced): Possibly a Qatar driving licence is needed (UNVERIFIED example — never blocks)."}],
    "actions": ["complete_task"]
  }
}
```

(Excerpt from the `used_car_purchase` illustrative journey; run with `--json` for the full payload.)

## 10. Illustrative journeys (synthetic)

| Name | Goals | Demonstrates |
| --- | --- | --- |
| `new_employee_full_setup` | residency, housing, family, vehicle | shared QID prerequisite, conditional lease dependency, missing facts |
| `resident_moving_home` | housing, health-center change | not-applicable prerequisites satisfied for existing residents, fact requirement |
| `homeowner_family_arrival` | family, health card | `any_of` housing proof via the ownership alternative |
| `used_car_purchase` | vehicle | conditional inspection, unverified advisory dependency |

## 11. Limitations / next steps

* Fixture rules are synthetic; real dependencies await the official dataset.
* The Gradio UI is not switched to the graph view (the React frontend will consume the
  JSON contract). `integration.journey_markdown` is available for an interim panel.
* Multi-intent extraction is keyword-based offline; the HF prompt in `agent.py` still
  returns a single legacy intent.
* No persistence yet; persist `payload.state` and rebuild with `planner.recompute`.
* Time-based rules (deadlines, validity periods, "within 30 days") are not modeled yet.
