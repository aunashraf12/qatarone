# Intelligent multi-intent planning (Feature 4)

Turns one message such as *"I need to renew my QID and health card"* into a single journey with
one workflow per service, asks only the questions that matter, and keeps every status traceable to
the official knowledge base. It runs fully offline in the Gradio app.

## Pipeline

```
message ─► NLUProvider.analyze ─► goals (resolved / ambiguous / unsupported / catalog-only) + explicit facts
        ─► journey_engine (strict policy, official KB catalog) ─► JourneyGraph
        ─► ClarificationManager.next_question ─► chat reply + plan panel (planning/render.py)
```

| Module | Role |
| --- | --- |
| `planning/nlu.py` | `NLUProvider` protocol, `NLUResult` (intents, entities, facts, ambiguities, confidence), `OfflineNLUProvider` |
| `planning/clarify.py` | `ClarificationManager`: next question, answer interpretation (EN/AR yes/no, numbers, "not sure", corrections) |
| `planning/session.py` | `PlanningSession`: JSON-serialisable dialogue state, goal add/remove, corrections, completion |
| `planning/render.py` | Chat reply, plan markdown and the maroon plan-panel HTML (goals, workflow lanes, task cards) |
| `agent.py` / `app.py` | Routing and Gradio wiring; legacy guided journeys are unchanged |

## Offline NLU (honest heuristic)

* Splits the message with the KB's EN/AR `split_intents`, carries a shared verb to short phrases
  ("renew my QID **and** health card"), resolves "it" to the previous subject, and treats fact-only
  clauses ("my QID expired") as facts rather than services.
* Each clause is searched in the catalog (bilingual BM25 + curated synonyms). A match must share a
  distinctive word or synonym with the service title, so "spaceship permit" is reported as
  **unsupported** instead of matching a random permit.
* A clause is **resolved** only when the top service beats the runner-up by a clear margin; otherwise
  it is **ambiguous** and the user picks from up to three official services. Services that exist only
  as directory entries are reported as **catalog-only** and are not planned.
* Facts come from a small table of explicit phrases mapped to KB state facts
  (`kb.has_valid_qid`, `kb.has_metrash_account`, …). Nothing is inferred.
* `method` and `notes` state that this is a heuristic, not an AI model. `confidence` is a score-margin
  heuristic. A model-backed provider (Feature 7) only has to return the same `NLUResult`.

## Clarification

Order: service choices for ambiguous goals → facts that block tasks (engine order: most tasks
unblocked first) → optional advisory facts. Each fact is asked once; "not sure" skips it and leaves it
unknown (never "no"). "Actually no" corrects the last answer; later explicit statements override
earlier ones. Users can add goals ("also renew my driving license") or remove them ("I don't need the
health card anymore"). Questions are only about the user's own situation and come from catalog
`FactDefinition`s; the user is never asked to guess an official rule.

## Uncertainty shown to the user

| Situation | Where it appears |
| --- | --- |
| Unknown user fact | Chat question; "Waiting for your answer" on the task |
| Published documents/requirements | "Published requirements to prepare" (verbatim from the source) |
| Eligibility or other details not published | "Eligibility is not published…", "Not published: …" |
| Conflicting official sources | "Needs verification — Official sources disagree on …" |
| Advisory (unverified) rule | "Advisory (not enforced)"; never blocks in strict mode |
| Unsupported / catalog-only / unchosen goal | "Not planned" box; no requirement is guessed |

Shared prerequisites are user-state facts needed by several workflows (e.g. a valid QID). They are
asked once and marked **shared**, and they can only block when the evidence is reviewed and enforced.

## Try it

```bash
python app.py
```

Type *I need to renew my QID and health card*, reply **2**, then **yes**. Tick tasks in
"Mark your completed steps" to record completion; the engine recalculates the plan.

## Tests

`python -m pytest -q tests/test_planning.py`: acceptance dialogue, Arabic names, ambiguity, "none",
corrections, skipped questions, shared prerequisites, conflicts, missing knowledge, unsupported
services, legacy routing and Gradio checkbox completion. All tests run offline against the
committed knowledge base.

## Limitations

* Keyword/catalog heuristics, not language understanding; unusual phrasing may need a clearer
  service name or the numbered choice.
* Only a handful of explicit fact phrases are recognised; other facts are gathered by questions.
* Catalog dependencies link services through user-state facts, not task-to-task ordering, so most
  journeys are parallel workflows.
