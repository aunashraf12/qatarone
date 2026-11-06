# End-to-end audit and repair

Branch `feature/end-to-end-repair`, based on `main` at `eca91f8`.

## 1. Diagnosis of `main` (severity-ranked)

References are to files as they were on `main`.

### P0

| # | Problem | Where | Root cause |
| --- | --- | --- | --- |
| 1 | Documents, forms, execution, persistence and export did not exist | whole repository | `main` contained the chat agent, the knowledge base, the journey engine and a FastAPI server. There was no upload, extraction, form, execution, SQLite or report code to connect. |
| 2 | The journey engine was not connected to Gradio | `app.py:8-9` | The UI imported `agent.process_message` and `workflows.make_plan`. `journey_engine` was reachable only from `api_server/` and tests. |
| 3 | Only one intent per message, from three hardcoded intents | `agent.py:48`, `agent.py:113-121` | The model was asked for a single `intent` from `move_home / new_health_card / change_health_center`. Changing intent wiped the facts. "Renew my QID and health card" matched none and fell through to a numbered search list. |
| 4 | Workflows and questions were hardcoded per intent | `workflows.py:10-18`, `workflows.py:73-116` | Plans were `if intent == ...` blocks; questions were a fixed list of seven yes/no fields. No knowledge-base prerequisite reached the user. |
| 5 | Model failures were swallowed | `agent.py:42-77` | `except Exception: return {}, "error"`: no timeout, no retry, no provider choice, no error category, no logging, no output validation beyond `isinstance(dict)`, so 401, 429, a timeout and bad JSON all looked the same. |
| 6 | Irrelevant search results, and no way to say "no match" | `agent.py:179`, `knowledge.py:30-42`, `knowledge_base/search.py:72-84` | Retrieval ran on the raw message. Scores are min-max normalised per query, so the top hit is always ≈1.0. "buy bitcoin" returned *Special Plate Numbers Auction*; "relocating to Qatar for work" returned *Rent Personal P.O. Box*; "register my car" returned *Document Car Rental Contract*; "I want to renew my اقامة" returned *Renew Industrial Establishment License*. |
| 7 | Robotic and circular questions | `journey_engine/knowledge_provider.py:83`, `:86-121` | Questions were `"Please confirm: " + state label + "?"`. The provider did not skip states a service itself produces (the KB graph does, `knowledge_base/graph.py:228`), so renewing a QID asked whether you hold a valid QID. |
| 8 | Reviewed service-to-service prerequisites were dropped | `journey_engine/knowledge_provider.py:87` | Only `state` sources were converted, so "register with Kahramaa before activating the account" never became a task edge. |

### P1

| # | Problem | Where |
| --- | --- | --- |
| 9 | Progress lived in a checkbox list keyed by step title and was lost on refresh | `app.py:104-116` |
| 10 | The catalogue path always reported the model status as `offline`, whatever happened | `agent.py:164` |
| 11 | Selecting a service required typing a number; no free-text choice | `agent.py:147` |

## 2. What was fixed

| Area | Change |
| --- | --- |
| Model reliability | `llm.py`: explicit `HF_PROVIDER`, per-attempt timeout, bounded retry with exponential backoff for timeouts/429/5xx only, categories for 401/403/404/429/timeout/unavailable/network/malformed, schema validation with exactly one repair round-trip, request ids, startup health check, logs with provider/status/latency/category and no content or token. |
| Understanding | `conversation.py`: Qwen returns structured goals, removals, facts, choice, question, command. A deterministic rule set produces the same structure when the model is off or failing, and the UI says which one ran. |
| Canonical matching | `matching.py` + `data/curation/intent_catalog.json`: 19 object×action goals and 4 life events mapped to verified service IDs; a verb stated once applies to every object; everything else goes through KB search behind a coverage gate (≥70% of the meaningful words must be in the service title/terms). |
| Clarification | `journey.questions_to_ask`: reviewed-prerequisite facts first, then facts that decide the order of two steps already in the plan, then advisory facts shared by two steps. At most two per turn, never repeated. Wording in `facts.py`. |
| Graph integration | `journey.py` feeds resolved services, confirmed facts and completions to `JourneyPlanner` (strict policy). `knowledge_provider.py` now skips self-produced states and converts reviewed service→service edges into task prerequisites. Completing a step sets the states it produces, which unlocks dependents. |
| Documents | `documents.py`: text/JSON/PDF-with-text parsing, classification, labelled-field extraction (English and Arabic labels) with provenance, confidence and validation flags; review and correction; confirmation updates the profile and validity facts. |
| Forms | `forms.py` + `data/forms/practice_forms.json`: five practice forms with a documented schema, prefilled only from confirmed data, editable, exportable. |
| Execution | `workflow_execution.py`: automatic prerequisite check, document readiness and prefill; checkpoints for form approval, practice submission, payment acknowledgement and official submission; failure state with retry; pause/resume when an answer changes. |
| Persistence | `storage.py`: SQLite keyed by the SHA-256 of a 128-bit resume code held in the browser; the code itself is not stored; no listing. |
| Reporting | `report.py`: Markdown report with completion provenance and masked identifiers. |
| UI | `app.py`: one chat with context buttons, and Plan / Documents / Form / Progress tabs all rendered from the same state. Maroon theme kept. |

## 3. Previously disconnected, now connected

- `journey_engine` planner → Gradio plan panel, chat replies, execution and report.
- Knowledge-base dependency evidence (quotes + URLs) → blocker explanations shown to the user.
- Knowledge-base `satisfied_by_service_ids` → ordering between steps and unlock-on-completion.
- Knowledge-base document requirements → document readiness and the upload prompt.

## 4. What is still a mock

| Item | Why | How it is labelled |
| --- | --- | --- |
| Practice forms | No verified official template exists in the knowledge base | "PRACTICE FORM · NOT AN OFFICIAL DOCUMENT" on screen and in exports; `"official": false` in JSON |
| Practice submission | No authorised government API | "simulated", reference prefixed `PRACTICE-`, counted separately from completions |
| Payment checkpoint | QatarOne must not handle payments | An acknowledgement only; the log says no payment was made |
| Official completion | Cannot be observed | Recorded as "reported by you (not verified by the agency)". `externally_verified` is never set. |

## 5. Scenario matrix

`python -m pytest tests/test_e2e_scenarios.py -v` — each scenario calls the Gradio callbacks in `app.py`.
Checked per scenario where applicable: intents detected, services retrieved, follow-up question, workflow,
task statuses, sources, next action, and `check_grounding` (every displayed requirement, step and quoted
prerequisite exists verbatim in the knowledge base with an https source).

| # | Scenario | Result |
| --- | --- | --- |
| 1 | QID renewal alone | pass |
| 2 | QID and health card together | pass |
| 3 | Driving licence renewal and vehicle registration | pass |
| 4 | Relocating to Qatar for work | pass |
| 5 | Family sponsorship | pass |
| 6 | Moving to a new apartment | pass |
| 7 | Business registration (unlocks in order) | pass |
| 8 | Arabic multi-intent | pass |
| 9 | Mixed Arabic-English | pass |
| 10 | Ambiguous request needing clarification | pass |
| 11 | User corrects a previous answer | pass |
| 12 | Missing document, then upload | pass |
| 13 | Practice form prefilling and export | pass |
| 14 | Mock payment checkpoint | pass |
| 15 | Journey restoration and isolation | pass |
| 16 | AI timeout and offline fallback (+ mocked live path) | pass |
| 17 | Missing government evidence | pass |
| 18 | Unsupported service | pass |

Scenarios 1–15, 17 and 18 run with the model off (deterministic rules). Scenario 16 uses a fake model client.

## 6. Known limitations

- **Live Qwen inference is only partly confirmed.** A run of `python scripts/live_smoke.py` on 2026-11-06 with a real
  token reached `Qwen/Qwen3.8-27B` through provider `auto`: the health check and two of three extraction cases
  (English and Arabic multi-intent) were live and correct, at roughly 3 s per call. The third, a colloquial
  message, was rejected as malformed after its single retry and fell back to the rules. The client was then
  changed to retry a cut-off answer with a larger token budget, to accept looser JSON shapes, and to log why
  an answer was rejected (`detail=truncated|empty|not_json|schema`). That change is covered by unit tests but
  has not been re-run against the live model.
- **Offline understanding is rule-based.** It covers the catalogue's vocabulary in English and Arabic. Freer
  paraphrases need the live model.
- **Arabic replies are partial.** Plan summaries, questions and checkpoint prompts are in Arabic; service details
  quoted from English official pages, and some confirmations, stay in English.
- **No OCR.** Images and scanned PDFs are accepted but must be typed in. Extraction expects labelled fields.
- **Enforced prerequisites exist only for the 47 reviewed services.** Elsewhere the engine shows advisory notes.
- **Life-event premises are assumptions** (e.g. a newcomer has no QID yet). They are stated to the user and can be corrected.
- **Persistence on a Space is ephemeral** unless persistent storage is enabled and `QATARONE_DB` points at it.
- **The interface was verified through its callbacks and over HTTP, not by eye in a browser.**


## Compatibility with current main

The PR is reconciled with the planning, document-intelligence, workflow-execution and Enter-to-send changes now on main. `app.py` keeps this PR's connected state/callback contract. `legacy_app.py` preserves main's previous callback contract and remains covered by its original tests. The PR execution module is named `workflow_execution.py` so Python continues to resolve `execution/` for the existing execution package. Both stylesheets and all regression tests are retained. Gradio analytics are disabled, temporary-cache cleanup and upload limits are preserved, and Enter/Shift+Enter behavior carries forward. No React dashboard is introduced.

Conflict-resolution verification: `python -m pytest -q -p no:cacheprovider` passed 304 tests (11 existing deprecation warnings). Browser smoke checks passed for a QID-plus-health-card plan, the Plan/Documents/Form/Progress tabs, Enter-to-send, Shift+Enter for a new line, and a 390px mobile viewport without horizontal overflow. Live inference was disabled for these checks. The connected assistant uses a separate `assistant_journeys` SQLite table so it can coexist with the main execution package's schema, including when `QATARONE_DB` points to an existing database.
