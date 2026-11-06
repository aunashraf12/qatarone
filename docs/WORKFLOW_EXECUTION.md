# Stateful workflow execution and persistence (Feature 6)

"My Journey" lets a user save their plan on their device, work through it step by step with
human checkpoints, come back later, and export an honest summary. It never automates a government
portal, and it never marks a transaction as submitted because a button was clicked.

## Architecture

```
Gradio "My Journey" ─► execution/ui.py ─► Orchestrator (state machine) ─► ActionProvider
                                 │                │                         (mock | manual | future API)
                                 └─► Repository (SQLite) ◄─ steps, checkpoints, audit events
browser: gr.BrowserState {id, token} (encrypted) ─► restore on page load
```

| Module | Role |
| --- | --- |
| `execution/models.py` | Execution states, evidence types, checkpoint kinds, allowed transitions |
| `execution/providers.py` | `ActionProvider` (`prepare` / `execute` / `verify`), `MockActionProvider`, `ManualActionProvider` |
| `execution/orchestrator.py` | Runs steps in prerequisite order, pauses at checkpoints, retries safe failures, recovers interrupted steps, audit trail |
| `execution/store.py` | SQLite schema and migrations, access control, compare-and-set updates, idempotent events |
| `execution/persist.py` | Minimised snapshot of the session and its restore |
| `execution/export.py` | CSV and dependency-free PDF summaries |
| `execution/ui.py`, `app.py` | Gradio callbacks and the "My Journey" section |

**Planning and execution stay separate.** Planning statuses (`ready`, `blocked`, …) come from the
journey engine. Execution states are `pending → running → awaiting_user → succeeded | failed |
skipped | unavailable`. Only planning-`ready` tasks are executed. A succeeded step marks the planning
task completed and keeps its evidence type.

**Evidence is always explicit:** `mock_execution` ("Simulated, demo only, nothing was submitted"),
`user_reported` ("Self-reported by you, not verified"), or `externally_verified` (reserved for an
authorised agency API; no such provider exists).

## Providers and human checkpoints

* **Simulation (`mock`).** Pauses for a simulated sign-in and a simulated payment step (and for
  document confirmation if listed documents aren't confirmed). Each pause needs the user's
  acknowledgement. It contacts nothing.
* **Manual (`manual`).** Sends the user to the official HTTPS service and waits. Completion is
  recorded only after the user confirms, as *self-reported*. Services without an official link are
  `unavailable`.
* **Never** are passwords, OTPs or card details requested, stored or generated; every
  sign-in/payment checkpoint says so and points to the official channel.
* **Plugging in an authorised API** (future): implement `ActionProvider`. `prepare` checks
  preconditions; `execute` calls the agency API idempotently; `verify` confirms the outcome with the
  agency and returns `externally_verified`. Register it in `default_providers()`. Before resuming an
  interrupted step, a real provider must call `verify` rather than re-submit.

## Safety properties

* **Validated, atomic transitions.** Every change is checked against `TRANSITIONS` and applied
  with `UPDATE … WHERE state = <expected>`, so a double click or two tabs cannot run a step twice.
* **Idempotent requests.** Each command carries a request ID stored as a unique key in the audit
  trail; repeats are reported and ignored.
* **Recovery.** A step left `running` after an interruption is resumed on the next "Run next step",
  logged as `recover`. Retries are allowed only for failures marked safe to retry.
* **Audit trail.** Every transition records timestamp, actor (`user`, `system`, `provider:<name>`),
  action, from/to state, result and evidence.
* **Access control.** Journey IDs are random; opening one also needs a 256-bit token, stored only as a
  SHA-256 hash. A wrong token and a missing journey give the same error. The browser keeps the pair in
  an encrypted `gr.BrowserState` (secret from `QATARONE_BROWSER_SECRET` or a local
  `data/runtime/browser.secret`).
* **Data minimisation.** Stored: goals, yes/no facts, completions, document metadata (type,
  confirmed, expiry date), steps, checkpoints and events. Not stored: chat text, names, ID numbers,
  file names or contents. "Delete saved journey" and "Start a new journey" delete the record and its
  history.

## Example execution trace (from the tests)

```
user            start                 pending -> running
provider:mock   execute               running -> awaiting_user   Simulated sign-in required.
  … page reloaded; journey restored from the browser token …
user            acknowledge:authentication  awaiting_user -> running
provider:mock   execute               running -> awaiting_user   Simulated payment step.
user            acknowledge:payment   awaiting_user -> running
provider:mock   execute               running -> succeeded       evidence: mock_execution
user            start                 pending -> running
provider:mock   execute               running -> failed          Simulated temporary failure [retry-safe]
user            retry                 failed -> running
…               …                     … -> succeeded            evidence: mock_execution
```

## Setup

```bash
python -m execution.init_db        # optional: the app creates/migrates the database on first use
python app.py
```

`QATARONE_DB` sets the database path (default `data/runtime/qatarone.sqlite3`, gitignored).
Tests use a temporary database (`tests/conftest.py`).

## Use it

1. Plan a journey (e.g. *I need to renew my QID and health card*, then choose a service).
2. Open **My Journey**, choose *Simulation* or *Manual*, and click **Run next step**. The journey is
   saved automatically.
3. Handle the pending action (open the official link if needed), then click
   **I've done this outside QatarOne**.
4. Refresh the page: the journey, step states and pending actions are restored.
5. **Download PDF summary** or **Download CSV**.

## Tests

`python -m pytest -q tests/test_workflow_execution.py`: the acceptance flow (documents → mock run →
checkpoint → simulated refresh → resume → export), safe vs unsafe retries, repeated requests,
concurrent starts, duplicate acknowledgements, rejected transitions, interrupted sessions, blocked
planning tasks, pause, self-reported vs simulated evidence, access control and token hashing, data
minimisation, deletion, PDF validity and CSV contents.

## Limitations

* Single-node SQLite; no user accounts. Anyone holding a browser's saved token can open that journey,
  so a shared computer shares it. Use "Delete saved journey".
* The PDF uses base-14 fonts, so Arabic text appears as `?` there; the CSV keeps it.
* Restored documents keep their readiness effect but not their files or extracted names.
* No authorised agency API exists, so nothing is ever `externally_verified`.
