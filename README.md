---
title: Tayseer — Government Services Copilot
emoji: 🧭
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
tags:
  - qai-hf-hackathon-2026
  - qatar
  - government-services
  - ai-agent
---

# Tayseer (تيسير) — Qatar Government Services Copilot

*Formerly QatarOne. The GitHub repository, Hugging Face Space, environment variables and database file names keep their original identifiers.*

Say what you need in your own words, one thing or several, in English or Arabic. Tayseer turns it into one
ordered plan built from official service records, asks only the questions that change that plan, reads your
documents, prefills a practice form, and walks each step to the point where you have to act.

> **Not affiliated with Qatar's government.** Tayseer never logs in to Metrash or any agency system, never
> submits a transaction and never takes a payment. Every requirement it shows is copied from the linked
> official page. Check there before you apply.

## What it does

| | |
| --- | --- |
| **Understands several requests at once** | "I need to renew my QID and health card" becomes two services in one plan. English, Arabic and mixed messages. |
| **Asks useful questions only** | One question when the answer changes the order or unblocks a step ("Is your QID still valid, or has it expired?"). Nothing already known is asked again. |
| **Builds a real journey graph** | `journey_engine` computes ready / blocked / waiting from reviewed official prerequisites. The plan re-orders when you answer, correct yourself or upload a document. |
| **Reads documents** | Upload → extract with provenance and confidence → you review and correct → confirmed details update the plan. |
| **Prefills a practice form** | Five documented practice forms, filled only from details you confirmed. Export as HTML + JSON. |
| **Executes what it safely can** | Checks prerequisites, matches documents, prefills forms automatically. Stops for your approval, at the payment checkpoint and at the official submission. |
| **Remembers** | Journeys are saved in SQLite and restored when you come back (or with a private resume code). |
| **Reports honestly** | A downloadable report separates *reported by you*, *practice run only* and *confirmed by an agency* (always 0: there is no agency connection). |

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open the URL Gradio prints. Without a token the app runs in **Offline mode** (built-in language rules) and says so.

### Live AI (Qwen on Hugging Face Inference Providers)

```bash
export HF_TOKEN=hf_...            # PowerShell: $env:HF_TOKEN='hf_...'
export HF_MODEL=Qwen/Qwen3.8-27B  # default
export HF_PROVIDER=auto           # or a provider name that serves the model
export QATARONE_AI_REPLIES=1      # default; 0 = the model only understands messages, replies stay templates
python scripts/live_smoke.py      # health check + 3 real extraction calls, safe diagnostics only
python app.py
```

When the saved records cannot answer, the assistant looks the request up on the official government portal, live
(allow-listed domains only, cached, cited): see [docs/WEB_RAG.md](docs/WEB_RAG.md). `QATARONE_WEB_RAG=0` switches it off.

`HF_TOKEN` can also go in a gitignored `.env` file next to `app.py`. How messages are routed, how replies are
generated and what the status badge means: [docs/CONVERSATION.md](docs/CONVERSATION.md). Live check: `python scripts/live_conversation.py`.

### Documents and official forms

Paste or attach a photo, scan or PDF of a QID card, passport, health card, driving licence, vehicle registration,
insurance, lease or Kahramaa bill (PDF, PNG, JPG, WEBP, text; 15 MB; up to five per message). Text-layer PDFs are
read with PyMuPDF; photos and scans are read on the server by RapidOCR (Latin text and digits; **Arabic words are
not reliable locally**, so Tayseer says so and lets you type them in). Every extracted detail carries its page,
source line and confidence, and nothing reaches your plan until you confirm it on the Documents tab. For the
MOI *National Address for Individuals* service the real AcroForm template is filled from confirmed values only
and offered as a PDF with previews on the Form tab; signature and date are left for you, and generating a form
never submits or completes anything. Document text is never sent to the language model (`QATARONE_DOC_MODEL=1`
enables an optional, redacted interpretation step). An optional cloud reader, Google Document AI, is used only
when the operator sets the secrets `DOCAI_PROJECT`, `DOCAI_LOCATION`, `DOCAI_PROCESSOR` and
`GOOGLE_APPLICATION_CREDENTIALS_JSON` (or a credentials file) **and** the user ticks the consent box for that
upload; `QATARONE_OCR=auto|rapidocr|docai|tesseract|off` picks the engine. Uploaded temporary files are deleted
after reading, identifiers are masked in the saved journey and in the chat, and nothing about a document's
content is logged. Module contract: [docs/DOCUMENT_PIPELINE.md](docs/DOCUMENT_PIPELINE.md).

All settings are listed in [.env.example](.env.example). The status badge shows **Live AI**, **Offline mode**
(not configured) or **Offline fallback** (configured but failing, with the reason: 401, 403, 429, timeout,
model unavailable). A failed call is never presented as an AI answer.

## Test

```bash
python -m pytest -q                              # everything, deterministic, no network
python -m pytest tests/test_e2e_scenarios.py -v  # the 18 end-to-end scenarios through the Gradio callbacks
```

## Deploy to Hugging Face Spaces

1. Create a **Gradio Space** and push this repository (the YAML header above configures it).
2. Add `HF_TOKEN` as a Space **Secret**. Optionally set `HF_MODEL`, `HF_PROVIDER` as Variables.
3. For journeys to survive a restart, enable persistent storage and set `QATARONE_DB=/data/qatarone.db`.
4. Open the Space logged out and confirm the badge reads **Live AI ready**.

## Architecture

```text
Gradio (app.py)  ── every callback: change state → persist → re-render all panels from state
  │
  ├─ conversation.py   message → understand → match → update context → recalc → reply
  │    ├─ llm.py         Qwen client: provider, timeout, retry/backoff, error categories, one JSON repair, request ids
  │    ├─ matching.py    intent catalog (data/curation/intent_catalog.json) + KB search behind a relevance gate
  │    └─ facts.py       natural wording for KB states, offline answer parsing
  ├─ journey.py        session state → journey_engine (strict policy) → task views used by every panel
  ├─ documents.py      read (ocr.py) / classify / extract (extraction.py) / validate / confirm (local only)
  ├─ ocr.py            text layer, RapidOCR, optional Tesseract, optional Document AI behind consent
  ├─ extraction.py     typed fields with page + snippet evidence; optional redacted model step
  ├─ pdf_forms.py      official AcroForm templates (data/forms/templates), validation, fill, previews
  ├─ forms.py          official-form and practice-form instances, prefill, chat questions, export
  ├─ workflow_execution.py      automatic internal steps, human checkpoints, mock portal provider, recovery
  ├─ report.py         Markdown progress report
  └─ storage.py        SQLite, journeys addressed by the hash of an unguessable resume code
```

The model only *understands* messages (goals, facts, corrections, language). Requirements, steps, fees and
prerequisites always come from `knowledge_base` records and carry their source link. Document contents are
never sent to the model, and ID numbers typed in chat are masked before storage or inference.

## What is real and what is a mock

- **Real:** 2,071 current official service records, their published steps/documents/fees, 47 reviewed
  records with quoted prerequisites, the journey graph, document extraction, persistence.
- **Mock, and labelled as such in the UI:** practice forms (not official forms), the practice submission
  (`MockPortalProvider`, returns a `PRACTICE-…` reference, sends nothing), the payment checkpoint (an
  acknowledgement; no payment exists anywhere in the code).
- **Never claimed:** an official submission. A step completes only when *you* report it.

Details, the pre-repair diagnosis and the scenario matrix: [docs/END_TO_END_REPAIR.md](docs/END_TO_END_REPAIR.md).

## Legacy modules

`legacy_app.py` preserves the previous Gradio callback contracts, document intelligence, and saved execution flow. Its modules (`agent.py`, `workflows.py`, `planning/`, `docintel/`, and `execution/`) and their regression tests remain available. The connected interface in `app.py` uses `workflow_execution.py`, which is named separately to avoid shadowing the existing `execution/` package. `api_server/` remains unchanged.

The interface retains Enter-to-send and Shift+Enter for a new line. Both sets of tests run together with temporary databases and startup inference disabled.
