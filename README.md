---
title: QatarOne — Government Services Copilot
emoji: 🇶🇦
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
tags:
  - qai-hf-hackathon-2026
  - qatar
  - government-services
  - ai-agent
---

# QatarOne — Qatar Government Services Copilot

A hackathon prototype that turns goals such as *moving apartments* or *getting a PHCC health card* into sourced, conditional government-service checklists.

> **Not affiliated with Qatar's government.** This prototype cannot log in to Metrash, access personal government records, or submit transactions. Agency instructions may change; verify all guidance at the linked official source.

## Current scope
- Moving homes: MOI National Address, Kahramaa and optional PHCC health-center changes.
- New PHCC health card, including initial Nar'aakom eligibility checks.
- Changing PHCC health center, including conditional prerequisites.
- Verified official source links and progress checklist.
- Hugging Face inference to classify intents and extract circumstances; transparent rules-only fallback if no token is provided.
- Document upload with local text extraction, an editable preview and an explicit copy-to-message action.

## Document uploads

Open **Add a document** below the conversation. Upload one `.pdf`, `.docx` or `.txt` file (maximum 5 MB; PDFs limited to 20 pages). Review the extracted text, then select **Use reviewed text** to copy it into the message box. Add your question and select **Build my plan** when ready.

Extraction runs on the app server without an AI call. Common QID, phone, email and labelled credential patterns are redacted using the existing redactor; this is not comprehensive anonymization. Use sample or non-sensitive documents and remove any remaining private information. Sending the composed message uses the existing HF inference path when configured. Uploads do not become authoritative sources or expand the three supported service journeys.

Text-based PDFs, Word document body text (including tables) and UTF-8/UTF-16 text files are supported. Images, scanned PDFs without a text layer, password-protected PDFs and legacy `.doc` files are not supported. The preview is limited to 12,000 characters, with an explicit notice when truncated. PDF pages without readable text are reported. Word headers, footers, images and text boxes may be omitted; always review the result.

Gradio stores uploads in its temporary cache, with cleanup every minute for files older than one hour while the server runs. Clearing an upload clears the preview and file selector, not immediate disk erasure or text already copied into the message. Starting a new journey also clears the composer and upload preview. Files are not saved into the repository or a document database.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
export HF_TOKEN=hf_...       # or set in Windows PowerShell: $env:HF_TOKEN='hf_...'
python app.py
```

Open the local Gradio URL printed by the process.

**To use actual Hugging Face AI:** Set `HF_TOKEN` as a secret and choose a supported model via `HF_MODEL` (default `Qwen/Qwen3.8-27B`). Confirm current model and provider availability at https://huggingface.co/inference/models. The app clearly signals whether inference succeeded; rule-only preview is not presented as HF inference.

## Deploy to Hugging Face Spaces

1. Create a **Gradio Space under the team captain's HF account** (required by hackathon). Name it `team-NN-qatarone-app` using your actual Team ID.
2. Upload the files in this directory (the YAML header in README sets Gradio metadata).
3. Set `HF_TOKEN` as a Space Secret; optionally set `HF_MODEL` as a Variable.
4. Confirm the status line shows **Live Hugging Face inference connected** when sending a message.
5. Test from a browser that is not signed in. Record a 2–3 minute demo video, submit both links via the event sheet by Nov 7, 2 PM Doha time.

## Architecture

```text
User -> Gradio -> HF InferenceClient (bilingual intent + boolean facts)
                  -> curated verified service records + deterministic workflow planner
                  -> grounded links, questions, checklist
```

Models never set eligibility policy or produce uncited government requirements. That is handled by curated records and Python workflow rules. `agent.py` redacts likely QID numbers, phone numbers, and emails before calling inference; still do not submit any private government information.

## Code ownership for parallel agents

Read `agent_tasks/` before editing. Each workstream owns different files. Shared contract: `process_message(message, state)` returns `(assistant_reply, plan_markdown, checklist_titles, state, model_status)`. `make_plan(state)` returns a list of dicts containing `title`, `detail`, `url`, `source_url`, and `status`.

## Integrity / caveats

- The information database is intentionally small (4 actual services); it's a curated prototype, not a comprehensive government index.
- Current interface uses an HF model for intent extraction, not arbitrary ungrounded procedural generation.
- Source data last checked 2026-11-06. Check changes with official agencies.
- Development fallback handles simple English / limited Arabic keywords only; **use a real HF model for judging**.
- No external deployments, subscriptions, or HF tokens have been provisioned by this repository.
