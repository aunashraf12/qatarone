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
