# Agent 1 — Claude Code: AI orchestrator and tool use

Read `agent_tasks/00_SHARED_CONTRACT.md` and repository code first.

**Owner files**: `agent.py`, and new `tests/test_agent.py` only. Leave `app.py`, `workflows.py`, `knowledge.py`, and `data/services.json` unchanged.

Tasks:
- Make Hugging Face inference robust to malformed JSON, unavailable models and bilingual input.
- Prefer a single HF call per user turn and a deterministic follow-up when possible.
- Improve structured extraction without inventing any personal facts or policy rules.
- Maintain source-grounding: the LLM must never introduce a new agency requirement absent from the curated records.
- Preserve all signatures and offline fallback. Clearly report if HF_TOKEN fails.
- Write unit tests that use mocked HF responses and cannot spend inference credits.

Acceptance:
- Fresh conversation routes move/health-card/change-center correctly in English; Arabic is a stretch.
- Follow-up yes/no updates the exact requested field.
- Sensitive numeric IDs / phone numbers / email addresses are not sent to model.
- Failures do not leak secrets or show fake AI success.

Do not attempt to deploy; no secret keys in logs or commits. Report files changed and tests passed.
