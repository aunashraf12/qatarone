# Agent 4 — Codex: QA, efficiency, demo and deployment

Read `agent_tasks/00_SHARED_CONTRACT.md`.

**Owner files**: `tests/` (except files currently owned by other agents; add `test_integration.py`), `README.md`, `requirements.txt`, new `DEMO_SCRIPT.md`, new `CHECKLIST.md`. Do not edit core Python modules owned by others; send issues as PR comments.

Tasks:
- Add offline end-to-end tests for 3 supported journeys and 5 edge cases.
- Smoke test Gradio launch, measure real latency in live HF environment if available.
- Confirm requirements and Space metadata are compatible with Hugging Face Spaces.
- Prepare 2–3 minute pitch: Qatar pain point → question → conditional plan with citations → under-the-hood HF inference → disclaimer.
- Document exact Space creation, HF_TOKEN secret, team ID naming, and public-link verification.
- Build a clear issue list with severity, rather than speculative fixes.

Acceptance:
- `pytest -q` is green, no secrets, Space public and live after human deploys.
- Demo script matches actual features and does not claim government integration.
- Clearly distinguish static preview and live HF inference.
