# Agent 3 — Codex: polished Gradio app

Read `agent_tasks/00_SHARED_CONTRACT.md`.

**Owner files**: `app.py`, new `assets/` only. Do NOT modify `agent.py`, `workflows.py`, or sources.

Tasks:
- Make an impressive, mobile-friendly, Qatari-styled Gradio experience.
- Feature clear step cards with agency, official URLs, status and progress.
- Add chips/preset scenarios and an explicit HF live/offline status indicator.
- Keep checklist completion working across turns; reset when new journey starts.
- Avoid creating login / fake transaction buttons.
- Prevent raw user text from being interpreted as unsafe HTML.

Acceptance:
- `python app.py` launches successfully.
- A new user understands the value without a tutorial.
- Mobile width does not overflow and external links work.
- No invented official logos, government affiliation, or phantom services.

Do not change any API contracts. Report UI smoke tests.
