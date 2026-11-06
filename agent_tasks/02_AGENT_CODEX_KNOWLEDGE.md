# Agent 2 — Codex: Qatar official-source knowledge + workflow rules

Read `agent_tasks/00_SHARED_CONTRACT.md` and repository first.

**Owner files**: `data/services.json`, `knowledge.py`, `workflows.py`, `tests/test_workflows.py`. Don't edit `app.py` or `agent.py`. Keep their interfaces intact.

Tasks:
- Verify every official URL against MOI, Kahramaa, PHCC sources.
- Make moving-home / health-card / change-center conditions accurate. Guard uncertainty.
- Add at most 2 carefully verified services, not 25 weak entries. Prioritize source quality.
- Add source timestamps or verification field and tests for missing/unsupported conditions.
- Keep navigation plans procedural and conditional, no definitive eligibility/legal decision.

Acceptance:
- 100% of checklist actions trace to a working authoritative URL.
- App never calls a PHCC step mandatory for every moving resident.
- Conditions are applied in deterministic Python.
- Existing test suite remains green.

Report every source used and which exact government statement it supports.
