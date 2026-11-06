# QatarOne shared agent contract — read first

You are joining an in-progress 24-hour hackathon. Work on **your assigned files only**. We already have a runnable starting implementation. Do NOT replace the codebase, rewrite the architecture, add a framework, call government APIs, or request real identity documents.

Important files:
- `agent.py`: returns `(reply: str, plan_markdown: str, checklist_titles: list[str], state: dict, model_status: str)` from `process_message(message, state)`.
- `workflows.py`: `make_plan(state)` returns a list of evidence-linked step dictionaries.
- `knowledge.py`: `get_service(id)` and `search_services(query)`.
- `data/services.json`: exact official source URLs and an evidence record for each service.
- `app.py`: Gradio UI. Inputs and output contract are currently tested.

Rules:
1. Never invent eligibility, government fees, Metrash screens, portals, or transaction links.
2. Never prompt for QID numbers, Tawtheeq logins, personal documents, passwords or OTPs.
3. All procedural claims must map to verified `source_url` entries.
4. Use actual Hugging Face inference in deployed app. Offline dev fallback must remain clearly labeled.
5. Keep a human reviewer before merges. Work in a separate branch named `feature/<your-role>`.
6. Commit focused changes and document test results.
7. Must be submit-ready on Nov 7, 2026 at 2 PM Doha time; minimize dependencies and migration risk.

Success demo: user says they are moving to a rented apartment in Lusail, answers whether lease is authenticated and utilities are arranged, and receives a source-backed conditional checklist spanning MOI and Kahramaa, with PHCC optional. A second demo requests a health card or change of health center.
