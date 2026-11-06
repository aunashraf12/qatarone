# Start coding agents in parallel

You cannot run five coding agents safely in the *same* working directory. Initialize a Git repository and create isolated worktrees, each on its own branch. One human reviews and merges each contribution.

## Step 1: Run the existing baseline locally

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python app.py
```

Set the Hugging Face token as environment variable **locally only** or as a Space Secret later. Without `HF_TOKEN`, the interface still works in clearly labeled offline development preview; it is NOT demonstrating the required live inference.

## Step 2: Set up version control

```bash
git init
git add .
git commit -m "Initial QatarOne baseline"
```

If you already have a GitHub repository, initialize it there instead and push this initial commit.

## Step 3: Create four separate working directories

From inside your base project directory:

```bash
git worktree add ../qatarone-backend -b feature/backend
git worktree add ../qatarone-knowledge -b feature/knowledge
git worktree add ../qatarone-ui -b feature/ui
git worktree add ../qatarone-qa -b feature/qa
```

Open separate terminal windows in those directories. Start your own Codex / Claude Code installations in the corresponding worktree; paste the contents of these assigned briefs:

- Claude Code backend: `agent_tasks/00_SHARED_CONTRACT.md` and `agent_tasks/01_AGENT_CLAUDE_BACKEND.md`.
- Codex knowledge: `agent_tasks/00_SHARED_CONTRACT.md` and `agent_tasks/02_AGENT_CODEX_KNOWLEDGE.md`.
- Codex UI: `agent_tasks/00_SHARED_CONTRACT.md` and `agent_tasks/03_AGENT_CODEX_UI.md`.
- Codex QA: `agent_tasks/00_SHARED_CONTRACT.md` and `agent_tasks/04_AGENT_CODEX_QA_DEPLOY.md`.

Tell every session: **Do not edit any other agent's assigned files, run tests before committing, do not deploy or expose secrets.**

## Step 4: Integrate in stages

Back in the primary repository, after each agent commits:

```bash
git merge feature/knowledge
git merge feature/backend
git merge feature/ui
git merge feature/qa
python -m pytest -q
python app.py
```

Resolve merge conflicts with the human owner. Run the full end-to-end test **after each merge**, not just at the end. A branch might be unready; merge only when validated.

## Step 5: Deploy

Create a public Gradio Space under the team captain's Hugging Face account named `team-NN-qatarone-app` (use your actual team ID). Upload the project and set `HF_TOKEN` in Space **Settings → Secrets**, not in code. Validate the page says **Live Hugging Face inference connected**, test a new browser session, and complete the official submission sheet before Saturday November 7, 2 PM Qatar time.

**No agent is launched by reading this document.** It provides an exact handoff you can use with your own coding-agent installations.
