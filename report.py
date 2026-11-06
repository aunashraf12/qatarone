"""Progress report: one Markdown document built from the same task views the UI shows.

Completion wording is deliberate. A step is "reported by you", "already done (you said so)" or had a
"practice run only". Nothing is described as confirmed by an agency, because nothing here can confirm it.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import documents
import workflow_execution as execution
import facts as F
import journey

STATE_WORDS = {
    "done": "Completed", "ready": "Ready to start", "in_progress": "In progress", "waiting_you": "Waiting for you",
    "after": "Waiting for an earlier step", "blocked": "On hold", "needs_info": "Needs one detail from you",
}
COMPLETION_WORDS = {
    "user_reported": "reported by you (not verified by the agency)",
    "already_done": "already done, as you told me (not verified by the agency)",
    "externally_verified": "confirmed by the agency",
}


def build_markdown(state: dict) -> str:
    views = journey.task_views(state) if state.get("goals") else []
    p = execution.progress(state, views)
    lines = ["# QatarOne progress report", "",
             f"Generated {journey.now()} · Journey started {state.get('created_at', 'unknown')}", "",
             "> QatarOne is an independent guide. It does not log in to Metrash or any agency system, submit transactions or take payments. "
             "Requirements below are copied from the linked official pages; check them there before you apply.", "",
             "## Summary", "",
             f"- Steps in plan: **{p['total']}**",
             f"- Completed, reported by you: **{p['user_reported']}**",
             f"- Already done, as you told me: **{p['already_done']}**",
             f"- Confirmed by an agency: **{p['externally_verified']}** (QatarOne has no agency connection, so this stays 0)",
             f"- Practice run only (simulated, not submitted): **{p['simulated']}**",
             f"- Still pending: **{p['pending']}**", ""]
    goals = [g for g in state.get("goals", []) if g.get("status") == "resolved"]
    if goals:
        lines += ["## What you asked for", ""] + [f"- {g['label']}" + (" (added as an official prerequisite)" if g.get("origin") == "prerequisite" else "")
                                                   for g in goals] + [""]
    skipped = [g["label"] for g in state.get("goals", []) if g.get("status") == "listing_only"]
    if skipped or state.get("unsupported"):
        lines += ["## Not covered", ""]
        lines += [f"- {label}: catalogue listing only, no verified procedure in the sources" for label in skipped]
        lines += [f"- “{q}”: no matching official service found" for q in state.get("unsupported", [])] + [""]
    if views:
        lines += ["## Steps", ""]
    for i, view in enumerate(views, 1):
        d = view["detail"]
        status = STATE_WORDS[view["status"]]
        if view["status"] == "done":
            status += ", " + COMPLETION_WORDS.get(view["completion"], "status unknown")
        lines += [f"### {i}. {view['title']}", "", f"- Agency: {d['provider']}", f"- Status: **{status}**",
                  f"- Source: {journey.verification_label(d)}" + (f", checked {d['verified_on']}" if d.get("verified_on") else "")
                  + (f" · {d['page_url']}" if d.get("page_url") else "")]
        if view["status"] == "after" and view["after"]:
            lines.append("- Comes after: " + ", ".join(view["after"]))
        for item in view["blockers"]:
            quote = next((s for s in item["sources"] if s.get("quote")), None)
            lines.append("- On hold because: " + item["text"] + (f" Official text: “{quote['quote'].strip()}” ({quote['url']})" if quote else ""))
        for item in view["needs"]:
            lines.append("- Needs your answer: " + "; ".join(F.question_for(f) for f in item["fact_ids"]))
        if d["documents"]:
            lines.append("- Documents listed on the official page: " + "; ".join(d["documents"]))
        if d["fees"]:
            lines.append("- Fees on the official page: " + d["fees"])
        if d["unknown"]:
            lines.append("- Not published on the official page: " + ", ".join(u.replace("_", " ") for u in d["unknown"]))
        record = view["execution"]
        if record.get("steps"):
            lines.append("- Progress:")
            for step in record["steps"]:
                mark = {"done": "x", "failed": "!"}.get(step["status"], " ")
                mode = {"auto": "checked automatically", "simulated": "SIMULATED practice run", "user_reported": "reported by you",
                        "user_approved": "approved by you", "user_acknowledged": "acknowledged by you", "skipped": "skipped by you"}.get(step.get("mode") or "", "")
                detail = " · ".join(x for x in (mode, step.get("evidence"), step.get("at")) if x)
                lines.append(f"  - [{mark}] {step['label']}" + (f": {detail}" if detail else ""))
        lines.append("")
    known = {k: v for k, v in state.get("facts", {}).items()}
    if known:
        lines += ["## What I know about your situation", ""]
        for fact, value in sorted(known.items()):
            source = state.get("fact_sources", {}).get(fact, "you said")
            source = "from an uploaded document you confirmed" if source.startswith("document") else \
                     "because you completed a step" if source.startswith("completed") else source
            lines.append(f"- {F.question_for(fact)} **{'Yes' if value else 'No'}** ({source})")
        lines.append("")
    docs = state.get("documents", [])
    if docs:
        lines += ["## Documents", ""]
        for doc in docs:
            lines.append(f"- {doc['type_label']} ({doc['filename']}): {doc['status'].replace('_', ' ')}")
            for f in doc.get("fields", []):
                if f["value"]:
                    lines.append(f"  - {f['label']}: {documents.mask(f['field'], f['value'])}" + (f" ⚠ {f['flag']}" if f["flag"] else ""))
        lines.append("")
    forms_state = state.get("forms", {})
    if forms_state:
        lines += ["## Practice forms (not official forms)", ""]
        for instance in forms_state.values():
            status = {"draft": "draft", "approved": "approved by you", "simulated": "practice submission done (simulated)"}[instance["status"]]
            lines.append(f"- {instance['title']}: {status}" + (f", practice reference {instance['reference']}" if instance.get("reference") else ""))
        lines.append("")
    events = state.get("events", [])
    if events:
        lines += ["## Activity log", ""] + [f"- {e['at']} · {e['kind'].replace('_', ' ')} · {e['text']}" for e in events[-60:]] + [""]
    return "\n".join(lines)


def write_report(state: dict, directory: Optional[str] = None) -> str:
    directory = Path(directory or tempfile.mkdtemp(prefix="qatarone_report_"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "qatarone_progress_report.md"
    path.write_text(build_markdown(state), encoding="utf-8")
    return str(path)
