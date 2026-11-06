"""Gradio rendering for multi-intent journeys (chat reply, plan markdown and plan HTML).

Everything shown is derived from the session and the engine graph. Uncertainty is
separated into: unknown facts (questions), documents to prepare (as published),
uncertain eligibility / unpublished details, source conflicts, and goals the
catalog cannot plan. Links are rendered only for absolute https URLs.
"""
from __future__ import annotations

from collections import defaultdict
from html import escape
from typing import Any, Optional
from urllib.parse import urlsplit

STATUS = {
    "ready": ("Ready", "✓"), "blocked": ("Blocked", "■"), "needs_info": ("Needs info", "?"),
    "completed": ("Completed", "✓"), "not_applicable": ("Not applicable", "–"),
}
VERIFY = {"verified": "Reviewed source", "unverified": "Extracted, not reviewed", "synthetic": "Demo rule"}
GOAL_STATUS = {
    "resolved": "Planned", "ambiguous": "Choose a service", "unsupported": "No official service found",
    "catalog_only": "Directory entry only", "unresolved": "Not planned (no service chosen)", "removed": "Removed",
    "duplicate": "Already in your plan",
}
METHOD_NOTE = ("Goals were identified by offline keyword and catalog search, not an AI model. "
               "Statuses come from the journey engine in strict mode: only reviewed, evidence-backed rules can block.")
UNKNOWN_LABELS = {"eligibility": "eligibility", "required_documents": "required documents", "fees": "fees",
                  "processing_time": "processing time", "steps": "steps", "description": "description"}


def _safe(url: Optional[str]) -> Optional[str]:
    try:
        parsed = urlsplit(url or "")
    except ValueError:
        return None
    return url if parsed.scheme == "https" and parsed.netloc else None


def _link(url: Optional[str], label: str) -> str:
    safe = _safe(url)
    if not safe:
        return ""
    return f'<a href="{escape(safe, quote=True)}" target="_blank" rel="noopener noreferrer">{escape(label)} <span aria-hidden="true">↗</span></a>'


def fact_label(provider, fact_id: str) -> str:
    definition = provider.get_fact_definition(fact_id)
    text = definition.question if definition else fact_id
    return text.removeprefix("Please confirm: ").rstrip("?")


def task_insights(node, provider) -> dict[str, Any]:
    """Classify what is known/unknown about one task, from catalog metadata and the graph."""
    meta = node.task.metadata if node.task else {}
    unknown = [UNKNOWN_LABELS.get(f, f) for f in meta.get("unknown_fields", [])]
    caveats = meta.get("caveats", [])
    conflicts = [c for c in caveats if "disagree" in c.lower()]
    deps = {d.id: d for d in provider.dependencies_for_task(node.id)}
    prerequisites = []
    for evaluation in node.evaluations:
        dep = deps.get(evaluation.dependency_id)
        fact = dep.requirement.fact if dep and dep.requirement and dep.requirement.fact else None
        prerequisites.append({"fact": fact, "label": fact_label(provider, fact) if fact else evaluation.explanation,
                              "enforced": evaluation.enforced, "outcome": evaluation.outcome,
                              "explanation": evaluation.explanation})
    documents, seen = [], set()
    for text in meta.get("guidance_requirements", []):   # source data repeats sentences; show each once
        key = " ".join(text.lower().split())
        if key not in seen:
            seen.add(key)
            documents.append(text)
    return {
        "documents": documents,
        "unknown": unknown,
        "eligibility_unknown": "eligibility" in meta.get("unknown_fields", []),
        "conflicts": conflicts,
        "caveats": [c for c in caveats if c not in conflicts],
        "prerequisites": prerequisites,
    }


# ---------------------------------------------------------------------- chat reply
def compose_reply(session: dict[str, Any], graph, provider, first: bool = False) -> str:
    lines: list[str] = []
    goals = [g for g in session["goals"] if g["status"] != "removed"]
    if first:
        lines.append(f"I found **{len(goals)} service goals** in your message "
                     "*(offline catalog search — not an AI model)*:")
        for i, goal in enumerate(goals, 1):
            if goal["status"] == "resolved":
                lines.append(f"{i}. **{goal['title']}** — {goal['agency'] or 'agency not stated'}")
            elif goal["status"] == "ambiguous":
                lines.append(f"{i}. “{goal['clause']}” — matches several services; please choose below.")
            elif goal["status"] == "catalog_only":
                lines.append(f"{i}. “{goal['clause']}” — only a directory entry exists, with no published procedure, so I won't plan it.")
            else:
                lines.append(f"{i}. “{goal['clause']}” — no current official service found. I won't guess one.")
    lines.extend(session.get("notices", []))
    if graph is not None:
        counts = defaultdict(int)
        for node in graph.nodes:
            counts[node.status.value] += 1
        summary = ", ".join(f"{counts[k]} {STATUS[k][0].lower()}" for k in ("ready", "needs_info", "blocked", "completed") if counts[k])
        if summary:
            lines.append(f"\nYour combined plan now has **{len(graph.nodes)} tasks**: {summary}.")
    question = session.get("pending")
    if question:
        lines.append(f"\n**{question['text']}**")
        if question["kind"] == "choose_service":
            for i, option in enumerate(question["options"], 1):
                lines.append(f"{i}. {option['label']} — {option.get('agency') or 'agency not stated'}")
            lines.append("\nReply with a number, or **none** if none of these fit.")
        else:
            if question["affects"]:
                lines.append("Affects: " + ", ".join(question["affects"]) + ".")
            lines.append(f"*{question['why']}* Reply **yes** or **no**, or **not sure** to skip.")
    elif graph is not None:
        lines.append("\nNo more questions right now. Follow the plan on the right and tick tasks as you complete them.")
    return "\n".join(lines).strip()


def plan_markdown(session: dict[str, Any], graph) -> str:
    if graph is None:
        return "### Your combined Qatar journey\n\nChoose a service to start your plan."
    lines = ["### Your combined Qatar journey", "*Guidance only, not submitted transactions.*", ""]
    for node in graph.nodes:
        service = node.service
        lines.append(f"- **{node.task.title if node.task else node.id}** · {STATUS[node.status.value][0]}")
        if service:
            for url, label in ((service.service_url, "Official service"),):
                if _safe(url):
                    lines.append(f"  [{label}]({url})")
    return "\n".join(lines)


def checklist_titles(graph) -> list[str]:
    return [n.task.title if n.task else n.id for n in graph.nodes if n.status.value != "not_applicable"] if graph else []


# ---------------------------------------------------------------------- plan HTML
def _status_badge(status: str) -> str:
    label, icon = STATUS[status]
    return f'<span class="j-status j-{status}"><span aria-hidden="true">{icon}</span> {label}</span>'


def _verify_badge(status: Optional[str]) -> str:
    if not status:
        return ""
    return f'<span class="j-verify j-v-{escape(status)}">{escape(VERIFY.get(status, status))}</span>'


def render_journey_html(session: dict[str, Any], graph, provider) -> str:
    goals = [g for g in session["goals"] if g["status"] != "removed"]
    parts = ['<div class="journey-plan">']
    if graph is not None:
        applicable = [n for n in graph.nodes if n.status.value != "not_applicable"]
        done = sum(n.status.value == "completed" for n in applicable)
        pct = round(100 * done / len(applicable)) if applicable else 0
        parts.append(f'<div class="plan-progress"><div><strong>{done} of {len(applicable)} tasks completed</strong><span>{pct}%</span></div>'
                     f'<progress value="{done}" max="{len(applicable) or 1}" aria-label="Journey completion">{pct}%</progress></div>')

    parts.append('<div class="j-goals" aria-label="Your service goals">')
    for i, goal in enumerate(goals, 1):
        title = goal["title"] or f"“{goal['clause']}”"
        parts.append(f'<div class="j-goal j-goal-{goal["status"]}"><span class="j-goal-n">{i:02}</span>'
                     f'<span class="j-goal-title">{escape(title)}</span><span class="j-goal-state">{GOAL_STATUS.get(goal["status"], goal["status"])}</span></div>')
    parts.append('</div>')

    if graph is not None:
        insights = {n.id: task_insights(n, provider) for n in graph.nodes}
        # Facts needed by more than one workflow are shared prerequisites (asked once).
        fact_users = defaultdict(set)
        for node in graph.nodes:
            for p in insights[node.id]["prerequisites"]:
                if p["fact"]:
                    fact_users[p["fact"]].add(node.id)
        parts.append('<section class="j-workflow" aria-label="Workflow"><h4>Your workflow</h4>')
        for node in graph.nodes:
            prereq_html = []
            for p in insights[node.id]["prerequisites"]:
                if not p["fact"]:
                    continue
                answer = session["facts"].get(p["fact"])
                state = "met" if p["outcome"] == "satisfied" else "unknown" if answer is None else "unmet"
                kind = "Required" if p["enforced"] else "Advisory"
                shared = ' <b class="j-shared">shared</b>' if len(fact_users[p["fact"]]) > 1 else ""
                prereq_html.append(f'<span class="j-fact j-fact-{state}" title="{escape(p["explanation"], quote=True)}">'
                                   f'{kind}: {escape(p["label"])}{shared}</span>')
            title = node.task.title if node.task else node.id
            parts.append('<div class="j-lane">'
                         + (f'<div class="j-facts">{"".join(prereq_html)}</div><span class="j-arrow" aria-hidden="true">↓</span>' if prereq_html else "")
                         + f'<div class="j-node j-{node.status.value}">{_status_badge(node.status.value)}<strong>{escape(title)}</strong></div></div>')
        parts.append('</section>')

        for index, node in enumerate(graph.nodes, 1):
            info = insights[node.id]
            task = node.task
            service = node.service
            title = task.title if task else node.id
            done = node.status.value == "completed"
            parts.append(f'<article class="step-card j-card {"done" if done else ""}"><div class="step-top">'
                         f'<span class="step-number">{"✓" if done else f"{index:02}"}</span>'
                         f'<span class="agency">{escape(service.provider if service else "")}</span>{_status_badge(node.status.value)}</div>'
                         f'<h3>{escape(title)}</h3>{_verify_badge(task.verification_status.value if task else None)}')
            reasons = [r.explanation for r in node.blocking_reasons]
            if reasons:
                parts.append('<p class="j-why"><b>Why blocked:</b> ' + escape(" ".join(reasons)) + '</p>')
            if node.missing_facts:
                parts.append('<p class="j-why"><b>Waiting for your answer:</b> '
                             + escape("; ".join(fact_label(provider, f) for f in node.missing_facts)) + '</p>')
            if info["documents"]:
                parts.append('<div class="j-sub"><b>Published requirements to prepare</b><ul>'
                             + "".join(f'<li dir="auto">{escape(d)}</li>' for d in info["documents"]) + '</ul></div>')
            flags = []
            if info["eligibility_unknown"]:
                flags.append("Eligibility is not published: confirm with the agency before applying.")
            other_unknown = [u for u in info["unknown"] if u != "eligibility"]
            if other_unknown:
                flags.append("Not published: " + ", ".join(other_unknown) + ".")
            flags.extend("Needs verification — " + c for c in info["conflicts"])
            advisory = [p["explanation"] for p in info["prerequisites"] if not p["enforced"] and p["outcome"] != "satisfied"]
            flags.extend("Advisory (not enforced): " + a for a in advisory)
            if flags:
                parts.append('<ul class="j-flags">' + "".join(f"<li>{escape(f)}</li>" for f in flags) + '</ul>')
            links = [_link(service.service_url if service else None, "Official service")]
            links += [_link(s.url, "View source") for s in graph.sources if task and s.id in task.source_ids]
            parts.append(f'<div class="step-links">{"".join(l for l in links if l)}</div></article>')

    unresolved = [g for g in goals if g["status"] in ("unsupported", "catalog_only", "unresolved")]
    if unresolved:
        parts.append('<section class="j-verify-box"><h4>Not planned</h4><ul>')
        for goal in unresolved:
            parts.append(f'<li><b>“{escape(goal["clause"])}”</b>: {GOAL_STATUS[goal["status"]]}. '
                         'Check the Hukoomi portal or the agency directly; QatarOne will not guess a requirement.</li>')
        parts.append('</ul></section>')
    parts.append(f'<p class="plan-footnote">{escape(METHOD_NOTE)} A guide to your next steps, not submitted transactions.</p></div>')
    return "".join(parts)
