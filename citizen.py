"""Simulated citizen profile for the personalized dashboard (demo only).

This is profile onboarding, NOT government authentication: nothing is verified, nothing is sent to MOI/Metrash,
and only synthetic demo identifiers are accepted. The profile lives in a Gradio session ``gr.State`` (never in the
journey database) and keeps only the first name, the full name and MASKED identifiers: the full QID and phone
number are discarded as soon as they are validated, so they can never reach the AI model, a log or a report.
"""
from __future__ import annotations

import re
from html import escape
from typing import Optional

import documents
import facts as F
import forms
import journey
import workflow_execution as execution

# Synthetic identities only. Demo QIDs carry "9999" in digits 4-7 (country code 999 is not assigned) and demo
# phone numbers end in 000000, so a real QID or mobile number is rejected rather than collected.
DEMO_PROFILES = [
    {"label": "Ahmed Al-Kuwari", "name": "Ahmed Al-Kuwari", "qid": "30199991234", "phone": "50000000"},
    {"label": "Sara Haddad", "name": "Sara Haddad", "qid": "29299995678", "phone": "66000000"},
]

# Each shortcut sends a message through the normal chat pipeline, so it starts the existing journey.
SERVICES = [
    ("Update National Address", "MOI · after a move", "I need to update my National Address."),
    ("Renew health card", "PHCC · HMC", "I need to renew my health card."),
    ("Change health center", "PHCC", "I want to change my PHCC health center."),
    ("Renew residence permit (QID)", "MOI · residency", "I need to renew my QID."),
]

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NAME = re.compile(r"^[A-Za-z؀-ۿ][A-Za-z؀-ۿ '.\-]*$")


def validate(name: Optional[str], qid: Optional[str], phone: Optional[str]) -> tuple[Optional[dict], list[str]]:
    """``(citizen, [])`` for valid synthetic demo details, else ``(None, [error, ...])``. Never raises."""
    errors = []
    name = re.sub(r"\s+", " ", str(name or "")).strip()
    qid_digits = re.sub(r"[\s-]", "", str(qid or "").translate(_ARABIC_DIGITS))
    phone_digits = re.sub(r"[\s-]", "", str(phone or "").translate(_ARABIC_DIGITS))
    phone_digits = re.sub(r"^(\+|00)?974", "", phone_digits)

    if not name:
        errors.append("Enter your full name.")
    elif len(name) < 3 or len(name) > 60 or not _NAME.match(name) or len(re.findall(r"[A-Za-z؀-ۿ]", name)) < 2:
        errors.append("Your name should be 3–60 letters (English or Arabic), spaces, hyphens or apostrophes.")

    if not qid_digits:
        errors.append("Enter a Qatar ID number.")
    elif not qid_digits.isdigit() or len(qid_digits) != 11 or qid_digits[0] not in "23":
        errors.append("A Qatar ID has 11 digits and starts with 2 or 3.")
    elif qid_digits[3:7] != "9999":
        errors.append("This demo only accepts synthetic QIDs (digits 4–7 must be 9999, e.g. 30199991234). Please don't enter a real QID.")

    if not phone_digits:
        errors.append("Enter a phone number.")
    elif not phone_digits.isdigit() or len(phone_digits) != 8 or phone_digits[0] not in "3567":
        errors.append("A Qatar mobile number has 8 digits and starts with 3, 5, 6 or 7.")
    elif not phone_digits.endswith("000000"):
        errors.append("This demo only accepts synthetic phone numbers ending in 000000 (e.g. 50000000).")

    if errors:
        return None, errors
    return {"name": name, "first_name": name.split(" ")[0], "qid_masked": mask_qid(qid_digits),
            "phone_masked": "•" * 6 + phone_digits[-2:], "simulated": True}, []


def mask_qid(qid: str) -> str:
    return "*" * 7 + qid[-4:]


def first_name(citizen: Optional[dict]) -> Optional[str]:
    return (citizen or {}).get("first_name") or None


def errors_html(errors: list[str]) -> str:
    if not errors:
        return ""
    return ('<div class="onboard-errors" role="alert"><strong>Please check your details</strong><ul>'
            + "".join(f"<li>{escape(e)}</li>" for e in errors) + "</ul></div>")


def welcome_html(citizen: Optional[dict]) -> str:
    if not citizen:
        return ""
    return (f'<section class="dash-welcome"><div class="eyebrow"><span></span> YOUR TAYSEER</div>'
            f'<h1>Welcome back, <em>{escape(citizen["first_name"])}</em>.</h1>'
            f"<p>Here's what you can take care of today.</p></section>")


def profile_html(citizen: Optional[dict]) -> str:
    if not citizen:
        return ""
    initial = escape(citizen["first_name"][:1].upper())
    return (f'<div class="profile-card"><span class="avatar" aria-hidden="true">{initial}</span>'
            f'<div><strong>{escape(citizen["first_name"])}</strong>'
            f'<span class="masked" aria-label="Qatar ID, masked">QID {escape(citizen["qid_masked"])}</span></div>'
            f'<span class="sim-tag" title="Not verified. Not a government login.">SIMULATED PROFILE</span></div>')


def tasks_html(state: Optional[dict], views: list[dict]) -> str:
    """'My tasks': the local journey checklist. Statuses are Tayseer's own plan states, never government ones."""
    state = state or {}
    if not state.get("goals") and not state.get("documents"):
        return ('<div class="my-tasks"><h3>My tasks</h3><div class="tasks-empty"><p>Nothing in progress yet.</p>'
                '<span>Pick a service on the left, or tell Tayseer what changed (for example “I just moved”). '
                'Your steps, documents and forms will be tracked here.</span></div></div>')
    rows = []
    point = execution.current(state, views) if views else None
    current_id = point["task"]["id"] if point else None
    have = documents.confirmed_types(state)
    for view in [v for v in views if v["status"] != "done"][:4]:
        cls = {"ready": "ready", "in_progress": "ready", "waiting_you": "you", "after": "later", "blocked": "hold",
               "needs_info": "ask"}.get(view["status"], "")
        nxt = (f'<em>Next: {escape(point["step"]["label"])}</em>' if view["id"] == current_id and point else "")
        rows.append(f'<li><span class="chip {cls}">{escape(journey.STATUS_LABEL[view["status"]])}</span>'
                    f'<b>{escape(view["title"])}</b>{nxt}</li>')
    missing = []
    for view in views:
        if view["status"] == "done":
            continue
        for text in view["detail"].get("documents", []):
            kinds = F.doc_types_in(text)
            if kinds and not all(k in have for k in kinds) and text not in missing:
                missing.append(text)
    extras = []
    confirmed = [d for d in state.get("documents", []) if d["status"] == "confirmed"]
    review = [d for d in state.get("documents", []) if d["status"] == "needs_review"]
    if confirmed:
        extras.append(f'<li class="done-item">✓ {len(confirmed)} document{"s" if len(confirmed) != 1 else ""} confirmed: '
                      + escape(", ".join(d["type_label"] for d in confirmed[:3])) + "</li>")
    if review:
        extras.append(f'<li>{len(review)} uploaded document{"s" if len(review) != 1 else ""} waiting for your review (Documents tab)</li>')
    if missing:
        extras.append("<li>Documents still to gather: " + escape("; ".join(m[:70] for m in missing[:3])) + "</li>")
    for instance in state.get("forms", {}).values():
        title = instance.get("title", "Form").replace("Practice form: ", "")
        if forms.is_official(instance) and forms.generated_ready(instance):
            extras.append(f'<li class="done-item">✓ {escape(title)}: PDF prepared, ready to download, sign and submit yourself</li>')
        else:
            issues = forms.problems(instance)
            extras.append(f"<li>{escape(title)}: " + (f"{len(issues)} detail{'s' if len(issues) != 1 else ''} still needed"
                                                      if issues else "all details filled, review it in the Form tab") + "</li>")
    p = execution.progress(state, views) if views else {"completed": 0, "total": 0}
    head = f'<span class="tasks-count">{p["completed"]} of {p["total"]} steps done</span>' if p["total"] else ""
    return ('<div class="my-tasks"><h3>My tasks' + head + "</h3>"
            + (f'<ul class="task-rows">{"".join(rows)}</ul>' if rows else
               ('<p class="tasks-alldone">Every step in your plan is marked done.</p>' if views else ""))
            + (f'<ul class="task-extras">{"".join(extras)}</ul>' if extras else "")
            + '<p class="tasks-note">Your local checklist only. Tayseer can\'t see government application status.</p></div>')
