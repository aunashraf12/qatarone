"""Tayseer's Gradio interface: one assistant that plans, reads documents, prefills forms and tracks progress.

Every callback follows the same shape: change the session state through the backend modules, persist it,
and re-render ALL panels from that state (``render``). The plan, the next-step buttons, the form and the
progress report therefore always agree with what the journey engine and the execution engine computed.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
import threading

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no usage telemetry from a tool that handles personal documents
from copy import deepcopy
from html import escape
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import gradio as gr

import citizen                                                    # simulated citizen profile (demo dashboard)
import conversation
import documents
import workflow_execution as execution
import facts as F
import forms
import journey
import llm
import ocr
import report
import storage
import voice_ui                                                   # voice dictation (microphone beside the composer)

logging.basicConfig(level=os.getenv("QATARONE_LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("qatarone.app")

ASSETS = Path(__file__).parent / "assets"
CUSTOM_CSS = (ASSETS / "qatar.css").read_text(encoding="utf-8")
SKYLINE = (ASSETS / "doha.svg").read_text(encoding="utf-8")
THEME = gr.themes.Base(primary_hue="rose", neutral_hue="stone", font=["Segoe UI", "Arial", "sans-serif"]).set(
    body_background_fill="#f7f4ef", body_background_fill_dark="#f7f4ef",
    body_text_color="#30282b", body_text_color_dark="#30282b",
    block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
    block_border_color="#e7dfd8", block_border_color_dark="#e7dfd8",
    input_background_fill="#fcfaf7", input_background_fill_dark="#fcfaf7",
    input_border_color="#ded3cb", input_border_color_dark="#ded3cb",
    button_primary_background_fill="#861b3e", button_primary_background_fill_dark="#861b3e",
    button_primary_background_fill_hover="#6d1432", button_primary_background_fill_hover_dark="#6d1432",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
)
HEADER = """
<header class="site-header">
  <a class="brand" href="#" aria-label="Tayseer home"><span class="brand-mark" aria-hidden="true">T</span>
    <span>Tayseer<small>تيسير · YOUR EVERYDAY GUIDE</small></span></a>
  <div class="header-note"><span class="tiny-diamond" aria-hidden="true"></span> Made for life in Qatar</div>
  <span class="prototype-tag">INDEPENDENT PROTOTYPE</span>
</header>
"""
HERO = """
<section class="hero">
  <div class="hero-copy">
    <div class="eyebrow"><span></span> A LITTLE GUIDANCE. A LOT MORE CLARITY.</div>
    <h1>Life in Qatar.<br><em>A little simpler.</em></h1>
    <p>Renewing a QID, moving home or starting a business? Say it in your own words<br class="desktop-break">
       and get one ordered plan, backed by official sources.</p>
    <div class="hero-foot"><span class="hero-line"></span><span lang="ar" dir="rtl">أهلاً بك</span><span>Welcome. Let’s find your way.</span></div>
  </div>
  <div class="hero-art">
    <div class="art-label"><span>25.2854° N &nbsp; 51.5310° E</span><span>DOHA, QATAR</span></div>
    SKYLINE_PLACEHOLDER
    <div class="art-bottom"><span>Rooted in Qatar.</span><span>Designed around you.</span></div>
  </div>
</section>
""".replace("SKYLINE_PLACEHOLDER", SKYLINE)
ONBOARD_INTRO = """<div class="onboard-head"><span class="eyebrow"><span></span> START WITH YOUR PROFILE</span>
<h2>Tell Tayseer who you are.</h2><p>We'll personalise your services and keep track of your steps for this visit.</p></div>"""
ONBOARD_NOTE = """<p class="onboard-note"><span aria-hidden="true">◇</span> <b>Demo only · simulated profile.</b> This is not a government
login and nothing is verified with MOI or Metrash. Use the synthetic demo details: real QIDs and phone numbers are rejected.
Your profile stays in this browser session; the full QID is never shown, stored or sent to the AI model, and switching
profiles clears your chat, documents and tasks.</p>"""
CHAT_EMPTY = """
<div class="chat-empty"><span class="chat-emblem" aria-hidden="true">✦</span>
<h3>What do you need to get done?</h3><p>One request or several at once, in English or Arabic.</p>
<span class="chat-example">“I need to renew my QID and health card.”</span></div>
"""
SCENARIOS = [
    ("01   Renew QID + health card  ↗", "I need to renew my QID and health card."),
    ("02   Moving home  ↗", "I'm moving to a new rented apartment in Lusail."),
    ("03   New job in Qatar  ↗", "I'm relocating to Qatar for work."),
    ("04   Start a business  ↗", "I want to register a new business."),
]
N_BUTTONS = 4
STATUS_CLASS = {"done": "done", "ready": "ready", "in_progress": "ready", "waiting_you": "you", "after": "later",
                "blocked": "hold", "needs_info": "ask"}
_HEALTH: dict = {}
COMPOSER_TYPES = ["image", ".pdf", ".txt"]
UPLOAD_TYPES = [".txt", ".md", ".json", ".csv", ".pdf", ".png", ".jpg", ".jpeg", ".webp"]
MAX_FILES_PER_TURN = 5
THUMB_SIDE = 320


def _ocr_status() -> dict:
    """Which readers exist on this server (computed once; never touches a document)."""
    try:
        status = {s["name"]: s for s in ocr.providers_status()}
    except Exception:
        status = {}
    local = next((n for n in ("rapidocr", "tesseract") if status.get(n, {}).get("available")), None)
    return {"docai": bool(status.get("docai", {}).get("available")), "local": local}


OCR_STATUS = _ocr_status()
OCR_NOTE = ('<p id="ocr-note">Photos and scans are read on this server by ' + {
    "rapidocr": "the local RapidOCR engine (Latin text and digits; Arabic words are not reliable, so type those in)",
    "tesseract": "the local Tesseract engine"}.get(OCR_STATUS["local"] or "", "no OCR engine (none is installed: text PDFs and text files still work)")
    + '. Nothing is sent to the AI model.</p>')


# --------------------------------------------------------------------------- rendering
def safe_link(url, label):
    """Only https links to a real host are rendered as links."""
    try:
        parsed = urlsplit(url or "")
    except ValueError:
        return ""
    if parsed.scheme != "https" or not parsed.netloc:
        return ""
    return f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{escape(label)} <span aria-hidden="true">↗</span></a>'


def model_badge(state=None):
    ai = (state or {}).get("ai") or {}
    client = llm.get_client()
    model = escape(client.config.model)
    provider = escape(client.config.provider)
    if state and state.get("history") and ai.get("status") == "live":
        # Three separate facts: the model is reachable, it understood the message, it wrote the reply.
        # "Live AI" is shown only when all three hold. Failure reasons stay in the server log.
        understanding, wrote = ai.get("understanding", "model"), ai.get("reply") == "model"
        understood = understanding in ("model", "model+rules")
        grounded = " from official records" if ai.get("route") in ("service", "followup") else ""
        if understanding == "none":
            label, detail, style = "AI connected", f"{model} via {provider} · this reply came from a button or upload, not the model", "ready"
        elif understood and wrote:
            label, detail, style = "Live AI", f"{model} via {provider} · understood your message · wrote this reply{grounded}", "live"
        elif understood:
            how = ("AI wording is switched off" if ai.get("reply_reason") == "switched_off" else
                   "this reply uses the standard wording" + grounded)
            label, detail, style = "AI understood your message", f"{model} via {provider} · {how}", "ready"
        elif wrote:
            label, detail, style = "AI wrote this reply", f"{model} via {provider} · built-in rules understood your message", "ready"
        else:
            label, detail, style = "Built-in rules used for this reply", f"{model} is connected but was not used for this reply", "preview"
    elif state and state.get("history") and ai.get("status") == "degraded":
        reason = re.sub(r"\s*\(\d+\)", "", llm.USER_MESSAGES.get(ai.get("category"), llm.USER_MESSAGES["unknown"]).split(".")[0])
        label, detail, style = "Offline fallback", escape(reason) + " · using built-in language rules", "preview"
    elif not client.configured:
        label, detail, style = "Offline mode", "Built-in language rules · live AI is not configured", "preview"
    elif _HEALTH.get("status") == "live":
        label, detail, style = "Live AI ready", f"{model} via {provider}", "live"
    elif _HEALTH.get("status") == "degraded":
        reason = llm.USER_MESSAGES.get(_HEALTH.get("category"), llm.USER_MESSAGES["unknown"]).split(".")[0]
        label, detail, style = "Offline fallback", escape(reason), "preview"
    else:
        label, detail, style = "AI ready to connect", f"{model} via {provider} · checked on your first message", "ready"
    return f'<div class="model-badge {style}" role="status"><span class="status-dot"></span><strong>{label}</strong><span>{detail}</span></div>'


def _tracker(record):
    if not record.get("steps"):
        return ""
    dots = []
    for step in record["steps"]:
        cls = {"done": "d", "failed": "f", "waiting": "w"}.get(step["status"], "")
        tag = " (practice)" if step.get("mode") == "simulated" else ""
        dots.append(f'<li class="{cls}" title="{escape(step.get("evidence") or "")}">{escape(step["label"])}{tag}</li>')
    return f'<ol class="tracker">{"".join(dots)}</ol>'


def _task_card(index, view, state, current_id):
    d = view["detail"]
    status = view["status"]
    label = journey.STATUS_LABEL[status]
    if status == "done":
        label = {"user_reported": "Done · your report", "already_done": "Already done", "externally_verified": "Done · confirmed"}.get(view["completion"], "Done")
    why = ""
    if status == "after" and view["after"]:
        why = "Comes after: " + ", ".join(view["after"][:2])
    elif status == "blocked" and view["blockers"]:
        item = view["blockers"][0]
        quote = next((s for s in item["sources"] if s.get("quote")), None)
        why = escape(item["text"].split(": ", 1)[-1])
        if quote:
            why += f'<span class="quote">“{escape(quote["quote"].strip())}” {safe_link(quote["url"], "source")}</span>'
    elif status == "needs_info":
        why = escape(" ".join(F.question_for(f) for item in view["needs"] for f in item["fact_ids"][:2]))
    elif view["id"] == current_id:
        point = execution.current(state, [view])
        why = "Next: " + escape(point["step"]["label"]) if point else ""
    why = f'<p class="why">{why if status == "blocked" else escape(why) if status == "after" else why}</p>' if why else ""
    body = []
    if d["summary"]:
        body.append(f"<p>{escape(d['summary'][:320])}</p>")
    if d["steps"]:
        body.append("<h4>How to apply (official page)</h4><ol>" + "".join(f"<li>{escape(s)}</li>" for s in d["steps"][:6]) + "</ol>")
    if d["documents"]:
        have = documents.confirmed_types(state)
        items = []
        for text in d["documents"]:
            kinds = F.doc_types_in(text)
            mark = ' <span class="ok">on file ✓</span>' if kinds and all(k in have for k in kinds) else ""
            items.append(f"<li>{escape(text)}{mark}</li>")
        body.append("<h4>Documents listed</h4><ul>" + "".join(items) + "</ul>")
    if d["other_requirements"]:
        body.append("<h4>Also stated</h4><ul>" + "".join(f"<li>{escape(t)}</li>" for t in d["other_requirements"][:4]) + "</ul>")
    if d["fees"]:
        body.append(f"<h4>Fees</h4><p>{escape(d['fees'])}</p>")
    if d["processing_time"]:
        body.append(f"<h4>Processing time</h4><p>{escape(d['processing_time'])}</p>")
    for item in view["advisories"][:2]:
        body.append(f'<p class="advisory">Worth knowing: {escape(item["text"])}</p>')
    if d["unknown"]:
        body.append('<p class="unknown">Not published on the official page: ' + escape(", ".join(u.replace("_", " ") for u in d["unknown"])) + ".</p>")
    for caveat in d["caveats"]:
        body.append(f'<p class="unknown">{escape(caveat)}</p>')
    links = " ".join(x for x in (safe_link(d["page_url"], "Official page"),
                                 safe_link(d["apply_url"], "Apply") if d["apply_url"] != d["page_url"] else "") if x)
    goal = f'<span class="goal-chip">{escape(view["goals"][0])}</span>' if view["goals"] else ""
    return (f'<article class="task-card {STATUS_CLASS[status]}{" current" if view["id"] == current_id else ""}">'
            f'<div class="step-top"><span class="step-number">{"✓" if status == "done" else f"{index:02}"}</span>'
            f'<span class="agency">{escape(d["provider"] or "")}</span><span class="chip {STATUS_CLASS[status]}">{escape(label)}</span></div>'
            f'<h3>{escape(view["title"])}</h3>{goal}{why}{_tracker(view["execution"])}'
            f'<details><summary>Official details and sources</summary>{"".join(body)}'
            f'<div class="step-links">{links}</div><p class="verify">{escape(journey.verification_label(d))}'
            f'{" · checked " + escape(d["verified_on"]) if d.get("verified_on") else ""}</p></details></article>')


def render_plan(state, views):
    goals = (state or {}).get("goals", [])
    if not goals:
        return """<div class="plan-empty"><div class="empty-orbit" aria-hidden="true">✓</div>
        <h3>Your plan appears here.</h3><p>Tell me what you need and I'll put the official steps in the right order.</p>
        <div class="how-it-works"><div><b>01</b><span>Say what you need, one thing or several</span></div>
        <div><b>02</b><span>Answer only what changes your plan</span></div>
        <div><b>03</b><span>Upload documents, review the prefilled form, follow each step</span></div></div>
        <div class="source-note">MOI &nbsp; · &nbsp; MOPH &nbsp; · &nbsp; KAHRAMAA &nbsp; · &nbsp; MOCI<br><span>Every step links to its official page</span></div></div>"""
    p = execution.progress(state, views)
    percent = round(100 * p["completed"] / p["total"]) if p["total"] else 0
    out = [f'<div class="plan-progress"><div><strong>{p["completed"]} of {p["total"]} steps completed</strong><span>{percent}%</span></div>'
           f'<progress value="{p["completed"]}" max="{max(p["total"], 1)}" aria-label="Plan completion">{percent}%</progress></div>']
    point = execution.current(state, views)
    current_id = point["task"]["id"] if point else None
    for goal in goals:
        if goal.get("status") == "ambiguous":
            out.append(f'<article class="task-card ask"><div class="step-top"><span class="agency">Waiting for your choice</span></div>'
                       f'<h3>{escape(" / ".join(o["label"] for o in goal["options"][:4]))}</h3></article>')
        elif goal.get("status") == "listing_only":
            out.append(f'<article class="task-card hold"><div class="step-top"><span class="agency">Catalogue listing only</span></div>'
                       f'<h3>{escape(goal["label"])}</h3><p class="why">No current official page describes this procedure, so there are no verified steps to show.</p></article>')
    for index, view in enumerate(views, 1):
        out.append(_task_card(index, view, state, current_id))
    out.append('<p class="plan-footnote">A guide, not a submission. Tayseer never logs in to Metrash, sends applications or takes payments.</p>')
    return "".join(out)


def render_docs(state):
    docs = (state or {}).get("documents", [])
    if not docs:
        return ('<div class="docs-empty"><p>Upload a document and I\'ll read the details, flag anything unclear and use them to check '
                'readiness and prefill forms.</p><p class="hint">Text files and PDFs with a text layer are read automatically. '
                'Try the synthetic samples in <code>data/samples/</code>. Files stay on this server and are never sent to the AI model.</p></div>')
    rows = []
    for doc in docs:
        state_label = {"confirmed": "Confirmed by you", "needs_review": "Needs your review", "unreadable": "Could not be read",
                       "unrecognised": "Not recognised"}.get(doc["status"], doc["status"])
        cls = "done" if doc["status"] == "confirmed" else "ask" if doc["status"] == "needs_review" else "hold"
        flags = [f for f in doc.get("fields", []) if f["flag"] and f["value"]]
        note = escape(doc.get("problem") or (flags[0]["label"] + ": " + flags[0]["flag"] if flags else ""))
        rows.append(f'<li><span class="chip {cls}">{state_label}</span><b>{escape(doc["type_label"])}</b>'
                    f'<span class="file">{escape(doc["filename"])}</span>{f"<em>{note}</em>" if note else ""}</li>')
    return f'<ul class="doc-list">{"".join(rows)}</ul>'


def render_progress(state, views):
    if not (state or {}).get("goals"):
        return '<div class="docs-empty"><p>Your progress and a downloadable report will appear here once you have a plan.</p></div>'
    p = execution.progress(state, views)
    tiles = [("Completed (your report)", p["user_reported"] + p["already_done"]), ("Confirmed by an agency", p["externally_verified"]),
             ("Practice run only", p["simulated"]), ("Still pending", p["pending"])]
    events = "".join(f'<li><time>{escape(e["at"][11:16])}</time><span class="chip {"done" if e["kind"] in ("user_reported", "auto", "user_approved") else "ask"}">'
                     f'{escape(e["kind"].replace("_", " "))}</span>{escape(e["text"])}</li>' for e in reversed(state.get("events", [])[-12:]))
    return ('<div class="progress-tiles">' + "".join(f"<div><b>{n}</b><span>{escape(t)}</span></div>" for t, n in tiles) + "</div>"
            '<p class="hint">“Confirmed by an agency” stays at 0: Tayseer has no connection to government systems, so it only records what you report.</p>'
            + (f'<h4 class="log-title">Recent activity</h4><ul class="event-log">{events}</ul>' if events else ""))


def buttons_for(state, views):
    """Up to four context buttons: answers to the pending question, or the current checkpoint's actions."""
    pending = (state or {}).get("pending") or {}
    if pending.get("kind") == "choice":
        goal = next((g for g in state["goals"] if g["id"] == pending["goal_id"]), None)
        return [{"label": o["label"][:48], "kind": "say", "value": str(i)} for i, o in enumerate((goal or {}).get("options", [])[:N_BUTTONS], 1)]
    if pending.get("kind") == "facts":
        facts = pending["fact_ids"]
        if facts == ["kb.has_valid_qid"]:
            return [{"label": "Still valid", "kind": "say", "value": "It is still valid"}, {"label": "Expired", "kind": "say", "value": "It has expired"},
                    {"label": "Not sure", "kind": "say", "value": "I'm not sure"}]
        if len(facts) == 1:
            return [{"label": "Yes", "kind": "say", "value": "Yes"}, {"label": "No", "kind": "say", "value": "No"},
                    {"label": "Not sure", "kind": "say", "value": "I'm not sure"}]
        return [{"label": "Yes to both", "kind": "say", "value": "Yes"}, {"label": "No to both", "kind": "say", "value": "No"},
                {"label": "Not sure", "kind": "say", "value": "I'm not sure"}]
    if pending.get("kind") == "form_field":
        instance = state.get("forms", {}).get(pending.get("service_id"))
        options = forms.options_for(instance, pending["field_id"]) if instance else []
        return [{"label": label[:48], "kind": "say", "value": label} for _, label in options[:N_BUTTONS]]
    if pending.get("kind") == "checkpoint":
        point = execution.current(state, views)
        if point:
            return [{"label": label, "kind": "act", "value": action} for action, label in point["actions"][:N_BUTTONS]]
    return []


def _form_choices(state):
    return [(instance["title"].replace("Practice form: ", "Practice: "), sid) for sid, instance in (state or {}).get("forms", {}).items()]


def _form_outputs(instance):
    """Form-tab controls that depend on the kind of form: export (practice) or generate/preview/download (official)."""
    official = forms.is_official(instance)
    ready = forms.generated_ready(instance)
    generated = (instance or {}).get("generated") or {}
    previews = [p for p in generated.get("previews", []) if os.path.exists(p)] if ready else []
    return [gr.update(visible=instance is not None and not official),
            gr.update(visible=official),
            gr.update(value=previews or None, visible=bool(previews)),
            gr.update(value=generated["pdf"], visible=True) if ready else gr.update(visible=False)]


def render(state, message_value="", files=None):
    """Recompute every panel from the session state. Order matches ``OUTPUTS``."""
    state = state or conversation.new_state()
    views = journey.task_views(state) if state.get("goals") else []
    buttons = buttons_for(state, views)
    state.setdefault("ui", {})["buttons"] = buttons
    button_updates = [gr.update(value=buttons[i]["label"], visible=True) if i < len(buttons) else gr.update(visible=False)
                      for i in range(N_BUTTONS)]
    ui = state["ui"]
    review = next((d for d in state.get("documents", []) if d["id"] == ui.get("review_doc") and d["status"] in ("needs_review", "unreadable")), None)
    if review is None:
        review = next((d for d in state.get("documents", []) if d["status"] == "needs_review"
                       or (d["status"] == "unreadable" and d.get("fields"))), None)
    ui["review_doc"] = review["id"] if review else None
    choices = _form_choices(state)
    point = execution.current(state, views)
    selected = ui.get("form") if ui.get("form") in state.get("forms", {}) else None
    if point and point["task"]["id"] in state.get("forms", {}) and (selected is None or point["step"]["id"] in ("review", "practice_submit")):
        selected = point["task"]["id"]
    if selected is None and choices:
        selected = choices[0][1]
    ui["form"] = selected
    instance = state.get("forms", {}).get(selected) if selected else None
    saved = storage.save_journey(state) if (state.get("goals") or state.get("documents")) else False
    return [
        state,
        state["journey_key"] if saved else gr.update(),
        state.get("history", []),
        model_badge(state),
        render_plan(state, views),
        *button_updates,
        message_value,
        render_docs(state),
        gr.update(visible=review is not None),
        (f"**Check what I read from your {review['type_label']}** ({escape(review['filename'])}). Fix anything that's wrong, then confirm."
         + (f"\n\n_{review['problem']}_" if review.get("problem") else "")) if review else "",
        documents.review_rows(review) if review else [],
        gr.update(choices=choices, value=selected, visible=bool(choices)),
        gr.update(value=forms.rows(instance) if instance else [], visible=instance is not None),
        forms.render_html(instance) if instance else '<div class="docs-empty"><p>When a step in your plan has an official form or a practice form, I\'ll prefill it here from your confirmed documents and your answers.</p></div>',
        render_progress(state, views),
        state["journey_key"] if saved else "",
        files,
        *_form_outputs(instance),
        gr.update(value=bool(ui.get("consent_remote"))),
        citizen.tasks_html(state, views),
    ]


# --------------------------------------------------------------------------- callbacks
def on_load(saved_key):
    state = storage.load_journey(saved_key) if saved_key else None
    if state:
        conversation.refresh(state)          # recompute from persisted goals/facts/completions
        log.info("journey_restored tasks=%s", len(journey.journey_service_ids(state)))
    return render(state or conversation.new_state())


def respond(message, state, profile=None):
    """A chat turn. ``message`` is text, or ``{"text", "files"}`` from the composer (pasted or attached files).
    ``profile`` is the session's simulated citizen profile; only its first name reaches the conversation."""
    files = []
    if isinstance(message, dict):
        files = [f["path"] if isinstance(f, dict) else str(f) for f in (message.get("files") or [])]
        message = message.get("text") or ""
    if files:                                  # pasted screenshots and attachments go through the document pipeline
        state = _add_documents(state, files, via_chat=True)
    if message and message.strip():
        state, _ = conversation.handle_message(state, message, user_name=citizen.first_name(profile))
    return render(state)


def press(index, state):
    buttons = ((state or {}).get("ui") or {}).get("buttons") or []
    if index >= len(buttons):
        return render(state)
    button = buttons[index]
    if button["kind"] == "say":
        state, _ = conversation.handle_message(state, button["value"])
    else:
        state, _ = conversation.handle_action(state, button["value"], button["label"])
    return render(state)


def reset(state):
    if state and storage.valid_key(state.get("journey_key")):
        storage.delete_journey(state["journey_key"])
    fresh = conversation.new_state()
    out = render(fresh)
    out[1] = ""                               # forget the browser's resume key
    return out


def start_journey(prompt, state, profile=None):
    if state and storage.valid_key(state.get("journey_key")):
        storage.delete_journey(state["journey_key"])
    return respond(prompt, conversation.new_state(), profile)


# --------------------------------------------------------------------------- simulated citizen profile
def fill_demo(index):
    p = citizen.DEMO_PROFILES[index]
    return p["name"], p["qid"], p["phone"], ""


def _fresh_session(state):
    """Forget the previous journey entirely (stored copy included) so no chat, document or task carries over."""
    if state and storage.valid_key(state.get("journey_key")):
        storage.delete_journey(state["journey_key"])
    out = render(conversation.new_state())
    out[1] = ""                               # forget the browser's resume key
    return out


def _cleared_extras():
    """Files and fields outside ``render`` that could still show the previous profile's data."""
    return [gr.update(value=None, visible=False), gr.update(value=None, visible=False), ""]


def enter_profile(name, qid, phone, state):
    profile, errors = citizen.validate(name, qid, phone)
    if errors:
        return [gr.update()] * len(OUTPUTS) + [gr.update(), citizen.errors_html(errors)] + [gr.update()] * (len(PROFILE_OUTPUTS) - 2)
    log.info("demo_profile_started")          # never log the name, QID or phone
    return _fresh_session(state) + [profile, "", gr.update(visible=False), gr.update(visible=True), citizen.welcome_html(profile),
                                    citizen.profile_html(profile), "", "", "", *_cleared_extras()]


def exit_profile(state):
    return _fresh_session(state) + [None, "", gr.update(visible=True), gr.update(visible=False), "", "", "", "", "", *_cleared_extras()]


def on_upload(files, state):
    paths = files if isinstance(files, list) else [files] if files else []
    if not paths:
        return render(state)
    return render(_add_documents(state, paths), files=None)


def _is_temp_upload(path) -> bool:
    """Only Gradio's temporary copies are deleted after reading; never a file the user keeps elsewhere."""
    try:
        resolved = Path(path).resolve()
    except OSError:
        return False
    roots = [Path(tempfile.gettempdir()).resolve()]
    if os.getenv("GRADIO_TEMP_DIR"):
        roots.append(Path(os.environ["GRADIO_TEMP_DIR"]).resolve())
    return any(root == resolved or root in resolved.parents for root in roots)


def _discard_upload(path) -> None:
    if _is_temp_upload(path):
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


def _thumbnail(path):
    """A small copy of an attached image for the chat bubble (Gradio's cache cleaner removes it within the hour)."""
    try:
        from PIL import Image, ImageOps
        from gradio.utils import get_upload_folder
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw) or raw
            image = image.convert("RGB")
            image.thumbnail((THUMB_SIDE, THUMB_SIDE))
            folder = Path(get_upload_folder()) / "tayseer_chat"
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / f"{uuid4().hex}.jpg"
            image.save(out, "JPEG", quality=80)
        return str(out)
    except Exception:
        return None


def _wanted_fields(state) -> list[str]:
    """Field ids of the official forms being prepared: extra details worth keeping from any upload."""
    wanted = []
    for instance in state.get("forms", {}).values():
        if forms.is_official(instance):
            wanted += [f["id"] for f in forms.field_specs(instance["service_id"])]
    return list(dict.fromkeys(wanted))


def _add_documents(state, paths, via_chat=False):
    """Read uploaded or pasted files (OCR for images and scans) and queue them for the user's review."""
    state = deepcopy(state) if state else conversation.new_state()
    before = {v["id"]: v["status"] for v in journey.task_views(state)} if state["goals"] else {}
    lead, shown, names = [], [], []
    wanted = _wanted_fields(state)
    consent = bool(state.setdefault("ui", {}).get("consent_remote"))
    for path in paths[:MAX_FILES_PER_TURN]:
        name = Path(str(path)).name
        names.append(name)
        problem = documents.check_file(path)
        if problem:
            lead.append(f"I couldn't take “{name}”: {problem}")
            shown.append(f"📎 {name}")
            _discard_upload(path)
            continue
        doc = documents.ingest(str(path), wanted=wanted or None, consent_remote=consent)
        state["documents"].append(doc)
        thumb = _thumbnail(path) if via_chat and Path(str(path)).suffix.lower() in documents.IMAGE_SUFFIXES else None
        shown.append({"path": thumb, "alt_text": f"Attached image: {name}"} if thumb else f"📎 {name}")
        _discard_upload(path)
        if doc["status"] == "unrecognised":
            lead.append(f"I couldn't tell what kind of document “{name}” is, so I haven't used it.")
        elif doc["status"] == "unreadable":
            lead.append(f"I couldn't read “{name}”: {doc['problem']} " + ("You can type the details into the review table instead."
                                                                            if doc["fields"] else ""))
        else:
            flagged = [f for f in doc["fields"] if f["flag"]]
            found = sum(1 for f in doc["fields"] if f["value"])
            by_ocr = doc.get("read_by") not in ("text_layer", "none")
            lead.append(f"I read your {doc['type_label']}{' using OCR' if by_ocr else ''} ({found} of {len(doc['fields'])} details)"
                        + ("; OCR can misread characters, so every detail needs a look" if by_ocr else
                           f"; {len(flagged)} need{'s' if len(flagged) == 1 else ''} a look" if flagged else "")
                        + ". Please check them in the Documents tab and confirm.")
            lead.extend(f"_{note}_" for note in doc.get("notes", [])[:1])
    if len(paths) > MAX_FILES_PER_TURN:
        lead.append(f"I take up to {MAX_FILES_PER_TURN} files at a time; send the rest in another message.")
        for path in paths[MAX_FILES_PER_TURN:]:
            _discard_upload(path)
    state["documents"] = state["documents"][-12:]
    user_turn = shown if via_chat else "Uploaded " + ", ".join(names)
    state, _ = conversation.after_change(state, lead, before, user_text=user_turn)
    return state


def set_consent(value, state):
    state = deepcopy(state) if state else conversation.new_state()
    state.setdefault("ui", {})["consent_remote"] = bool(value)
    return state


def confirm_document(table, state):
    state = deepcopy(state) if state else conversation.new_state()
    doc = next((d for d in state["documents"] if d["id"] == state.get("ui", {}).get("review_doc")), None)
    if doc is None:
        return render(state)
    before = {v["id"]: v["status"] for v in journey.task_views(state)} if state["goals"] else {}
    rows = table.values.tolist() if hasattr(table, "values") else table
    documents.apply_edits(doc, rows)
    notes = documents.confirm(state, doc)
    lead = [f"Thanks, your {doc['type_label']} details are confirmed."] + notes
    state, _ = conversation.after_change(state, lead, before, user_text=f"Confirmed {doc['type_label']} details")
    return render(state)


def discard_document(state):
    state = deepcopy(state) if state else conversation.new_state()
    doc_id = state.get("ui", {}).get("review_doc")
    state["documents"] = [d for d in state["documents"] if d["id"] != doc_id]
    return render(state)


def pick_form(choice, state):
    state = deepcopy(state) if state else conversation.new_state()
    state.setdefault("ui", {})["form"] = choice
    return render(state)


def save_form(table, choice, state):
    state = deepcopy(state) if state else conversation.new_state()
    instance = state.get("forms", {}).get(choice)
    if instance is None:
        return render(state)
    before = {v["id"]: v["status"] for v in journey.task_views(state)}
    rows = table.values.tolist() if hasattr(table, "values") else table
    forms.apply_edits(instance, rows)
    issues = forms.problems(instance)
    if forms.is_official(instance):
        lead = ["Saved your changes to the official form." + (f" It still needs: {'; '.join(issues[:4])}." if issues else
                                                               " Everything it needs is in: press Generate official PDF when you're ready.")]
    else:
        lead = ["Saved your changes to the form." + ("" if issues else " It's complete now.")]
    state["last_prompt"] = None
    state, _ = conversation.after_change(state, lead, before)
    return render(state)


def generate_form(choice, state):
    """Fill the official PDF template with confirmed values. Preparation only: nothing is submitted or completed."""
    state = deepcopy(state) if state else conversation.new_state()
    instance = state.get("forms", {}).get(choice)
    if instance is None or not forms.is_official(instance):
        return render(state)
    before = {v["id"]: v["status"] for v in journey.task_views(state)}
    try:
        generated, issues = forms.generate(instance)
    except Exception as exc:                      # template or PDF failure: say so, never crash the UI
        log.warning("form_generate_failed template=%s reason=%s", instance.get("template_id"), type(exc).__name__)
        generated, issues = None, ["the PDF could not be written on this server. Try again in a moment."]
    if generated:
        lead = [f"Your official form is ready: {generated['fields']} fields filled from your confirmed details."]
        # where to download it and the sign-and-date reminder come from the task's review checkpoint (workflow_execution)
        lead += [f"_{w}_" for w in generated.get("warnings", [])[:2]]
    else:
        lead = ["I can't generate the official form yet: " + "; ".join(issues[:4]) + "."]
    state["last_prompt"] = None
    state, _ = conversation.after_change(state, lead, before)
    return render(state)


def export_form(choice, state):
    instance = (state or {}).get("forms", {}).get(choice)
    if instance is None:
        return gr.update(visible=False)
    return gr.update(value=forms.export(instance), visible=True)


def download_report(state):
    if not state or not (state.get("goals") or state.get("documents")):
        return gr.update(visible=False)
    return gr.update(value=report.write_report(state), visible=True)


def resume(code, state):
    loaded = storage.load_journey((code or "").strip())
    if not loaded:
        gr.Warning("That resume code doesn't match a saved journey on this server.")
        return render(state)
    conversation.refresh(loaded)
    return render(loaded)


def _startup_health():
    try:                                      # load the knowledge base + journey catalog before the first message
        journey.planner()
        import matching
        matching.search("renew driving license")
        log.info("knowledge_base_ready services=%s", len(journey.planner().provider.services))
    except Exception:
        log.exception("knowledge_base_warmup_failed")
    client = llm.get_client()
    if not client.configured:
        log.info("llm_health status=offline reason=no_token model=%s provider=%s", client.config.model, client.config.provider)
        return
    result = client.health_check()
    _HEALTH.update(result.public())
    log.info("llm_health status=%s category=%s latency_ms=%s model=%s provider=%s", result.status, result.category,
             result.latency_ms, result.model, result.provider)


ENTER_TO_SEND = """() => {
  const inBox = (event) => event.target.closest && event.target.closest("#message-input textarea");
  const handle = (event) => {
    const box = inBox(event);
    if (!box || event.key !== "Enter" || event.isComposing) return;
    event.stopPropagation();          // keep Gradio's own Enter/Shift+Enter handling out
    if (event.shiftKey) return;       // browser inserts the new line natively
    event.preventDefault();
    if (event.type === "keydown" && box.value.trim()) document.querySelector("#send-button")?.click();
  };
  document.addEventListener("keydown", handle, true);
  document.addEventListener("keypress", handle, true);
}"""
# Enter with an attached or pasted file and no text also sends (the composer shows the attachment as a thumbnail).
ATTACHMENT_ENTER = """() => {
  document.addEventListener("keydown", (event) => {
    const box = event.target.closest && event.target.closest("#message-input textarea");
    if (!box || event.key !== "Enter" || event.shiftKey || event.isComposing || box.value.trim()) return;
    if (document.querySelector("#message-input .thumbnails, #message-input .thumbnail-item, #message-input img")) {
      event.preventDefault();
      document.querySelector("#send-button")?.click();
    }
  }, true);
}"""
LAUNCH_JS = f"() => {{ ({ENTER_TO_SEND})(); ({ATTACHMENT_ENTER})(); }}"

# --------------------------------------------------------------------------- layout
with gr.Blocks(title="Tayseer | Your everyday guide to Qatar", delete_cache=(60, 3600), analytics_enabled=False) as demo:
    gr.HTML(HEADER, elem_id="site-header")
    profile_state = gr.State(None)            # simulated citizen profile: session only, masked identifiers only
    with gr.Column(visible=True, elem_id="onboarding") as onboarding:
        gr.HTML(HERO, elem_id="hero")
        with gr.Column(elem_id="onboard-card"):
            gr.HTML(ONBOARD_INTRO)
            with gr.Row(elem_id="demo-picks"):
                demo_buttons = [gr.Button(f"Try demo profile · {p['label']}", size="sm", variant="secondary", elem_classes=["demo-pick"])
                                for p in citizen.DEMO_PROFILES]
            with gr.Row(elem_id="onboard-fields"):
                name_in = gr.Textbox(label="Full name", placeholder="e.g. Ahmed Al-Kuwari", max_lines=1, elem_id="onboard-name")
                qid_in = gr.Textbox(label="Qatar ID (synthetic)", placeholder="11 digits, e.g. 30199991234", max_lines=1, elem_id="onboard-qid")
                phone_in = gr.Textbox(label="Phone number (synthetic)", placeholder="8 digits, e.g. 50000000", max_lines=1, elem_id="onboard-phone")
            onboard_errors = gr.HTML("", elem_id="onboard-errors")
            continue_btn = gr.Button("Continue to Tayseer  →", variant="primary", size="lg", elem_id="continue-button")
            gr.HTML(ONBOARD_NOTE)
    with gr.Column(visible=False, elem_id="tayseer-app") as app_view:
        with gr.Row(elem_id="dash-top", equal_height=False):
            welcome = gr.HTML("", elem_id="dash-welcome")
            with gr.Column(scale=0, min_width=260, elem_id="profile-menu"):
                profile_card = gr.HTML("", elem_id="profile-card")
                with gr.Row(elem_id="profile-actions"):
                    switch_btn = gr.Button("Switch profile", size="sm", variant="secondary")
                    exit_btn = gr.Button("Exit demo", size="sm", variant="secondary")
        with gr.Row(elem_id="dash-grid", equal_height=False):
            with gr.Column(scale=3, min_width=300, elem_id="my-services"):
                gr.HTML('<h3 class="dash-h">My services <span>Each one starts its guided journey in your assistant below</span></h3>')
                with gr.Row(elem_id="service-cards"):
                    service_buttons = [gr.Button(f"{label}  ↗", elem_classes=["service-card"]) for label, _, _ in citizen.SERVICES]
            with gr.Column(scale=2, min_width=280, elem_id="my-tasks-col"):
                tasks_view = gr.HTML(citizen.tasks_html(None, []), elem_id="my-tasks")
        gr.HTML('<div class="section-intro"><div><span class="eyebrow">WHERE WOULD YOU LIKE TO BEGIN?</span><h2>Or start from a life event, or just type below.</h2></div><span>You can ask for several things in one message.</span></div>')
        with gr.Row(elem_id="journey-cards"):
            scenario_buttons = [gr.Button(label, elem_classes=["journey-card"]) for label, _ in SCENARIOS]
        state = gr.State(None)
        browser = gr.BrowserState("", storage_key="qatarone_journey_key")
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=6, min_width=320, elem_id="conversation-panel"):
                gr.HTML('<div class="panel-heading"><div><span class="panel-icon" aria-hidden="true">✦</span><h2>Your assistant</h2></div><span class="panel-kicker">ASK · ANSWER · APPROVE</span></div>')
                mode = gr.HTML(model_badge(), elem_id="model-status")
                chatbot = gr.Chatbot(label="Conversation", show_label=False, height=420, placeholder=CHAT_EMPTY, sanitize_html=True,
                                     allow_tags=False, buttons=[], elem_id="conversation")
                with gr.Row(elem_id="quick-replies"):
                    quick = [gr.Button("", visible=False, size="sm", variant="primary" if i == 0 else "secondary", elem_classes=["quick-reply"])
                             for i in range(N_BUTTONS)]
                message = gr.MultimodalTextbox(label="Your message", show_label=False, lines=2, max_lines=5, elem_id="message-input",
                                               placeholder="Tell me what you need, answer the question above, or paste a photo of a document…",
                                               sources=["upload"], file_types=COMPOSER_TYPES, file_count="multiple", submit_btn=False,
                                               max_plain_text_length=20000)
                mic, mic_status = voice_ui.make_components()          # voice dictation: fills the composer's text, never sends
                with gr.Row(elem_id="conversation-actions"):
                    clear = gr.Button("Start a new journey", variant="secondary", size="sm", elem_id="reset-button")
                    send = gr.Button("Send  →", variant="primary", elem_id="send-button")
                gr.HTML('<p class="privacy-note"><span aria-hidden="true">◇</span> ID numbers you type are masked before anything is stored or sent to the AI model. Photos and documents you paste or attach are read on this server, never sent to the AI model, and deleted after reading. Never share passwords or OTPs.</p>')
            with gr.Column(scale=5, min_width=320, elem_id="plan-panel"):
                with gr.Tabs(elem_id="side-tabs"):
                    with gr.Tab("Your plan"):
                        plan = gr.HTML(render_plan(None, []), elem_id="action-plan")
                    with gr.Tab("Documents"):
                        docs_html = gr.HTML(render_docs(None), elem_id="doc-status")
                        upload = gr.File(label="Upload documents", file_count="multiple", type="filepath", elem_id="doc-upload",
                                         file_types=UPLOAD_TYPES)
                        consent = gr.Checkbox(label="Allow cloud OCR (sends this document to Google Document AI)", value=False,
                                              visible=OCR_STATUS["docai"], elem_id="consent-remote")
                        gr.HTML(OCR_NOTE)
                        with gr.Group(visible=False, elem_id="review-box") as review_box:
                            review_title = gr.Markdown("")
                            review_table = gr.Dataframe(headers=["Detail", "Value (editable)", "Confidence", "Note", "Found in"], datatype="str",
                                                        type="array", column_count=5, interactive=True, wrap=True, elem_id="review-table")
                            with gr.Row():
                                discard = gr.Button("Discard this document", size="sm", variant="secondary")
                                confirm = gr.Button("Confirm these details", size="sm", variant="primary")
                    with gr.Tab("Form"):
                        form_choice = gr.Dropdown(label="Form", choices=[], visible=False, interactive=True)
                        form_table = gr.Dataframe(headers=["Field (* required)", "Value (editable)", "Status · filled from"], datatype="str", type="array",
                                                  column_count=3, interactive=True, wrap=True, visible=False, elem_id="form-table")
                        with gr.Row():
                            save = gr.Button("Save my changes", size="sm", variant="primary")
                            generate_btn = gr.Button("Generate official PDF", size="sm", variant="primary", visible=False, elem_id="generate-button")
                            export = gr.Button("Export form (HTML + JSON)", size="sm", variant="secondary", visible=False)
                        form_download = gr.DownloadButton("Download completed PDF", visible=False, size="sm", elem_id="form-download")
                        form_gallery = gr.Gallery(label="Completed form preview", visible=False, columns=1, height=520, object_fit="contain",
                                                  elem_id="form-previews", interactive=False)
                        form_html = gr.HTML("", elem_id="form-preview")
                        form_files = gr.File(label="Exported practice form", visible=False, interactive=False)
                    with gr.Tab("Progress"):
                        progress_html = gr.HTML(render_progress(None, []), elem_id="progress-panel")
                        report_button = gr.Button("Download progress report", size="sm", variant="primary")
                        report_file = gr.File(label="Progress report", visible=False, interactive=False)
                        resume_code = gr.Textbox(label="Your resume code (keep it private)", interactive=False, elem_id="resume-code")
                        with gr.Row():
                            resume_input = gr.Textbox(label="Have a resume code?", placeholder="Paste it here", scale=3)
                            resume_button = gr.Button("Resume", size="sm", scale=1)
    gr.HTML('<footer class="site-footer"><div><strong>Tayseer</strong><span>Local context. Clear next steps.</span></div><p>An independent hackathon prototype. Not affiliated with MOI, Kahramaa, PHCC or Hukoomi.<br>Guidance only · No government login, no transaction submission, no payments.</p><span class="footer-arabic" lang="ar" dir="rtl">تيسير · خطوتك القادمة، أوضح</span></footer>')

    OUTPUTS = [state, browser, chatbot, mode, plan, *quick, message, docs_html, review_box, review_title, review_table,
               form_choice, form_table, form_html, progress_html, resume_code, upload,
               export, generate_btn, form_gallery, form_download, consent, tasks_view]
    PROFILE_OUTPUTS = [profile_state, onboard_errors, onboarding, app_view, welcome, profile_card, name_in, qid_in, phone_in,
                       report_file, form_files, resume_input]
    demo.load(on_load, inputs=[browser], outputs=OUTPUTS)
    send.click(respond, inputs=[message, state, profile_state], outputs=OUTPUTS)
    message.submit(respond, inputs=[message, state, profile_state], outputs=OUTPUTS)
    clear.click(reset, inputs=[state], outputs=OUTPUTS)
    for i, button in enumerate(quick):
        button.click(lambda s, i=i: press(i, s), inputs=[state], outputs=OUTPUTS)
    for button, (_, prompt) in zip(scenario_buttons, SCENARIOS):
        button.click(lambda s, p, prompt=prompt: start_journey(prompt, s, p), inputs=[state, profile_state], outputs=OUTPUTS)
    for button, (_, _, prompt) in zip(service_buttons, citizen.SERVICES):   # My services: adds to the current plan via chat
        button.click(lambda s, p, prompt=prompt: respond(prompt, s, p), inputs=[state, profile_state], outputs=OUTPUTS)
    for i, button in enumerate(demo_buttons):
        button.click(lambda i=i: fill_demo(i), outputs=[name_in, qid_in, phone_in, onboard_errors])
    continue_btn.click(enter_profile, inputs=[name_in, qid_in, phone_in, state], outputs=OUTPUTS + PROFILE_OUTPUTS)
    for button in (switch_btn, exit_btn):
        button.click(exit_profile, inputs=[state], outputs=OUTPUTS + PROFILE_OUTPUTS)
    upload.upload(on_upload, inputs=[upload, state], outputs=OUTPUTS)
    confirm.click(confirm_document, inputs=[review_table, state], outputs=OUTPUTS)
    discard.click(discard_document, inputs=[state], outputs=OUTPUTS)
    form_choice.input(pick_form, inputs=[form_choice, state], outputs=OUTPUTS)
    save.click(save_form, inputs=[form_table, form_choice, state], outputs=OUTPUTS)
    generate_btn.click(generate_form, inputs=[form_choice, state], outputs=OUTPUTS)
    export.click(export_form, inputs=[form_choice, state], outputs=[form_files])
    consent.input(set_consent, inputs=[consent, state], outputs=[state])
    report_button.click(download_report, inputs=[state], outputs=[report_file])
    resume_button.click(resume, inputs=[resume_input, state], outputs=OUTPUTS)
    voice_ui.wire(mic, mic_status, message)                        # voice dictation: mic.stop_recording -> message

if os.getenv("QATARONE_SKIP_HEALTH") != "1":
    threading.Thread(target=_startup_health, daemon=True).start()

if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS + voice_ui.CSS, theme=THEME, footer_links=[], js=LAUNCH_JS, max_file_size=documents.MAX_BYTES,   # voice dictation: + voice_ui.CSS
                head="<style>.gradio-container > .main { padding: 0 !important; }</style>")
