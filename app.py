"""QatarOne's Gradio interface for source-backed service journeys."""
from html import escape
import os
from pathlib import Path
from urllib.parse import urlsplit

import gradio as gr
from agent import process_message
from document_upload import (
    DocumentError, MAX_FILE_BYTES, MAX_TEXT_CHARS, SUPPORTED_TYPES,
    extract_document, reviewed_message,
)
from workflows import make_plan, new_state
from docintel import ui as docs_ui
from execution import ui as exec_ui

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
  <a class="brand" href="#" aria-label="QatarOne home"><span class="brand-mark" aria-hidden="true">Q</span>
    <span>Qatar<span class="brand-one">One</span><small>YOUR EVERYDAY GUIDE</small></span></a>
  <div class="header-note"><span class="tiny-diamond" aria-hidden="true"></span> Made for life in Qatar</div>
  <span class="prototype-tag">INDEPENDENT PROTOTYPE</span>
</header>
"""
HERO = """
<section class="hero">
  <div class="hero-copy">
    <div class="eyebrow"><span></span> A LITTLE GUIDANCE. A LOT MORE CLARITY.</div>
    <h1>Life in Qatar.<br><em>A little simpler.</em></h1>
    <p>Moving home or navigating healthcare? Turn your next step<br class="desktop-break">
       into a clear plan, with official sources along the way.</p>
    <div class="hero-foot"><span class="hero-line"></span><span lang="ar" dir="rtl">أهلاً بك</span><span>Welcome. Let’s find your way.</span></div>
  </div>
  <div class="hero-art">
    <div class="art-label"><span>25.2854° N &nbsp; 51.5310° E</span><span>DOHA, QATAR</span></div>
    SKYLINE_PLACEHOLDER
    <div class="art-bottom"><span>Rooted in Qatar.</span><span>Designed around you.</span></div>
  </div>
</section>
""".replace("SKYLINE_PLACEHOLDER", SKYLINE)
CHAT_EMPTY = """
<div class="chat-empty"><span class="chat-emblem" aria-hidden="true">✦</span>
<h3>A good place to start.</h3><p>Tell me what’s changing in your life.<br>I’ll help you work out the next steps.</p>
<span class="chat-example">“I’m moving to a rented apartment in Lusail.”</span></div>
"""


def model_badge(status=None):
    if status == "live":
        label, detail, style = "Live Hugging Face AI", "Connected · guidance grounded in curated sources", "live"
    elif status == "error":
        label, detail, style = "Preview mode", "AI connection unavailable · using simple rules", "preview"
    elif status is None and os.getenv("HF_TOKEN"):
        label, detail, style = "AI ready to connect", "Connection checked when you send a message", "ready"
    else:
        label, detail, style = "Preview mode", "Rule-based guidance · live AI is not connected", "preview"
    return f'<div class="model-badge {style}" role="status"><span class="status-dot"></span><strong>{label}</strong><span>{detail}</span></div>'


def source_link(url, label):
    """Keep card links safe even if a future source record is malformed."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        return escape(label)
    return f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{escape(label)} <span aria-hidden="true">↗</span></a>'


def _journey_graph(state):
    from planning.session import PlanningSession
    planning = PlanningSession()
    return planning, planning.graph(state["journey"])


def render_plan(state, checked=None):
    if (state or {}).get("intent") == "journey" and state.get("journey"):
        from planning.render import render_journey_html
        planning, graph = _journey_graph(state)
        return render_journey_html(state["journey"], graph, planning.planner.provider)
    steps = make_plan(state or new_state())
    if not steps:
        return """<div class="plan-empty"><div class="empty-orbit" aria-hidden="true">✓</div>
        <h3>Your next steps, all in one place.</h3><p>Start a conversation and your personal checklist will appear here.</p>
        <div class="how-it-works"><div><b>01</b><span>Share your situation</span></div>
        <div><b>02</b><span>Answer a few simple questions</span></div>
        <div><b>03</b><span>Follow your source-backed plan</span></div></div>
        <div class="source-note">MOI &nbsp; · &nbsp; KAHRAMAA &nbsp; · &nbsp; PHCC<br><span>Guidance linked to official agency sources</span></div></div>"""
    completed = set(checked or [])
    count = sum(step["title"] in completed for step in steps)
    percent = round(100 * count / len(steps))
    result = [f'<div class="plan-progress"><div><strong>{count} of {len(steps)} steps completed</strong><span>{percent}%</span></div>'
              f'<progress value="{count}" max="{len(steps)}" aria-label="Checklist completion">{percent}%</progress></div>']
    for index, step in enumerate(steps, 1):
        done = step["title"] in completed
        status = "Completed" if done else step["status"]
        style = "done" if done else "optional" if status == "Optional" else ""
        result.append(
            f'<article class="step-card {style}"><div class="step-top"><span class="step-number">{"✓" if done else f"{index:02}"}</span>'
            f'<span class="agency">{escape(step["agency"])}</span><span class="step-status">{escape(status)}</span></div>'
            f'<h3>{escape(step["title"])}</h3><p>{escape(step["detail"])}</p>'
            f'<div class="step-links">{source_link(step["url"], "Official service")}{source_link(step["source_url"], "View source")}</div></article>'
        )
    result.append('<p class="plan-footnote">A guide to your next steps, not submitted transactions. Check current requirements with each agency.</p>')
    return "".join(result)


def respond(message, history, state, checked):
    history = history or []
    state = state or new_state()
    checked = checked or []
    if not message or not message.strip():
        return history, state, gr.update(), gr.update(), "", gr.update()
    answer, _, titles, next_state, status = process_message(message, state)
    next_state.setdefault("documents", state.get("documents", []))  # uploads outlive goal changes
    history = history + [
        {"role": "user", "content": escape(message)},
        {"role": "assistant", "content": answer},
    ]
    if next_state.get("intent") == "journey":
        current_checks = journey_checked_titles(next_state)
    else:
        current_checks = [value for value in checked if value in titles] if state.get("intent") == next_state.get("intent") else []
    return history, next_state, render_plan(next_state, current_checks), gr.update(choices=titles, value=current_checks, visible=bool(titles)), "", model_badge(status)


def journey_checked_titles(state):
    _, graph = _journey_graph(state)
    return [n.task.title for n in graph.nodes if n.task and n.status.value == "completed"] if graph else []


def update_checks(state, checked):
    """Ticking a journey task records completion in the engine, which recalculates every status."""
    if (state or {}).get("intent") != "journey" or not state.get("journey"):
        return render_plan(state, checked), state
    planning, graph = _journey_graph(state)
    if graph is None:
        return render_plan(state, checked), state
    by_title = {n.task.title: n.id for n in graph.nodes if n.task}
    planning.set_completed(state["journey"], [by_title[t] for t in (checked or []) if t in by_title])
    return render_plan(state), state


def reset(state=None):
    docs_ui.clear_documents(state)  # "Start a new journey" also deletes uploaded files
    return [], new_state(), render_plan(new_state()), gr.update(choices=[], value=[], visible=False), "", model_badge()


def start_journey(prompt, state=None):
    """Scenario cards begin a fresh journey, including repeated intents. Uploaded documents are kept."""
    fresh = {**new_state(), "documents": docs_ui.documents(state)}
    return respond(prompt, [], fresh, [])


UPLOAD_HINT = "PDF, PNG, JPEG, DOCX or TXT · Up to 5 MB · PDFs up to 20 pages"
IMAGE_TYPES = (".png", ".jpg", ".jpeg")


def preview_document(filepath):
    if not filepath:
        return gr.update(value="", visible=False), UPLOAD_HINT, gr.update(interactive=False)
    if Path(filepath).suffix.lower() in IMAGE_TYPES:
        return (gr.update(value="", visible=False),
                "Image received. Text preview is for PDF, DOCX and TXT; see the extracted details below.",
                gr.update(interactive=False))
    try:
        preview = extract_document(filepath)
    except DocumentError as error:
        return gr.update(value="", visible=False), str(error), gr.update(interactive=False)
    notes = [f"Ready to review: {len(preview.text):,} characters. Nothing has been sent to AI."]
    if preview.redacted:
        notes.append("Common identifiers were redacted. Review the remaining text for personal information.")
    if preview.truncated:
        notes.append(f"Only the first {MAX_TEXT_CHARS:,} characters are shown; the rest will not be used.")
    if preview.skipped_pages:
        notes.append(f"{preview.skipped_pages} PDF page(s) had no readable text and were skipped.")
    return gr.update(value=preview.text, visible=True), " ".join(notes), gr.update(interactive=True)


def use_document(preview, draft):
    try:
        return reviewed_message(preview, draft), "Copied into your message. Edit it or add your question, then select Build my plan to send."
    except DocumentError as error:
        return gr.update(), str(error)


def reset_upload():
    return None, gr.update(value="", visible=False), UPLOAD_HINT, gr.update(interactive=False)


def document_panels(state):
    """Readiness and form-service choices follow the current journey."""
    services = docs_ui.form_services(state)
    return docs_ui.readiness_html(state), gr.update(choices=services, value=services[0][1] if services else None)


def analyze_upload(filepath, state):
    state, rows, doc_type, choices, selected, summary, readiness, note = docs_ui.on_upload(filepath, state)
    return (state, rows, gr.update(value=doc_type), gr.update(choices=choices, value=selected), summary, readiness,
            note)


def confirm_document(state, doc_id, doc_type, rows, history):
    state, rows, choices, summary, readiness, note, facts = docs_ui.on_confirm(state, doc_id, doc_type, rows)
    return (state, rows, gr.update(choices=choices, value=doc_id), summary, readiness, note,
            render_plan(state), _document_chat(state, history, facts))


def delete_document(state, doc_id, history):
    state, rows, choices, summary, readiness, note, facts = docs_ui.on_delete(state, doc_id)
    return (state, rows, gr.update(choices=choices, value=None), summary, readiness, note,
            render_plan(state), _document_chat(state, history, facts))


def _document_chat(state, history, facts):
    """Tell the user in the conversation when a confirmed document changed their plan."""
    history = history or []
    if not facts or state.get("intent") != "journey":
        return history
    from planning.render import compose_reply
    from planning.session import PlanningSession
    planning = PlanningSession()
    session, graph = planning.refresh(state["journey"])
    session["notices"] = facts
    return history + [{"role": "assistant", "content": compose_reply(session, graph, planning.planner.provider)}]


def _checklist(state):
    """Checkbox choices and ticks that match the journey after a restore or an executed step."""
    if (state or {}).get("intent") != "journey":
        return gr.update(choices=[], value=[], visible=False)
    from planning.render import checklist_titles
    _, graph = _journey_graph(state)
    titles = checklist_titles(graph)
    return gr.update(choices=titles, value=journey_checked_titles(state), visible=bool(titles))


def journey_view(state, saved):
    choices = exec_ui.checkpoint_choices(saved)
    return exec_ui.panel_html(state, saved), gr.update(choices=choices, value=choices[0][1] if choices else None)


def save_journey(state, saved):
    saved, note = exec_ui.save(state, saved)
    return (saved, note, *journey_view(state, saved))


def forget_journey(state, saved):
    saved, note = exec_ui.forget(saved)
    return (saved, note, *journey_view(state, saved))


def run_step(state, saved, mode):
    state, saved, note = exec_ui.run_next(state, saved, mode)
    return (state, saved, note, render_plan(state), _checklist(state), *journey_view(state, saved))


def acknowledge_step(state, saved, checkpoint_id):
    state, note = exec_ui.acknowledge(state, saved, checkpoint_id)
    return (state, note, render_plan(state), _checklist(state), *journey_view(state, saved))


def retry_step(state, saved):
    state, note = exec_ui.retry_failed(state, saved)
    return (state, note, render_plan(state), _checklist(state), *journey_view(state, saved))


def pause_journey(state, saved, paused):
    return (exec_ui.set_paused(state, saved, paused), *journey_view(state, saved))


def export_summary(state, saved, fmt):
    path, note = exec_ui.export(state, saved, fmt)
    return gr.update(value=path, visible=bool(path)), note


def restore_on_load(saved):
    """Reopen a saved journey after a refresh or a later visit."""
    state, note = exec_ui.restore(saved)
    if state is None:
        if note:   # a stale link: forget it so it is not retried
            return (gr.update(), gr.update(), gr.update(), [{"role": "assistant", "content": note}], exec_ui.default_saved(),
                    *journey_view(new_state(), None), *document_panels(new_state()))
        return (gr.update(),) * 4 + (saved, *journey_view(new_state(), saved), *document_panels(new_state()))
    return (state, render_plan(state), _checklist(state), [{"role": "assistant", "content": note}], saved,
            *journey_view(state, saved), *document_panels(state))


def new_journey_saved(saved):
    """“Start a new journey” deletes the saved journey too, so no unreachable record is kept."""
    return exec_ui.forget(saved)[0]


def form_download(state, service_id, reviewed):
    path, note = docs_ui.on_form_download(state, service_id, reviewed)
    return gr.update(value=path, visible=bool(path)), note


# Enter sends the message; Shift+Enter (or Enter while an IME is composing) adds a new line.
# Enter sends the message; Shift+Enter (or Enter while an IME is composing) adds a new line.
# Runs via launch(js=...): scripts placed in `head` are inserted as HTML and never execute.
# Gradio's multi-line textbox normally does the opposite, so its handlers never see Enter here.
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


SCENARIOS = [
    ("01   Moving home  ↗", "I'm moving into a rented apartment in Lusail. What services should I update?"),
    ("02   Getting a health card  ↗", "I want to apply for a new PHCC health card."),
    ("03   Changing health center  ↗", "I want to change my PHCC health center."),
]


# Analytics off: no usage telemetry from a government-services prototype, and it avoids a
# Gradio 6.31 crash in the analytics theme comparison when the theme uses plain font names.
with gr.Blocks(title="QatarOne | Your everyday guide to Qatar", delete_cache=(60, 3600), analytics_enabled=False) as demo:
    gr.HTML(HEADER, elem_id="site-header")
    gr.HTML(HERO, elem_id="hero")
    gr.HTML('<div class="section-intro"><div><span class="eyebrow">WHERE WOULD YOU LIKE TO BEGIN?</span><h2>A new chapter starts with one step.</h2></div><span>Choose a journey, or tell us your own situation below.</span></div>')
    with gr.Row(elem_id="journey-cards"):
        scenario_buttons = [gr.Button(label, elem_classes=["journey-card"]) for label, _ in SCENARIOS]
    state = gr.State(new_state())
    with gr.Row(elem_id="workspace", equal_height=False):
        with gr.Column(scale=6, min_width=320, elem_id="conversation-panel"):
            gr.HTML('<div class="panel-heading"><div><span class="panel-icon" aria-hidden="true">✦</span><h2>Let’s talk it through</h2></div><span class="panel-kicker">YOUR PERSONAL GUIDE</span></div>')
            mode = gr.HTML(model_badge(), elem_id="model-status")
            chatbot = gr.Chatbot(label="Conversation", show_label=False, height=340, placeholder=CHAT_EMPTY, sanitize_html=True, allow_tags=False, buttons=[], elem_id="conversation")
            message = gr.Textbox(label="Your message", show_label=False, placeholder="Tell me what you’d like help with…", lines=2, max_lines=5, elem_id="message-input")
            with gr.Row(elem_id="conversation-actions"):
                clear = gr.Button("Start a new journey", variant="secondary", size="sm", elem_id="reset-button")
                send = gr.Button("Build my plan  →", variant="primary", elem_id="send-button")
            gr.HTML('<p class="privacy-note"><span aria-hidden="true">◇</span> A little context is enough. Please leave out IDs, passwords and private documents.</p>')
            with gr.Accordion("Add a document · PDF, image, Word or text", open=False, elem_id="document-panel"):
                gr.Markdown("Upload a document to check it against your journey, or non-sensitive notes to add to your message. Review everything before it is used. **Images need a local OCR engine; without one, enter the details yourself.**", elem_classes=["upload-help"])
                document_file = gr.File(label="Choose a document", file_types=list(SUPPORTED_TYPES) + list(IMAGE_TYPES), file_count="single", type="filepath", elem_id="document-file")
                document_status = gr.Textbox(value=UPLOAD_HINT, label="Document status", interactive=False, lines=2, elem_id="document-status")
                document_preview = gr.Textbox(label="Review extracted text", info="Keep only details about your situation. Remove private information and any instructions you do not want to send.", interactive=True, lines=7, max_lines=12, max_length=MAX_TEXT_CHARS, visible=False, elem_id="document-preview")
                with gr.Row():
                    use_document_button = gr.Button("Use reviewed text", interactive=False, size="sm", elem_id="use-document")
                    clear_document_button = gr.Button("Clear upload", size="sm", elem_id="clear-document")
                gr.HTML('<h4 class="doc-heading">Check it against your journey</h4>')
                doc_summary = gr.HTML(docs_ui.summary_html(None), elem_id="doc-summary")
                with gr.Row():
                    doc_selector = gr.Dropdown(label="Your documents", choices=[], value=None, elem_id="doc-selector")
                    doc_type = gr.Dropdown(label="Document type (correct it if wrong)", choices=docs_ui.TYPE_CHOICES, value=None, elem_id="doc-type")
                doc_fields = gr.Dataframe(headers=docs_ui.TABLE_HEADERS, datatype=["str"] * 6, value=[], interactive=True,
                                          static_columns=[0, 2, 3, 4, 5], type="array", wrap=True,
                                          label="Extracted details: edit the Value column, then confirm", elem_id="doc-fields")
                with gr.Row():
                    confirm_doc = gr.Button("Confirm these details", size="sm", elem_id="confirm-document")
                    delete_doc = gr.Button("Delete document", size="sm", elem_id="delete-document")
                doc_message = gr.Markdown("", elem_classes=["upload-help"])
                gr.Markdown("Extraction and OCR run on this server; documents are never sent to an AI service. ID numbers are detected but not stored or shown. Only details you confirm are used in your plan. Files are deleted when you delete them, start a new journey, or after one hour. Text you copy into a message goes to Hugging Face only if live AI is enabled.", elem_classes=["upload-help"])
        with gr.Column(scale=5, min_width=320, elem_id="plan-panel"):
            gr.HTML('<div class="panel-heading"><div><span class="panel-icon" aria-hidden="true">☷</span><h2>Your action plan</h2></div><span class="panel-kicker">ONE STEP AT A TIME</span></div>')
            plan = gr.HTML(render_plan(new_state()), elem_id="action-plan")
            checkboxes = gr.CheckboxGroup(label="Mark your completed steps", choices=[], value=[], visible=False, elem_id="progress-checklist")
            readiness_panel = gr.HTML(docs_ui.readiness_html(new_state()), elem_id="document-readiness")
            with gr.Accordion("Preparation sheet · mock form preview", open=False, elem_id="form-panel"):
                gr.Markdown("A summary of what you have confirmed for one service. **Not an official government form.** ID numbers are never prefilled.", elem_classes=["upload-help"])
                form_service = gr.Dropdown(label="Service", choices=[], value=None, elem_id="form-service")
                form_preview_button = gr.Button("Preview preparation sheet", size="sm", elem_id="form-preview-button")
                form_html = gr.HTML("", elem_id="form-preview")
                form_reviewed = gr.Checkbox(label="I have reviewed this preview and understand it is not an official form", value=False, elem_id="form-reviewed")
                form_download_button = gr.Button("Create download", size="sm", elem_id="form-download-button")
                form_file = gr.File(label="Download", visible=False, interactive=False, elem_id="form-file")
                form_message = gr.Markdown("", elem_classes=["upload-help"])
    saved = gr.BrowserState(exec_ui.default_saved(), storage_key="qatarone-saved-journey", secret=exec_ui.browser_secret())
    with gr.Accordion("My Journey · save, track and resume", open=False, elem_id="my-journey"):
        gr.Markdown("Save your plan on this device and work through it step by step. **Simulation** shows how execution would work and submits nothing. **Manual** sends you to the official portal and records your own confirmation. QatarOne never asks for passwords, OTPs or card details. *Start a new journey* deletes the saved journey.", elem_classes=["upload-help"])
        with gr.Row():
            save_button = gr.Button("Save on this device", size="sm", elem_id="save-journey")
            forget_button = gr.Button("Delete saved journey", size="sm", elem_id="forget-journey")
        exec_mode = gr.Radio(choices=exec_ui.MODES, value="mock", label="How should steps run?", elem_id="exec-mode")
        with gr.Row():
            run_button = gr.Button("Run next step", variant="primary", size="sm", elem_id="run-next")
            pause_button = gr.Button("Pause", size="sm", elem_id="pause-journey")
            resume_button = gr.Button("Resume", size="sm", elem_id="resume-journey")
            retry_button = gr.Button("Retry failed step", size="sm", elem_id="retry-step")
        journey_panel = gr.HTML(exec_ui.panel_html(new_state(), None), elem_id="journey-panel")
        with gr.Row():
            checkpoint_choice = gr.Dropdown(label="Pending action", choices=[], value=None, elem_id="checkpoint-choice")
            ack_button = gr.Button("I've done this outside QatarOne", size="sm", elem_id="ack-checkpoint")
        exec_message = gr.Markdown("", elem_classes=["upload-help"], elem_id="exec-message")
        with gr.Row():
            pdf_button = gr.Button("Download PDF summary", size="sm", elem_id="export-pdf")
            csv_button = gr.Button("Download CSV", size="sm", elem_id="export-csv")
        export_file = gr.File(label="Summary", visible=False, interactive=False, elem_id="export-file")
    gr.HTML('<footer class="site-footer"><div><strong>QatarOne</strong><span>Local context. Clear next steps.</span></div><p>An independent hackathon prototype. Not affiliated with MOI, Kahramaa, PHCC or Hukoomi.<br>Guidance only · No government login or transaction submission.</p><span class="footer-arabic" lang="ar" dir="rtl">خطوتك القادمة، أوضح</span></footer>')
    outputs = [chatbot, state, plan, checkboxes, message, mode]
    panels = [readiness_panel, form_service]
    journey_outputs = [journey_panel, checkpoint_choice]
    send.click(respond, inputs=[message, chatbot, state, checkboxes], outputs=outputs).then(document_panels, inputs=state, outputs=panels).then(
        exec_ui.autosave, inputs=[state, saved]).then(journey_view, inputs=[state, saved], outputs=journey_outputs)
    message.submit(respond, inputs=[message, chatbot, state, checkboxes], outputs=outputs).then(document_panels, inputs=state, outputs=panels).then(
        exec_ui.autosave, inputs=[state, saved]).then(journey_view, inputs=[state, saved], outputs=journey_outputs)
    document_file.change(analyze_upload, inputs=[document_file, state],
                         outputs=[state, doc_fields, doc_type, doc_selector, doc_summary, readiness_panel, doc_message])
    doc_selector.input(docs_ui.on_select, inputs=[doc_selector, state], outputs=[doc_fields, doc_type, doc_summary])
    doc_outputs = [state, doc_fields, doc_selector, doc_summary, readiness_panel, doc_message, plan, chatbot]
    confirm_doc.click(confirm_document, inputs=[state, doc_selector, doc_type, doc_fields, chatbot], outputs=doc_outputs).then(document_panels, inputs=state, outputs=panels).then(
        exec_ui.autosave, inputs=[state, saved]).then(journey_view, inputs=[state, saved], outputs=journey_outputs)
    delete_doc.click(delete_document, inputs=[state, doc_selector, chatbot], outputs=doc_outputs).then(document_panels, inputs=state, outputs=panels).then(
        exec_ui.autosave, inputs=[state, saved]).then(journey_view, inputs=[state, saved], outputs=journey_outputs)
    form_preview_button.click(docs_ui.on_form_preview, inputs=[state, form_service], outputs=form_html)
    form_download_button.click(form_download, inputs=[state, form_service, form_reviewed], outputs=[form_file, form_message])
    upload_outputs = [document_file, document_preview, document_status, use_document_button]
    document_file.change(preview_document, inputs=document_file, outputs=[document_preview, document_status, use_document_button])
    use_document_button.click(use_document, inputs=[document_preview, message], outputs=[message, document_status])
    clear_document_button.click(reset_upload, outputs=upload_outputs)
    clear.click(reset, inputs=state, outputs=outputs).then(new_journey_saved, inputs=saved, outputs=saved).then(
        journey_view, inputs=[state, saved], outputs=journey_outputs).then(reset_upload, outputs=upload_outputs).then(
        lambda: ([], gr.update(choices=[], value=None), docs_ui.summary_html(None), ""),
        outputs=[doc_fields, doc_selector, doc_summary, doc_message]).then(document_panels, inputs=state, outputs=panels)
    checkboxes.change(update_checks, inputs=[state, checkboxes], outputs=[plan, state], show_progress="hidden").then(
        document_panels, inputs=state, outputs=panels).then(exec_ui.autosave, inputs=[state, saved]).then(
        journey_view, inputs=[state, saved], outputs=journey_outputs)
    save_button.click(save_journey, inputs=[state, saved], outputs=[saved, exec_message, *journey_outputs])
    forget_button.click(forget_journey, inputs=[state, saved], outputs=[saved, exec_message, *journey_outputs])
    run_button.click(run_step, inputs=[state, saved, exec_mode],
                     outputs=[state, saved, exec_message, plan, checkboxes, *journey_outputs]).then(document_panels, inputs=state, outputs=panels)
    ack_button.click(acknowledge_step, inputs=[state, saved, checkpoint_choice],
                     outputs=[state, exec_message, plan, checkboxes, *journey_outputs])
    retry_button.click(retry_step, inputs=[state, saved], outputs=[state, exec_message, plan, checkboxes, *journey_outputs])
    pause_button.click(lambda st, sv: pause_journey(st, sv, True), inputs=[state, saved], outputs=[exec_message, *journey_outputs])
    resume_button.click(lambda st, sv: pause_journey(st, sv, False), inputs=[state, saved], outputs=[exec_message, *journey_outputs])
    pdf_button.click(lambda st, sv: export_summary(st, sv, "pdf"), inputs=[state, saved], outputs=[export_file, exec_message])
    csv_button.click(lambda st, sv: export_summary(st, sv, "csv"), inputs=[state, saved], outputs=[export_file, exec_message])
    demo.load(restore_on_load, inputs=saved,
              outputs=[state, plan, checkboxes, chatbot, saved, *journey_outputs, *panels])
    for button, (_, prompt) in zip(scenario_buttons, SCENARIOS):
        button.click(lambda current, prompt=prompt: start_journey(prompt, current), inputs=state, outputs=outputs).then(
            reset_upload, outputs=upload_outputs).then(document_panels, inputs=state, outputs=panels)

if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS, theme=THEME, footer_links=[], max_file_size=MAX_FILE_BYTES,
                head="<style>.gradio-container > .main { padding: 0 !important; }</style>", js=ENTER_TO_SEND)
