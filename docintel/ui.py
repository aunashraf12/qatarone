"""Gradio callbacks and HTML for document readiness and form previews.

Kept separate from ``app.py`` so the logic is testable without a browser. Callbacks
take and return the app's session ``state`` dict; documents live in
``state["documents"]`` (metadata only, no file contents).
"""
from __future__ import annotations

import secrets
from html import escape
from pathlib import Path
from typing import Any, Optional

from document_upload import DocumentError

from . import forms, pipeline, readiness
from .extract import DOC_TYPES, HIDDEN
from .storage import UploadRejected, default_store

TABLE_HEADERS = ["Field", "Value", "Status", "Confidence", "Found at", "Note"]
STATUS_TEXT = {"extracted": "Extracted", "uncertain": "Uncertain — check", "hidden_present": "Present (hidden)",
               "missing": "Not found", "self_reported": "Your confirmation needed", "user_entered": "Entered by you"}
READINESS_TEXT = {"present": ("Present", "✓"), "missing": ("Missing", "!"), "needs_review": ("Needs review", "?"),
                  "not_applicable": ("Not applicable", "–")}
TYPE_CHOICES = [(d.label, d.key) for d in DOC_TYPES.values()] + [("Other / not listed", "other")]


def documents(state: Optional[dict]) -> list[dict]:
    return list((state or {}).get("documents", []))


def _journey(state):
    if (state or {}).get("intent") != "journey" or not state.get("journey"):
        return None, None
    from planning.session import PlanningSession
    planning = PlanningSession()
    return planning, planning.graph(state["journey"])


def readiness_items(state):
    planning, graph = _journey(state)
    if graph is None:
        return []
    from knowledge import get_knowledge_base
    return readiness.evaluate(readiness.required_documents(graph, get_knowledge_base()), documents(state), graph)


# ------------------------------------------------------------------ rendering
def review_rows(record: Optional[dict]) -> list[list[str]]:
    if not record:
        return []
    rows = []
    for name, f in record["fields"].items():
        value = "(hidden)" if name in HIDDEN and f["status"] == "hidden_present" else (f.get("value") or "")
        where = f"page {f['page']}, line {f['line']}" if f.get("page") else "—"
        conf = f"{round(100 * f['confidence'])}%" if f.get("confidence") else "—"
        rows.append([f["label"], value, STATUS_TEXT.get(f["status"], f["status"]), conf, where, f.get("note", "")])
    return rows


def document_choices(state) -> list[tuple[str, str]]:
    return [(f"{d['display_name']} — {d['doc_label']}{' ✓' if d['confirmed'] else ' (not confirmed)'}", d["id"])
            for d in documents(state)]


def summary_html(record: Optional[dict]) -> str:
    if not record:
        return '<p class="doc-note">Upload a PDF, PNG or JPEG to check it against your journey.</p>'
    method = {"pdf_text": "Read from the PDF text layer", "ocr": "Read with local OCR", "docx": "Read from Word text",
              "txt": "Read from text", "none": "Could not be read automatically"}[record["method"]]
    warnings = "".join(f"<li>{escape(w)}</li>" for w in record["warnings"])
    state = "Confirmed by you" if record["confirmed"] else "Not confirmed — review and confirm below"
    return (f'<div class="doc-summary"><b>{escape(record["display_name"])}</b> · {escape(record["doc_label"])} '
            f'({round(100 * record["type_confidence"])}% type confidence) · {method} · <i>{state}</i>'
            + (f"<ul>{warnings}</ul>" if warnings else "") + "</div>")


def readiness_html(state) -> str:
    if (state or {}).get("intent") != "journey":
        return ('<div class="doc-readiness"><h4>Document readiness</h4><p class="doc-note">Describe a goal such as '
                '“renew my QID and health card” to see which documents your services list.</p></div>')
    items = readiness_items(state)
    if not items:
        return ('<div class="doc-readiness"><h4>Document readiness</h4><p class="doc-note">The official sources for '
                'your services do not list documents to upload.</p></div>')
    parts = ['<div class="doc-readiness"><h4>Document readiness</h4>',
             '<p class="doc-note">From published requirements (source-extracted, not reviewed). Guidance only: '
             'documents never block a task here, and “present” is not an authenticity check.</p><ul>']
    for item in items:
        label, icon = READINESS_TEXT[item.status]
        req = item.requirement
        names = escape(", ".join(req.published_names[:3]))
        ask = (' <span class="doc-ask">Please upload it in “Add a document”.</span>'
               if item.status == "missing" and not req.optional else "")
        parts.append(f'<li class="r-{item.status}"><span class="r-badge"><span aria-hidden="true">{icon}</span> {label}</span>'
                     f'<b>{escape(req.label)}</b> <span class="r-task">for {escape(req.task_title)}</span>'
                     f'<span class="r-reason">{escape(item.reason)}{ask}</span>'
                     f'<span class="r-source" dir="auto">Published as: {names}</span></li>')
    parts.append("</ul></div>")
    return "".join(parts)


# ------------------------------------------------------------------ callbacks
def on_upload(filepath: Optional[str], state: dict):
    """Returns (state, rows, doc_type, selector_choices, selected_id, summary_html, readiness_html, message)."""
    if not filepath:
        return state, [], None, document_choices(state), None, summary_html(None), readiness_html(state), ""
    try:
        record = pipeline.ingest(filepath)
    except (UploadRejected, DocumentError) as error:
        return state, [], None, document_choices(state), None, summary_html(None), readiness_html(state), str(error)
    state = {**state, "documents": documents(state) + [record]}
    return (state, review_rows(record), record["doc_type"], document_choices(state), record["id"],
            summary_html(record), readiness_html(state), "Extracted. Review the details, correct anything wrong, then confirm.")


def on_select(doc_id: Optional[str], state: dict):
    record = next((d for d in documents(state) if d["id"] == doc_id), None)
    return review_rows(record), (record["doc_type"] if record else None), summary_html(record)


def on_confirm(state: dict, doc_id: Optional[str], doc_type: Optional[str], rows):
    """Returns (state, rows, selector_choices, summary_html, readiness_html, message, notes)."""
    docs = documents(state)
    record = next((d for d in docs if d["id"] == doc_id), None)
    if not record:
        return state, [], document_choices(state), summary_html(None), readiness_html(state), "Choose a document first.", []
    edits = {}
    rows = rows.values.tolist() if hasattr(rows, "values") else (rows or [])
    names = list(record["fields"])
    if doc_type and doc_type != record["doc_type"]:
        record = pipeline.change_type(record, doc_type)
        names = list(record["fields"])
        rows = []           # field set changed: the user reviews again
    for name, row in zip(names, rows):
        if len(row) > 1 and row[1] != "(hidden)":
            edits[name] = row[1]
    try:
        confirmed = pipeline.confirm(record, edits)
    except pipeline.ReviewError as error:
        return state, review_rows(record), document_choices(state), summary_html(record), readiness_html(state), str(error), []
    docs = [confirmed if d["id"] == doc_id else d for d in docs]
    state = {**state, "documents": docs}
    notes = sync_facts(state)
    return (state, review_rows(confirmed), document_choices(state), summary_html(confirmed), readiness_html(state),
            "Confirmed. Only these confirmed details are used in your plan.", notes)


def on_delete(state: dict, doc_id: Optional[str]):
    """Returns (state, rows, selector_choices, summary_html, readiness_html, message, notes)."""
    if not doc_id:
        return state, [], document_choices(state), summary_html(None), readiness_html(state), "Choose a document first.", []
    state = {**state, "documents": pipeline.delete(documents(state), doc_id)}
    notes = sync_facts(state)
    return state, [], document_choices(state), summary_html(None), readiness_html(state), "Document deleted from the server.", notes


def sync_facts(state: dict) -> list[str]:
    planning, _ = _journey(state)
    if planning is None:
        return []
    return readiness.sync_document_facts(state["journey"], documents(state), planning.planner.provider)


def form_services(state) -> list[tuple[str, str]]:
    _, graph = _journey(state)
    return [(n.task.title, n.id) for n in graph.nodes if n.task] if graph else []


def build_preview(state, service_id: Optional[str]) -> Optional[forms.FormPreview]:
    _, graph = _journey(state)
    node = next((n for n in graph.nodes if n.id == service_id), None) if graph else None
    if node is None:
        return None
    items = readiness_items(state)
    schema = forms.schema_for_service(node.id, node.task.title, items)
    return forms.prefill(schema, documents(state), items, node.service.service_url if node.service else None)


def on_form_preview(state, service_id):
    preview = build_preview(state, service_id)
    if preview is None:
        return '<p class="doc-note">Choose a service from your journey.</p>'
    return forms.render_preview_html(preview)


def on_form_download(state, service_id, reviewed: bool) -> tuple[Optional[str], str]:
    preview = build_preview(state, service_id)
    if preview is None:
        return None, "Choose a service from your journey."
    try:
        html = forms.export_html(preview, bool(reviewed))
    except ValueError as error:
        return None, str(error)
    store = default_store()
    store.cleanup_stale()
    path = Path(store.root) / f"preparation-sheet-{secrets.token_hex(8)}.html"
    path.write_text(html, encoding="utf-8")
    return str(path), "Your mock preparation sheet is ready to download. It is not an official form."


def clear_documents(state: Optional[dict]) -> None:
    pipeline.delete_all(documents(state))
