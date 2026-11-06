"""Schema-driven form assistance (mock preparation sheets, never official forms).

No verified official form-field definitions exist in the knowledge base, so every schema
here is a *QatarOne preparation sheet*: its fields are the service's published document
requirements plus the KB's readiness fields. Each schema says ``official=False`` and every
export carries a "not an official government form" banner.

Prefill uses only confirmed values. Identity, account and salary numbers are never
prefilled; the user enters them on the official channel. Unconfirmed and missing fields are
highlighted, and export requires an explicit "I reviewed this" confirmation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html import escape
from typing import Any, Optional

from .extract import DOC_TYPES, FIELD_LABELS, HIDDEN, SELF_REPORTED
from .readiness import ReadinessItem

DISCLAIMER = ("QatarOne preparation sheet — MOCK, NOT AN OFFICIAL GOVERNMENT FORM. It summarises what you "
              "have confirmed so far. Submit applications only through the official service channel.")


@dataclass
class FormField:
    key: str
    label: str
    source: str               # "doc:<type>.<field>", "readiness:<type>" or "user"
    required: bool = True
    sensitive: bool = False


@dataclass
class FormSchema:
    schema_id: str
    service_id: str
    title: str
    official: bool = False
    fields: list[FormField] = field(default_factory=list)


@dataclass
class FilledField:
    key: str
    label: str
    value: Optional[str]
    state: str                # prefilled | needs_confirmation | missing | enter_on_portal | not_required
    note: str = ""


@dataclass
class FormPreview:
    schema: FormSchema
    fields: list[FilledField]
    service_url: Optional[str] = None

    @property
    def missing(self) -> list[FilledField]:
        return [f for f in self.fields if f.state in ("missing", "needs_confirmation")]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def schema_for_service(service_id: str, title: str, readiness: list[ReadinessItem]) -> FormSchema:
    schema = FormSchema(schema_id=f"prep:{service_id}", service_id=service_id, title=title)
    schema.fields.append(FormField("applicant_name", "Applicant name", "doc:any.holder_name"))
    seen = set()
    for item in readiness:
        req = item.requirement
        if req.task_id != service_id or req.doc_type in seen:
            continue
        seen.add(req.doc_type)
        schema.fields.append(FormField(f"{req.doc_type}.provided", f"{req.label} provided",
                                       f"readiness:{req.doc_type}", required=not req.optional))
        doc_type = DOC_TYPES.get(req.doc_type)
        for name in (doc_type.fields if doc_type else ()):
            if name == "holder_name":
                continue
            schema.fields.append(FormField(f"{req.doc_type}.{name}", f"{req.label}: {FIELD_LABELS.get(name, name)}",
                                           f"doc:{req.doc_type}.{name}", required=name not in SELF_REPORTED,
                                           sensitive=name in HIDDEN))
    return schema


def _confirmed(documents: list[dict], doc_type: str) -> Optional[dict]:
    matches = [d for d in documents if d["confirmed"] and (doc_type == "any" or d["doc_type"] == doc_type)]
    if doc_type == "any":
        matches.sort(key=lambda d: (d["doc_type"] != "qid", d["doc_type"] != "passport"))
        return matches[0] if matches else None
    return matches[-1] if matches else None


def prefill(schema: FormSchema, documents: list[dict], readiness: list[ReadinessItem],
            service_url: Optional[str] = None) -> FormPreview:
    by_type = {i.requirement.doc_type: i for i in readiness if i.requirement.task_id == schema.service_id}
    filled = []
    for f in schema.fields:
        kind, _, ref = f.source.partition(":")
        if f.sensitive:
            filled.append(FilledField(f.key, f.label, None, "enter_on_portal",
                                      "Never prefilled. Enter it yourself on the official channel."))
            continue
        if kind == "readiness":
            item = by_type.get(ref)
            status = item.status if item else "missing"
            state = {"present": "prefilled", "needs_review": "needs_confirmation"}.get(status, "missing")
            if not f.required and state == "missing":
                state = "not_required"
            filled.append(FilledField(f.key, f.label, "Yes (confirmed by you)" if status == "present" else None, state,
                                      item.reason if item else "No matching document."))
            continue
        doc_type, _, name = ref.partition(".")
        doc = _confirmed(documents, doc_type)
        unconfirmed = any(d["doc_type"] == doc_type or doc_type == "any" for d in documents if not d["confirmed"])
        value = doc["fields"].get(name, {}).get("value") if doc else None
        if value:
            filled.append(FilledField(f.key, f.label, value, "prefilled", "From your confirmed document."))
        elif name in SELF_REPORTED and doc:
            filled.append(FilledField(f.key, f.label, None, "needs_confirmation",
                                      "Confirm this yourself; it cannot be read from the document."))
        elif unconfirmed:
            filled.append(FilledField(f.key, f.label, None, "needs_confirmation", "Confirm the uploaded document first."))
        else:
            filled.append(FilledField(f.key, f.label, None, "missing" if f.required else "not_required", ""))
    return FormPreview(schema, filled, service_url)


STATE_LABELS = {"prefilled": "Prefilled", "needs_confirmation": "Needs your confirmation", "missing": "Missing",
                "enter_on_portal": "Enter on official portal", "not_required": "Optional"}


def render_preview_html(preview: FormPreview) -> str:
    rows = "".join(
        f'<tr class="f-{f.state}"><th scope="row">{escape(f.label)}</th><td>{escape(f.value or "—")}</td>'
        f'<td><span class="f-state">{STATE_LABELS[f.state]}</span>{(" " + escape(f.note)) if f.note else ""}</td></tr>'
        for f in preview.fields)
    missing = len(preview.missing)
    return (f'<div class="form-preview"><p class="form-banner">{escape(DISCLAIMER)}</p>'
            f'<h4>{escape(preview.schema.title)}</h4>'
            f'<p class="form-summary">{missing} field(s) need your attention before this sheet is complete.</p>'
            f'<table><thead><tr><th>Field</th><th>Value</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table></div>')


def export_html(preview: FormPreview, reviewed: bool) -> str:
    if not reviewed:
        raise ValueError("Review the preview and tick the confirmation before downloading.")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    link = (f'<p>Official service: <a href="{escape(preview.service_url, quote=True)}">{escape(preview.service_url)}</a></p>'
            if preview.service_url and preview.service_url.startswith("https://") else "")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>QatarOne preparation sheet (mock)</title>"
            "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:760px;margin:32px auto;color:#30282b}"
            ".form-banner{background:#861b3e;color:#fff;padding:12px 16px;border-radius:6px;font-weight:600}"
            "table{border-collapse:collapse;width:100%}th,td{border:1px solid #e7dfd8;padding:8px;text-align:left;font-size:14px}"
            ".f-missing td,.f-needs_confirmation td{background:#fdf3ec}.f-state{font-weight:600}</style></head><body>"
            + render_preview_html(preview) + link
            + f"<p><small>Generated {generated}. Contains only details you confirmed; ID numbers are intentionally excluded.</small></p>"
            "</body></html>")
