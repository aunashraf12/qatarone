"""Upload -> parse -> extract -> review -> confirm, as plain functions over JSON-safe records.

A document record (kept in the Gradio session state, never logged)::

    {"id", "kind", "display_name", "doc_type", "doc_label", "type_confidence", "method",
     "readable", "fields": {name: FieldValue dict}, "warnings": [...], "confirmed": bool}

Only ``confirm`` can make a document count: unconfirmed extractions never change the
user's trusted context.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Optional

from document_upload import DocumentError

from .extract import DOC_TYPES, FIELD_LABELS, HIDDEN, OTHER, SELF_REPORTED, FieldValue, analyze, extract_fields, parse_date
from .parse import parse_document
from .storage import DocumentStore, UploadRejected, default_store
from .vision import VisionProvider, default_vision_provider


class ReviewError(ValueError):
    """A user correction that cannot be accepted (safe to display)."""


def ingest(filepath: str, store: Optional[DocumentStore] = None, provider: Optional[VisionProvider] = None,
           consent_remote: bool = False, today: Optional[date] = None) -> dict[str, Any]:
    store = store or default_store()
    try:
        stored = store.save_file(filepath)
    except OSError:
        raise UploadRejected("The file could not be read.") from None
    try:
        parsed = parse_document(stored, store.read(stored.doc_id, stored.kind),
                                provider or default_vision_provider(), consent_remote)
    except DocumentError:
        store.delete(stored.doc_id)
        raise
    extraction = analyze(parsed, today)
    return {
        "id": stored.doc_id, "kind": stored.kind, "display_name": stored.display_name,
        "doc_type": extraction.doc_type, "doc_label": extraction.doc_label,
        "type_confidence": extraction.type_confidence, "method": parsed.method, "readable": parsed.readable,
        "fields": {k: v.to_dict() for k, v in extraction.fields.items()},
        "warnings": extraction.warnings, "confirmed": False,
    }


def _normalise(name: str, value: str) -> str:
    value = (value or "").strip()
    if name in SELF_REPORTED:
        lowered = value.lower()
        if lowered in ("yes", "y", "true", "نعم"):
            return "yes"
        if lowered in ("no", "n", "false", "لا"):
            return "no"
        raise ReviewError(f"{FIELD_LABELS[name]}: answer yes or no.")
    if name.endswith("date") or name == "date_of_birth":
        iso, _ = parse_date(value)
        if not iso:
            raise ReviewError(f"{FIELD_LABELS.get(name, name)}: use a date like 31/12/2027 or 2027-12-31.")
        return iso
    if len(value) > 120:
        raise ReviewError(f"{FIELD_LABELS.get(name, name)} is too long.")
    return value


def change_type(record: dict[str, Any], doc_type: str) -> dict[str, Any]:
    """User corrects the document type: field set follows the new type, values are kept where shared."""
    if doc_type == record["doc_type"]:
        return record
    target = DOC_TYPES.get(doc_type, OTHER)
    old = record["fields"]
    fields = {}
    for name in target.fields:
        fields[name] = old.get(name) or FieldValue(name, FIELD_LABELS.get(name, name),
                                                  status="self_reported" if name in SELF_REPORTED else "missing").to_dict()
    return {**record, "doc_type": target.key, "doc_label": target.label, "type_confidence": 1.0,
            "fields": fields, "confirmed": False}


def confirm(record: dict[str, Any], edits: dict[str, str], doc_type: Optional[str] = None) -> dict[str, Any]:
    """Accept the user's reviewed values. Hidden numbers can't be edited; blank keeps the value."""
    if doc_type:
        record = change_type(record, doc_type)
    if record["doc_type"] == "other":
        raise ReviewError("Choose the document type before confirming.")
    fields = {k: dict(v) for k, v in record["fields"].items()}
    for name, raw in (edits or {}).items():
        if name not in fields or name in HIDDEN:
            continue
        if raw is None or str(raw).strip() in ("", "—"):
            if name in SELF_REPORTED:
                fields[name].update(value=None, status="self_reported")
            continue
        value = _normalise(name, str(raw))
        if value != fields[name].get("value"):
            fields[name].update(value=value, status="user_entered", confidence=1.0,
                                note="Entered or corrected by you.")
        elif fields[name]["status"] == "uncertain":
            fields[name].update(status="user_entered", confidence=1.0, note="Checked by you.")
    return {**record, "fields": fields, "confirmed": True}


def unconfirm(record: dict[str, Any]) -> dict[str, Any]:
    return {**record, "confirmed": False}


def delete(documents: list[dict[str, Any]], doc_id: str, store: Optional[DocumentStore] = None) -> list[dict[str, Any]]:
    (store or default_store()).delete(doc_id)
    return [d for d in documents if d["id"] != doc_id]


def delete_all(documents: list[dict[str, Any]], store: Optional[DocumentStore] = None) -> None:
    for doc in documents or []:
        (store or default_store()).delete(doc["id"])
