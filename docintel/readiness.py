"""Match uploaded documents against the document requirements of the current journey.

Requirements come from the knowledge base (``kind == document``) for each task in the
engine graph, grouped by document type so "QID", "QID copy" and their Arabic names count
once. All KB document requirements are currently *source-extracted, not reviewed*: they
are shown as published guidance and never made mandatory here — task statuses stay with
the journey engine.

Statuses: ``present`` (a confirmed, readable, unexpired matching document), ``missing``,
``needs_review`` (unconfirmed, unreadable, incomplete, expired, or not automatically
checkable) and ``not_applicable`` (the task does not apply or is already completed).
``present`` means the user supplied a matching document; it is not proof of authenticity.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Optional

from .extract import DOC_TYPES, OTHER, DocType

SKIP_NAMES = re.compile(r"no documents required|لا توجد مستندات مطلوبة", re.I)
OPTIONAL_NAMES = re.compile(r"other attachments|مرفقات اخرى|\(optional\)|اختياري", re.I)
FACT_TO_TYPE = {d.fact: d for d in DOC_TYPES.values() if d.fact}


@dataclass
class RequiredDocument:
    task_id: str
    task_title: str
    doc_type: str
    label: str
    published_names: list[str]
    necessity: str
    condition: Optional[str]
    verification_status: str
    optional: bool = False


@dataclass
class ReadinessItem:
    requirement: RequiredDocument
    status: str
    reason: str
    document_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_requirement(req: dict) -> DocType:
    state = req.get("state_node") or ""
    fact = "kb." + state.removeprefix("state:") if state else None
    if fact in FACT_TO_TYPE:
        return FACT_TO_TYPE[fact]
    text = " ".join(filter(None, [req.get("document_name"), req.get("text_en"), req.get("text_ar")]))
    for doc in DOC_TYPES.values():
        if any(re.search(p, text, re.I) for p in doc.patterns):
            return doc
    if re.search(r"\bphoto(graph)?\b|صورة شخصية", text, re.I):
        return DOC_TYPES["personal_photo"]
    return OTHER


def required_documents(graph, kb) -> list[RequiredDocument]:
    out: dict[tuple[str, str], RequiredDocument] = {}
    for node in graph.nodes if graph else []:
        title = node.task.title if node.task else node.id
        for req in kb.get_requirements(node.id):
            if req["kind"] != "document":
                continue
            name = (req.get("document_name") or req.get("text_en") or "").strip()
            if not name or SKIP_NAMES.search(name):
                continue
            doc = classify_requirement(req)
            key = (node.id, doc.key if doc is not OTHER else "other:" + name.lower())
            if key in out:
                if name not in out[key].published_names:
                    out[key].published_names.append(name)
                continue
            out[key] = RequiredDocument(
                task_id=node.id, task_title=title, doc_type=doc.key, label=doc.label if doc is not OTHER else name,
                published_names=[name], necessity=req.get("necessity", "unknown"), condition=req.get("condition"),
                verification_status=req.get("verification_status", "unknown"),
                optional=bool(OPTIONAL_NAMES.search(name)) or req.get("necessity") == "optional")
    return list(out.values())


def _expiry(doc: dict) -> Optional[str]:
    for name in ("expiry_date", "registration_expiry_date", "end_date"):
        value = doc["fields"].get(name, {}).get("value")
        if value:
            return value
    return None


def evaluate(required: list[RequiredDocument], documents: list[dict], graph, today: Optional[date] = None) -> list[ReadinessItem]:
    today = today or date.today()
    statuses = {n.id: n.status.value for n in graph.nodes} if graph else {}
    items = []
    for req in required:
        if statuses.get(req.task_id) in ("not_applicable", "completed"):
            items.append(ReadinessItem(req, "not_applicable", "This task is not applicable or already completed."))
            continue
        if req.doc_type.startswith("other") or req.doc_type == "other":
            items.append(ReadinessItem(req, "needs_review", "This requirement cannot be checked automatically; "
                                                            "confirm it with the agency."))
            continue
        matching = [d for d in documents if d["doc_type"] == req.doc_type]
        if not matching:
            reason = "Optional attachment." if req.optional else "No matching document uploaded yet."
            items.append(ReadinessItem(req, "missing", reason))
            continue
        ids = [d["id"] for d in matching]
        confirmed = [d for d in matching if d["confirmed"]]
        if not confirmed:
            items.append(ReadinessItem(req, "needs_review", "Uploaded but not confirmed. Review the extracted details.", ids))
            continue
        doc = confirmed[-1]
        doc_type = DOC_TYPES[req.doc_type]
        missing = [f["label"] for name, f in doc["fields"].items()
                   if name in ("expiry_date", "registration_expiry_date") and not f.get("value")]
        expiry = _expiry(doc)
        if doc_type.expires and missing:
            items.append(ReadinessItem(req, "needs_review", "Expiry date missing: " + ", ".join(missing) + ".", ids))
        elif doc_type.expires and expiry and date.fromisoformat(expiry) < today:
            items.append(ReadinessItem(req, "needs_review", f"This document expired on {expiry}.", ids))
        else:
            items.append(ReadinessItem(req, "present", "Confirmed by you. Not an official authenticity check.", ids))
    return items


def implied_facts(documents: list[dict], today: Optional[date] = None) -> dict[str, bool]:
    """Facts established only by documents the user confirmed."""
    today = today or date.today()
    facts: dict[str, bool] = {}
    for doc in documents:
        doc_type = DOC_TYPES.get(doc["doc_type"])
        if not doc["confirmed"] or not doc_type or not doc_type.fact:
            continue
        if doc_type.expires:
            expiry = _expiry(doc)
            if not expiry:
                continue                      # unknown validity: never assume
            facts[doc_type.fact] = date.fromisoformat(expiry) >= today
        else:
            facts[doc_type.fact] = True
    return facts


def sync_document_facts(session: dict[str, Any], documents: list[dict], provider, today: Optional[date] = None) -> list[str]:
    """Apply facts from confirmed documents to the planning session; withdraw stale ones.

    Returns human-readable notes about what changed. Facts the user later answers directly are
    kept unless the documents change again.
    """
    implied = {k: v for k, v in implied_facts(documents, today).items() if provider.get_fact_definition(k)}
    previous = session.setdefault("doc_facts", {})

    def label(fact: str) -> str:
        definition = provider.get_fact_definition(fact)
        text = definition.question if definition else fact
        return text.removeprefix("Please confirm: ").rstrip("?")

    notes = []
    for fact, value in previous.items():
        if fact not in implied and session["facts"].get(fact) == value:
            session["facts"].pop(fact, None)
            notes.append(f"“{label(fact)}” is unknown again because its document was deleted or unconfirmed.")
    for fact, value in implied.items():
        if previous.get(fact) != value:
            session["facts"][fact] = value
            session.setdefault("history", []).append({"fact": fact, "value": value, "source": "document"})
            notes.append(f"From your confirmed document: “{label(fact)}” — {'yes' if value else 'no (it has expired)'}.")
    session["doc_facts"] = implied
    return notes
