"""Document pipeline: upload -> read (``ocr``) -> classify -> extract (``extraction`` + label rules) -> review -> profile.

Reading is delegated to ``ocr.read_document`` (text layer, local OCR, or the cloud reader only with explicit
consent). Typed fields come from two deterministic passes: ``extraction.extract_fields`` (canonical fields with
page, snippet and confidence) and the label rules below (document-type specific fields such as the expiry
date that decides validity). Each field keeps its provenance, a confidence and any validation flag. Nothing is
filled in when the document does not say it, and nothing reaches the session profile until the user confirms
the review table. Document text and identifiers are never logged.
"""
from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from facts import DOC_TYPES, fact_id
from matching import normalize

log = logging.getLogger("qatarone.documents")

MAX_BYTES = 15 * 1024 * 1024
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | IMAGE_SUFFIXES | {".pdf"}
#: canonical extraction field -> document-type specific field (``None`` = the schema's expiry field)
CANONICAL_TO_FIELD = {"expiry_date": None, "licence_number": "license_number", "policy_number": "insurance_policy_number"}
MASKED_KINDS = ("qid", "phone")
#: who-you-are fields come only from identity documents; a bill or lease in another name never overwrites them
IDENTITY_FIELDS = {"full_name", "qid_number", "qid_expiry", "date_of_birth", "nationality"}
IDENTITY_DOCS = {"qid_card", "passport", "driving_license", "health_card"}
NOT_FOUND = "Not found in the document. Type it in if you know it."
LOW_CONFIDENCE = "Read with low confidence; please check it."

#: profile field -> (label, kind, label synonyms on normalized text)
FIELDS: dict[str, tuple[str, str, str]] = {
    "full_name": ("Full name", "name", r"full name|name|holder|owner( name)?|tenant( name)?|insured( name)?|الاسم( الكامل)?|اسم (المالك|المستاجر|حامل البطاقه)"),
    "qid_number": ("QID number", "qid", r"qid( no\.?| number)?|id( no\.?| number)|qatar id( number)?|رقم (البطاقه )?(الشخصيه|الهويه)|الرقم الشخصي"),
    "nationality": ("Nationality", "text", r"nationality|الجنسيه"),
    "date_of_birth": ("Date of birth", "date", r"date of birth|d\.?o\.?b\.?|birth date|تاريخ الميلاد"),
    "qid_expiry": ("QID expiry date", "date", r"expiry( date)?|expires|valid until|date of expiry|تاريخ الانتهاء|تاريخ انتهاء الصلاحيه"),
    "occupation": ("Occupation", "text", r"occupation|profession|المهنه"),
    "passport_number": ("Passport number", "passport", r"passport( no\.?| number)|رقم (ال)?جواز"),
    "passport_expiry": ("Passport expiry date", "date", r"expiry( date)?|expires|valid until|date of expiry|تاريخ الانتهاء"),
    "health_card_number": ("Health card number", "id", r"(health )?card( no\.?| number)|hc( no\.?| number)|رقم البطاقه الصحيه"),
    "health_card_expiry": ("Health card expiry date", "date", r"expiry( date)?|expires|valid until|تاريخ الانتهاء"),
    "license_number": ("Driving licence number", "id", r"licen[cs]e( no\.?| number)|رقم الرخصه"),
    "license_expiry": ("Driving licence expiry date", "date", r"expiry( date)?|expires|valid until|تاريخ الانتهاء"),
    "plate_number": ("Plate number", "id", r"plate( no\.?| number)?|رقم اللوحه"),
    "vehicle_make": ("Vehicle make", "text", r"make|manufacturer|الصانع|نوع المركبه"),
    "vehicle_model": ("Vehicle model", "text", r"model|الطراز|الموديل"),
    "registration_expiry": ("Registration expiry date", "date", r"expiry( date)?|expires|valid until|تاريخ الانتهاء"),
    "insurer": ("Insurer", "text", r"insurer|insurance company|شركه التامين"),
    "insurance_policy_number": ("Insurance policy number", "id", r"policy( no\.?| number)|رقم الوثيقه"),
    "insurance_expiry": ("Insurance expiry date", "date", r"expiry( date)?|expires|valid until|period to|تاريخ الانتهاء"),
    "landlord_name": ("Landlord", "name", r"landlord( name)?|lessor|المؤجر|الموجر"),
    "property_address": ("Property address", "text", r"(property |premises )?address|العنوان"),
    "lease_start": ("Lease start date", "date", r"(lease )?start( date)?|from|commencement|تاريخ البدايه"),
    "lease_end": ("Lease end date", "date", r"(lease )?end( date)?|to|expiry( date)?|تاريخ النهايه|تاريخ الانتهاء"),
    "building_number": ("Building number", "digits", r"building( no\.?| number)?|bldg\.?( no\.?)?|رقم المبني|مبني"),
    "zone": ("Zone", "digits", r"zone( no\.?| number)?|رقم المنطقه|منطقه"),
    "street": ("Street", "digits", r"street( no\.?| number)?|st\.? no\.?|رقم الشارع|شارع"),
    "unit_number": ("Unit number", "text", r"unit( no\.?| number)?|flat( no\.?| number)?|apartment( no\.?| number)?|villa( no\.?| number)?|رقم (الوحده|الشقه|الفيلا)"),
    "electricity_number": ("Electricity number", "digits", r"electricity( no\.?| number| account)?|kahramaa( no\.?| number| account( no\.?)?)?|account (no\.?|number)|رقم الكهرباء|رقم الحساب"),
    "mobile": ("Mobile number", "phone", r"mobile( no\.?| number| phone)?|mob\.?( no\.?)?|phone( no\.?| number)?|رقم (الجوال|الهاتف)|جوال"),
    "landline": ("Landline", "phone", r"landline( no\.?| number)?|land line|هاتف ارضي"),
    "email": ("Email", "email", r"e-?mail( address)?|البريد( الالكتروني)?"),
    "po_box": ("P.O. Box", "digits", r"p\.? ?o\.? ?box( no\.?)?|postal box|صندوق (ال)?بريد"),
    "employer_name": ("Employer name", "text", r"employer( name)?|company( name)?|sponsor( name)?|جهه العمل|اسم (الشركه|الكفيل)"),
    "establishment_number": ("Establishment number", "digits", r"establishment (no\.?|number|id)|رقم المنشاه"),
}
#: document type -> classification cues, fields in extraction order, the expiry field that decides validity
SCHEMAS: dict[str, dict[str, Any]] = {
    "qid_card": {"cues": r"residency permit|residence permit|qatar id|\bqid\b|state of qatar.*id|البطاقه الشخصيه|رخصه (ال)?اقامه",
                 "fields": ["full_name", "qid_number", "nationality", "date_of_birth", "qid_expiry", "occupation"], "expiry": "qid_expiry"},
    "passport": {"cues": r"passport|جواز (ال)?سفر", "fields": ["full_name", "passport_number", "nationality", "date_of_birth", "passport_expiry"],
                 "expiry": "passport_expiry"},
    "health_card": {"cues": r"health card|hamad medical|البطاقه الصحيه", "fields": ["full_name", "health_card_number", "qid_number", "health_card_expiry"],
                    "expiry": "health_card_expiry"},
    "driving_license": {"cues": r"driving licen[cs]e|رخصه (ال)?قياده", "fields": ["full_name", "license_number", "qid_number", "license_expiry"],
                        "expiry": "license_expiry"},
    "vehicle_registration": {"cues": r"vehicle registration|istimara|استماره", "fields": ["full_name", "plate_number", "vehicle_make", "vehicle_model", "registration_expiry"],
                             "expiry": "registration_expiry"},
    "vehicle_insurance": {"cues": r"insurance (policy|certificate)|motor insurance|وثيقه تامين", "fields": ["insurer", "insurance_policy_number", "plate_number", "insurance_expiry"],
                          "expiry": "insurance_expiry"},
    "lease_contract": {"cues": r"lease (contract|agreement)|tenancy (contract|agreement)|rental (contract|agreement)|عقد (ال)?ايجار",
                       "fields": ["full_name", "landlord_name", "property_address", "lease_start", "lease_end"], "expiry": "lease_end"},
    "utility_bill": {"cues": r"kahramaa|كهرماء|electricity (bill|number|account)|water bill|utility bill|consumption|فاتوره (ال)?(كهرباء|مياه)",
                     "fields": ["full_name", "electricity_number", "building_number", "zone", "street", "unit_number"], "expiry": None},
}
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def parse_date(text: str) -> Optional[str]:
    """Return an ISO date for the common formats on Qatar documents (day first), else None."""
    t = (text or "").strip().lower().translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    m = re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", t)
    if m:
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
    else:
        m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b", t)
        if m:
            d, mo, y = int(m[1]), int(m[2]), int(m[3])
        else:
            m = re.search(r"\b(\d{1,2})[\s-]+([a-z]{3})[a-z]*[\s,-]+(\d{4})\b", t)
            if not m or m[2] not in _MONTHS:
                return None
            d, mo, y = int(m[1]), _MONTHS[m[2]], int(m[3])
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def check_file(path: str | Path) -> Optional[str]:
    """Why a file must not even be read (unsupported type, too large, missing); None when it may."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return f"Files of type '{suffix or 'unknown'}' are not supported. Upload a PDF, PNG, JPG, WEBP or plain-text file."
    try:
        size = path.stat().st_size
    except OSError:
        return "The file could not be found. Please upload it again."
    if size > MAX_BYTES:
        return "The file is larger than 15 MB. Upload a smaller file or a photo of the document."
    return None


def read_text(path: str | Path, consent_remote: bool = False) -> tuple[str, Optional[str]]:
    """Return ``(text, problem)``. ``problem`` explains why nothing could be read."""
    import ocr
    result = ocr.read_document(path, consent_remote=consent_remote)
    return result.text, result.problem


def classify(text: str, filename: str = "") -> Optional[str]:
    norm = normalize(text[:4000] + " " + filename.replace("_", " "))
    best, best_score = None, 0
    for doc_type, schema in SCHEMAS.items():
        score = len(re.findall(schema["cues"], norm))
        if score > best_score:
            best, best_score = doc_type, score
    return best


def _validate(field: str, kind: str, value: str, today: date) -> tuple[str, float, Optional[str]]:
    value = value.strip().strip(".;,")
    if kind == "date":
        iso = parse_date(value)
        if not iso:
            return value, 0.4, "Could not read this as a date."
        if field.endswith(("expiry", "_end")) and iso < today.isoformat():
            return iso, 0.9, "This date is in the past (expired)."
        return iso, 0.95, None
    if kind == "qid":
        digits = re.sub(r"\D", "", value)
        if len(digits) != 11:
            return value, 0.5, "A QID number has 11 digits."
        return digits, 0.95, None
    if kind == "passport":
        compact = re.sub(r"[\s-]", "", value).upper()
        if not re.fullmatch(r"[A-Z0-9]{6,10}", compact):
            return value, 0.5, "This does not look like a passport number."
        return compact, 0.9, None
    if kind == "name":
        if len(value) < 3 or re.search(r"\d", value):
            return value, 0.5, "Please check the name."
        return re.sub(r"\s+", " ", value).title() if value.isupper() or value.islower() else value, 0.9, None
    if kind == "digits":
        digits = re.sub(r"\D", "", value)
        if not digits or digits != re.sub(r"[\s-]", "", value):
            return value, 0.5, "Digits only, please."
        return digits, 0.9, None
    if kind == "phone":
        compact = re.sub(r"[\s-]", "", value)
        m = re.fullmatch(r"(?:\+?974|00974)?([3567]\d{7})", compact)
        if not m:
            return value, 0.5, "A Qatar mobile number has 8 digits."
        return m[1], 0.9, None
    if kind == "email":
        if not re.fullmatch(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", value):
            return value, 0.5, "This does not look like an email address."
        return value, 0.9, None
    if not value:
        return value, 0.0, "Empty."
    return re.sub(r"\s+", " ", value), 0.85, None


def _field(field: str, value: str, confidence: float, flag: Optional[str], source: str, snippet: str, page: Optional[int] = None) -> dict:
    label, kind = FIELDS[field][0], FIELDS[field][1]
    return {"field": field, "label": label, "kind": kind, "value": value, "confidence": confidence, "flag": flag,
            "source": source, "snippet": snippet, "page": page}


def extract(text: str, doc_type: str, filename: str, today: Optional[date] = None) -> list[dict]:
    """Field records for the review table. Missing fields are returned empty and flagged, never guessed."""
    today = today or date.today()
    schema = SCHEMAS[doc_type]
    lines = [ln.strip() for ln in text.splitlines()]
    found: dict[str, dict] = {}
    for number, line in enumerate(lines, 1):
        m = re.match(r"^[\-\*•\s]*([^:：=\t]{2,48})\s*(?:[:：=]|\t)\s*(.+)$", line)
        if not m:
            continue
        label, value = normalize(m[1]).strip(), m[2]
        for field in schema["fields"]:
            if field in found:
                continue
            if re.fullmatch(r"(?:%s)" % FIELDS[field][2], label):
                clean, confidence, flag = _validate(field, FIELDS[field][1], value, today)
                found[field] = _field(field, clean, confidence, flag, f"{filename}, line {number}", line[:120])
                break
    if "qid_number" in schema["fields"] and "qid_number" not in found:
        m = re.search(r"(?<!\d)(\d{11})(?!\d)", text)       # unlabeled 11-digit number: plausible, low confidence
        if m:
            found["qid_number"] = _field("qid_number", m[1], 0.5, "Found without a label; please confirm it is the QID number.",
                                         f"{filename}, unlabeled", "")
    out = []
    for field in schema["fields"]:
        out.append(found.get(field) or _field(field, "", 0.0, NOT_FOUND, f"{filename}, not found", ""))
    return out


def _merge_extraction(doc: dict, result: Any, schema: dict, filename: str, wanted: Optional[list[str]], today: date) -> None:
    """Add what ``extraction`` found: fill schema fields the label rules missed, and keep wanted extra fields."""
    by_field = {f["field"]: f for f in doc["fields"]}
    for ef in result.fields:
        target = CANONICAL_TO_FIELD.get(ef.field, ef.field)
        if target is None:
            target = schema.get("expiry")
        if not target or target not in FIELDS or not ef.value:
            continue
        clean, confidence, flag = _validate(target, FIELDS[target][1], ef.value, today)
        if ef.status == "uncertain":
            flag = flag or LOW_CONFIDENCE
            confidence = min(confidence, round(float(ef.confidence), 2))
        source = f"{filename}, page {ef.page}" if ef.page else f"{filename}, {ef.rule}"
        existing = by_field.get(target)
        if existing is not None:
            if not existing["value"]:
                existing.update(value=clean, confidence=confidence, flag=flag, source=source, snippet=ef.snippet, page=ef.page)
            elif existing.get("page") is None and ef.page:
                existing.update(page=ef.page, snippet=existing["snippet"] or ef.snippet)
            continue
        if wanted and target in wanted:
            record = _field(target, clean, confidence, flag, source, ef.snippet, ef.page)
            doc["fields"].append(record)
            by_field[target] = record


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def _apply_line_confidence(doc: dict, result: Any) -> None:
    """OCR documents: a field is as reliable as the line it was read from, not a fixed per-kind number.

    Free-text kinds (nationality, unit number, ...) take the OCR line confidence; validated kinds (digits, dates,
    QID) keep their format score but never exceed the line's confidence."""
    lines = [(_compact(l.text), float(l.confidence)) for l in getattr(result, "lines", []) or [] if l.text]
    for f in doc["fields"]:
        key = _compact(f.get("snippet") or "")
        if not f["value"] or not key:
            continue
        match = next((c for t, c in lines if key in t or t in key), None)
        if match is None:
            continue
        line_conf = round(match, 2)
        f["confidence"] = line_conf if f.get("kind") in ("text", "name") else min(f["confidence"], line_conf)


def _use_model() -> bool:
    """Document text goes to the language model only when the operator switches it on explicitly."""
    return os.getenv("QATARONE_DOC_MODEL", "0") == "1"


def ingest(path: str | Path, today: Optional[date] = None, original_name: Optional[str] = None, *,
           wanted: Optional[list[str]] = None, consent_remote: bool = False) -> dict:
    """Read one uploaded file into a document record awaiting user confirmation.

    ``wanted`` lists the field ids of the active official form: canonical fields outside the document type's own
    schema (e.g. the zone on a Kahramaa bill) are kept only when a form needs them. ``consent_remote`` allows the
    cloud OCR provider (``ocr.read_document``); it is off unless the user ticked the consent box.
    """
    import ocr
    path = Path(path)
    name = original_name or path.name
    today = today or date.today()
    doc: dict[str, Any] = {"id": "doc_" + uuid.uuid4().hex[:8], "filename": name, "type": None, "type_label": "Unrecognised document",
                           "status": "needs_review", "problem": None, "fields": [], "uploaded_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "read_by": "none", "confidence": 0.0, "notes": []}
    problem = check_file(path)
    result = None
    if problem is None:
        result = ocr.read_document(path, consent_remote=consent_remote)
        problem = result.problem
        doc.update(read_by=result.provider if result.method != "text_layer" else "text_layer",
                   confidence=round(float(result.confidence or 0.0), 2), notes=list(result.notes or []))
    if problem:
        doc.update(status="unreadable", problem=problem)
        guess = classify("", name)
        if guess:                                   # let the user type the fields in for a known type
            doc.update(type=guess, type_label=DOC_TYPES[guess]["label"],
                       fields=[_field(f, "", 0.0, "Could not be read automatically. Type it in.", f"{name}, manual", "")
                               for f in SCHEMAS[guess]["fields"]])
        return doc
    text = result.text
    doc_type = classify(text, name)
    import extraction
    try:
        extracted = extraction.extract_fields(result, doc_type_hint=doc_type, wanted=None, use_model=_use_model(), today=today)
    except Exception as exc:                        # extraction must never take the upload down with it
        log.warning("extraction_failed reason=%s", type(exc).__name__)
        extracted = None
    if not doc_type and extracted is not None and extracted.doc_type not in (None, "unknown") and extracted.type_confidence >= 0.6:
        doc_type = extracted.doc_type
    if not doc_type:
        doc.update(status="unrecognised", problem="I could not tell what kind of document this is.")
        return doc
    doc.update(type=doc_type, type_label=DOC_TYPES[doc_type]["label"], fields=extract(text, doc_type, name, today))
    if extracted is not None:
        _merge_extraction(doc, extracted, SCHEMAS[doc_type], name, wanted, today)
        doc["notes"] = list(dict.fromkeys(doc["notes"] + [n for n in extracted.notes if "need a check" not in n]))
    if result.method != "text_layer":
        _apply_line_confidence(doc, result)
        for f in doc["fields"]:
            if f["value"] and not f["flag"] and f["confidence"] < 0.9:
                f["flag"] = LOW_CONFIDENCE
    log.info("document_ingested type=%s status=%s read_by=%s fields=%s", doc_type, doc["status"], doc["read_by"], len(doc["fields"]))
    return doc


def review_rows(doc: dict) -> list[list[str]]:
    """Rows for the editable review table: field, value, confidence, note, where it came from."""
    rows = []
    for f in doc.get("fields", []):
        confidence = "" if not f["value"] else ("High" if f["confidence"] >= 0.85 else "Medium" if f["confidence"] >= 0.6 else "Low")
        rows.append([f["label"], f["value"], confidence, f["flag"] or "", f["source"]])
    return rows


def apply_edits(doc: dict, rows: list[list[Any]], today: Optional[date] = None) -> None:
    """Merge the user's edits from the review table and re-validate edited values."""
    today = today or date.today()
    by_label = {str(r[0]).strip(): ("" if r[1] is None else str(r[1]).strip()) for r in rows or [] if r and len(r) >= 2}
    for f in doc.get("fields", []):
        new = by_label.get(f["label"])
        if new is None or new == str(f["value"]):
            continue
        if not new:
            f.update(value="", confidence=0.0, flag="Left blank.", source=f"{doc['filename']}, cleared by you")
            continue
        clean, _, flag = _validate(f["field"], FIELDS[f["field"]][1], new, today)
        f.update(value=clean, confidence=1.0 if not flag else 0.6, flag=flag, source=f"{doc['filename']}, typed by you")


def confirm(state: dict, doc: dict, today: Optional[date] = None) -> list[str]:
    """User-confirmed fields enter the profile; validity facts are derived from the confirmed expiry date."""
    today = today or date.today()
    notes: list[str] = []
    profile = state.setdefault("profile", {})
    identity_doc = doc.get("type") in IDENTITY_DOCS
    for f in doc.get("fields", []):
        if not f["value"] or (f["flag"] and "Could not read" in f["flag"]):
            continue
        source = f"{doc['type_label']} ({doc['filename']})"
        current = profile.get(f["field"])
        if f["field"] in IDENTITY_FIELDS and not identity_doc and current and current.get("confirmed") and current.get("value"):
            # e.g. a Kahramaa bill in another name: keep the identity document's value, remember the other one as a
            # conflict for the form to raise once (unless it simply agrees)
            if current["value"] != f["value"]:
                current["alt"] = {"value": f["value"], "source": source}
            continue
        profile[f["field"]] = {"value": f["value"], "source": source, "doc_id": doc["id"],
                               "confirmed": True, "flag": f["flag"] or None}
    doc["status"] = "confirmed"
    schema = SCHEMAS.get(doc.get("type") or "", {})
    state_name = DOC_TYPES.get(doc.get("type") or "", {}).get("state")
    if not schema.get("expiry"):
        return notes
    expiry = next((f["value"] for f in doc.get("fields", []) if f["field"] == schema.get("expiry")), "")
    if state_name and expiry and parse_date(expiry):
        valid = parse_date(expiry) >= today.isoformat()
        fact = fact_id(state_name)
        previous = state.setdefault("facts", {}).get(fact)
        state["facts"][fact] = valid
        state.setdefault("fact_sources", {})[fact] = f"document:{doc['id']}"
        if doc["type"] == "qid_card":
            state["facts"]["kb.has_valid_residence_permit"] = valid
            state["fact_sources"]["kb.has_valid_residence_permit"] = f"document:{doc['id']}"
        label = DOC_TYPES[doc["type"]]["label"]
        notes.append(f"Your {label} is valid until {expiry}." if valid else f"Your {label} expired on {expiry}.")
        if previous is not None and previous != valid:
            notes.append("That differs from what you told me earlier, so I updated the plan to match the document.")
    elif state_name:
        notes.append(f"I could not read an expiry date on the {DOC_TYPES[doc['type']]['label']}, so I have not assumed it is valid.")
    return notes


def confirmed_types(state: dict) -> set[str]:
    return {d["type"] for d in state.get("documents", []) if d.get("status") == "confirmed" and d.get("type")}


def mask(field: str, value: str) -> str:
    """Hide most of an identifier for chat/report display."""
    if field in ("qid_number", "passport_number", "health_card_number", "license_number", "insurance_policy_number", "mobile", "landline") and len(str(value)) > 4:
        return "•" * (len(str(value)) - 4) + str(value)[-4:]
    return str(value)


def mask_stored(value: str) -> str:
    """``XXXXXXX1234``: the form kept in SQLite for QID and phone values of confirmed documents."""
    value = "" if value is None else str(value)
    return "X" * (len(value) - 4) + value[-4:] if len(value) > 4 else value


def field_kind(field: str) -> str:
    return FIELDS.get(field, ("", "text", ""))[1]
