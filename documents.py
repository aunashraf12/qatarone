"""Document pipeline: upload -> parse -> classify -> extract -> validate -> (user confirms) -> profile + facts.

Everything runs locally; document text is never sent to the language model. Extraction is rule-based over
"Label: value" lines (English and Arabic labels), which is exactly what the synthetic samples in
``data/samples`` contain. Each field carries provenance (file + line), a confidence and any validation flag.
Nothing is filled in when the document does not say it, and nothing reaches the session profile until the
user confirms the review table.

Supported inputs: .txt .md .csv .json, and .pdf with a text layer (via ``pypdf`` when installed). Scanned
images have no text layer and there is no OCR engine here, so they are accepted but flagged for manual entry.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from facts import DOC_TYPES, fact_id
from matching import normalize

MAX_BYTES = 5_000_000
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json", ".text"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic"}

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


def read_text(path: str | Path) -> tuple[str, Optional[str]]:
    """Return ``(text, problem)``. ``problem`` explains why nothing could be read."""
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if path.stat().st_size > MAX_BYTES:
            return "", "The file is larger than 5 MB."
        if suffix in TEXT_SUFFIXES:
            raw = path.read_bytes()
            for encoding in ("utf-8-sig", "utf-16", "cp1256", "latin-1"):
                try:
                    text = raw.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if suffix == ".json":
                try:
                    data = json.loads(text)
                    if isinstance(data, dict):
                        text = "\n".join(f"{k}: {v}" for k, v in data.items() if isinstance(v, (str, int, float)))
                except ValueError:
                    pass
            return text, None
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                return "", "PDF reading needs the optional 'pypdf' package."
            text = "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages[:10])
            return (text, None) if text.strip() else ("", "This PDF has no text layer (it looks like a scan).")
        if suffix in IMAGE_SUFFIXES:
            return "", "Images need OCR, which this prototype does not include."
        return "", f"Files of type '{suffix or 'unknown'}' are not supported."
    except Exception as exc:                     # unreadable/corrupt file: report, never crash the UI
        return "", f"The file could not be read ({type(exc).__name__})."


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
    if not value:
        return value, 0.0, "Empty."
    return re.sub(r"\s+", " ", value), 0.85, None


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
                found[field] = {"field": field, "label": FIELDS[field][0], "value": clean, "confidence": confidence,
                                "flag": flag, "source": f"{filename}, line {number}", "snippet": line[:120]}
                break
    if "qid_number" in schema["fields"] and "qid_number" not in found:
        m = re.search(r"(?<!\d)(\d{11})(?!\d)", text)       # unlabeled 11-digit number: plausible, low confidence
        if m:
            found["qid_number"] = {"field": "qid_number", "label": FIELDS["qid_number"][0], "value": m[1], "confidence": 0.5,
                                   "flag": "Found without a label; please confirm it is the QID number.",
                                   "source": f"{filename}, unlabeled", "snippet": ""}
    out = []
    for field in schema["fields"]:
        out.append(found.get(field) or {"field": field, "label": FIELDS[field][0], "value": "", "confidence": 0.0,
                                        "flag": "Not found in the document. Type it in if you know it.",
                                        "source": f"{filename}, not found", "snippet": ""})
    return out


def ingest(path: str | Path, today: Optional[date] = None, original_name: Optional[str] = None) -> dict:
    """Parse one uploaded file into a document record awaiting user confirmation."""
    path = Path(path)
    name = original_name or path.name
    text, problem = read_text(path)
    doc: dict[str, Any] = {"id": "doc_" + uuid.uuid4().hex[:8], "filename": name, "type": None, "type_label": "Unrecognised document",
                           "status": "needs_review", "problem": problem, "fields": [], "uploaded_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")}
    if problem:
        doc["status"] = "unreadable"
        guess = classify("", name)
        if guess:                                   # let the user type the fields in for a known type
            doc.update(type=guess, type_label=DOC_TYPES[guess]["label"],
                       fields=[{"field": f, "label": FIELDS[f][0], "value": "", "confidence": 0.0,
                                "flag": "Could not be read automatically. Type it in.", "source": f"{name}, manual", "snippet": ""}
                               for f in SCHEMAS[guess]["fields"]])
        return doc
    doc_type = classify(text, name)
    if not doc_type:
        doc.update(status="unrecognised", problem="I could not tell what kind of document this is.")
        return doc
    doc.update(type=doc_type, type_label=DOC_TYPES[doc_type]["label"], fields=extract(text, doc_type, name, today))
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
    for f in doc.get("fields", []):
        if not f["value"] or (f["flag"] and "Could not read" in f["flag"]):
            continue
        profile[f["field"]] = {"value": f["value"], "source": f"{doc['type_label']} ({doc['filename']})", "doc_id": doc["id"],
                               "confirmed": True}
    doc["status"] = "confirmed"
    schema = SCHEMAS.get(doc.get("type") or "", {})
    state_name = DOC_TYPES.get(doc.get("type") or "", {}).get("state")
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
    if field in ("qid_number", "passport_number", "health_card_number", "license_number", "insurance_policy_number") and len(str(value)) > 4:
        return "•" * (len(str(value)) - 4) + str(value)[-4:]
    return str(value)
