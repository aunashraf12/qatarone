"""Typed fields with evidence: OCR text -> canonical fields (docs/DOCUMENT_PIPELINE.md, section 2).

Deterministic rules run first and decide everything that can be decided without a model:

* ``label``  - "Label: value" and "Label value" on one OCR line, English and Arabic label synonyms per
               canonical field, tolerant of OCR that drops spaces ("IDNo:28412345678 Expiry30/09/2027");
* ``regex``  - unambiguous unlabelled patterns (an 11-digit QID, a +974 mobile, an e-mail address);
* ``model``  - optional, only for *interpretation* (which number is the building, which name is the holder)
               on redacted text; a model value survives only if its characters appear verbatim in the OCR
               text, and it is always ``uncertain``.

Each field carries the page, bbox and a snippet of the OCR line that produced it. Nothing is invented: a
field is reported only when the document says it. Values are never logged; the logger reports counts.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Optional

from documents import SCHEMAS, parse_date
from matching import normalize

log = logging.getLogger("qatarone.extraction")

DOC_TYPES = ["qid_card", "passport", "health_card", "driving_license", "vehicle_registration",
             "vehicle_insurance", "lease_contract", "utility_bill", "unknown"]

CANONICAL_FIELDS: dict[str, tuple[str, str]] = {  # id: (label, kind)
    "full_name": ("Full name", "text"), "qid_number": ("QID number", "qid"), "expiry_date": ("Expiry date", "date"),
    "date_of_birth": ("Date of birth", "date"), "nationality": ("Nationality", "text"),
    "passport_number": ("Passport number", "text"), "licence_number": ("Licence number", "text"),
    "plate_number": ("Plate number", "text"), "policy_number": ("Policy number", "text"),
    "building_number": ("Building number", "digits"), "zone": ("Zone", "digits"), "street": ("Street", "digits"),
    "unit_number": ("Unit number", "text"), "electricity_number": ("Electricity number", "digits"),
    "mobile": ("Mobile number", "phone"), "landline": ("Landline", "phone"), "email": ("Email", "email"),
    "po_box": ("P.O. Box", "digits"), "employer_name": ("Employer name", "text"),
    "establishment_number": ("Establishment number", "digits"), "property_address": ("Property address", "text"),
}

#: Document-type cues on normalised text (documents.SCHEMAS plus the utility bill, which has no profile schema).
TYPE_CUES: dict[str, str] = {**{k: v["cues"] for k, v in SCHEMAS.items()},
                             "utility_bill": r"kahramaa|كهرماء|electricity|water|consumption|utility bill|فاتوره (ال)?(كهرباء|مياه)|استهلاك"}

CONFIDENT_LINE = 0.9          # OCR line confidence needed for status="extracted"
MODEL_MAX_CONFIDENCE = 0.75   # anything model-sourced is capped here and stays "uncertain"

# --------------------------------------------------------------------------- label vocabulary
# Regexes on folded text (lower-case ASCII, Arabic ة->ه, أإآ->ا, ى->ي, Arabic-Indic digits -> ASCII). A literal
# space means "optional whitespace", so "ID No" also matches OCR output "IDNo".
LABELS: dict[str, str] = {
    "full_name": r"full name|name|holder( name)?|card holder|owner( name)?|tenant( name)?|lessee|insured( name)?|customer( name)?|account holder|applicant( name)?|الاسم( الكامل)?|اسم (المالك|المستاجر|حامل البطاقه|العميل|صاحب الحساب)",
    "qid_number": r"qid( no\.?| number)?|id( no\.?| number)|qatar id( no\.?| number)?|personal (no\.?|number|id)|رقم (البطاقه )?(الشخصيه|الهويه)|الرقم الشخصي|رقم الهويه",
    "expiry_date": r"expiry( date)?|expires( on)?|date of expiry|exp\.?( date)?|valid (until|till|to|thru|through)|validity|end date|lease end|period to|تاريخ الانتهاء|تاريخ انتهاء( الصلاحيه)?|صالحه حتي|صالح حتي|تاريخ النهايه|ينتهي في",
    "date_of_birth": r"date of birth|d\.?o\.?b\.?|birth date|born( on)?|تاريخ الميلاد|تاريخ الولاده",
    "nationality": r"nationality|الجنسيه",
    "passport_number": r"passport( no\.?| number)?|رقم (ال)?جواز( السفر)?|جواز رقم",
    "licence_number": r"licen[cs]e( no\.?| number)?|driving licen[cs]e( no\.?| number)|رقم (ال)?رخصه|رقم رخصه القياده",
    "plate_number": r"plate( no\.?| number)?|registration (no\.?|number)|رقم اللوحه|لوحه رقم",
    "policy_number": r"policy( no\.?| number)?|certificate (no\.?|number)|رقم (ال)?وثيقه|رقم البوليصه",
    "building_number": r"building( no\.?| number)?|bldg\.?( no\.?)?|رقم المبني|مبني( رقم)?",
    "zone": r"zone( no\.?| number)?|رقم المنطقه|منطقه( رقم)?",
    "street": r"street( no\.?| number)?|st\.?( no\.?)?|رقم الشارع|شارع( رقم)?",
    "unit_number": r"unit( no\.?| number)?|flat( no\.?| number)?|apartment( no\.?| number)?|apt\.?( no\.?)?|villa( no\.?| number)?|رقم (الوحده|الشقه|الفيلا)|شقه( رقم)?|وحده( رقم)?|فيلا( رقم)?",
    "electricity_number": r"electricity( no\.?| number| account)?|elec\.?( no\.?)?|kahramaa( no\.?| number| account( no\.?)?)?|account (no\.?|number)|contract (no\.?|number)|رقم الكهرباء|رقم الحساب|رقم حساب الكهرباء|رقم العقد",
    "mobile": r"mobile( no\.?| number| phone)?|mob\.?( no\.?)?|cell( phone| no\.?)?|phone( no\.?| number)?|tel\.?( no\.?)?|telephone|contact( no\.?| number)?|رقم (الجوال|الهاتف|الموبايل|التواصل)|جوال|هاتف|موبايل",
    "landline": r"landline( no\.?| number)?|land line|office (phone|tel\.?|number)|home (phone|tel\.?)|phone( no\.?| number)?|tel\.?( no\.?)?|telephone|هاتف ارضي|رقم الهاتف الارضي|هاتف",
    "email": r"e-?mail( address)?|البريد( الالكتروني)?|ايميل",
    "po_box": r"p\.? ?o\.? ?box( no\.?)?|post(al)? box|pob|صندوق (ال)?بريد|ص\.? ?ب\.?",
    "employer_name": r"employer( name)?|company( name)?|sponsor( name)?|establishment( name)?|جهه العمل|اسم (الشركه|الكفيل|المنشاه|جهه العمل)|الكفيل|صاحب العمل",
    "establishment_number": r"establishment (no\.?|number|id)|est\.? (no\.?|id)|cr (no\.?|number)|commercial registration( no\.?| number)?|رقم (المنشاه|السجل التجاري)|رقم المؤسسه",
    "property_address": r"(property |premises |national |service |supply |residential |home )?address|العنوان( الوطني)?|عنوان (العقار|المسكن|السكن|الخدمه)",
}
#: fields whose value may follow the label without a ":"-style separator (digit-like tokens are unambiguous)
NO_SEPARATOR_OK = {"qid_number", "expiry_date", "date_of_birth", "building_number", "zone", "street", "unit_number",
                   "electricity_number", "mobile", "landline", "email", "po_box", "establishment_number",
                   "passport_number", "licence_number", "plate_number", "policy_number"}
_SEP = r"\s*(?:[:：=]|-(?=\s)|\t)?\s*"
_SEP_REQUIRED = r"\s*(?:[:：=]|\t|\s{2,})\s*"
_DATE = r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{1,2}[\s-]*[a-z]{3,9}[\s,.-]*\d{4}"
_DIGITS = lambda lo, hi: r"\d(?:[\s-]?\d){%d,%d}" % (lo - 1, hi - 1)   # noqa: E731
VALUE_PATTERNS: dict[str, str] = {
    "qid": r"\d(?:[\s-]?\d){10}",
    "phone": r"(?:\+?\s?974[\s-]*)?[34567](?:[\s-]?\d){7}",
    "digits": _DIGITS(1, 12),
    "date": _DATE,
    "email": r"[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    "text": r".+?",
    # per-field overrides
    "mobile": r"(?:\+?\s?974[\s-]*)?[3567](?:[\s-]?\d){7}", "landline": r"(?:\+?\s?974[\s-]*)?4(?:[\s-]?\d){7}",
    "building_number": _DIGITS(1, 4), "zone": _DIGITS(1, 3), "street": _DIGITS(1, 4),
    "electricity_number": _DIGITS(6, 9), "po_box": _DIGITS(1, 6), "establishment_number": _DIGITS(1, 10),
    "unit_number": r"[a-z]?\d{1,5}[a-z]?", "passport_number": r"[a-z0-9](?:[ -]?[a-z0-9]){5,9}",
    "licence_number": r"[a-z0-9][a-z0-9/-]{3,20}", "plate_number": r"[a-z0-9][a-z0-9 -]{1,11}",
    "policy_number": r"[a-z0-9][a-z0-9/-]{3,24}",
}
_TRAIL = r"(?![a-z0-9؀-ۿ])"


def _spaced(rx: str) -> str:
    return rx.replace(" ", r"\s*")


_LABEL_RX = {f: re.compile(r"(?<![a-z0-9؀-ۿ])(?:%s)(?![a-z؀-ۿ])" % _spaced(v)) for f, v in LABELS.items()}
_ANY_LABEL_SEP = re.compile(r"(?<![a-z0-9؀-ۿ])(?:%s)\s*[:：=]" % "|".join(_spaced(v) for v in LABELS.values()))
_FIELD_RX: dict[str, re.Pattern] = {}
for _f, (_label, _kind) in CANONICAL_FIELDS.items():
    _value = VALUE_PATTERNS.get(_f, VALUE_PATTERNS[_kind])
    _sep = _SEP if _f in NO_SEPARATOR_OK else _SEP_REQUIRED
    _tail = "" if _kind == "text" and _f not in VALUE_PATTERNS else _TRAIL
    _FIELD_RX[_f] = re.compile(r"(?<![a-z0-9؀-ۿ])(?:%s)(?![a-z؀-ۿ])%s(?P<v>%s)%s"
                               % (_spaced(LABELS[_f]), _sep, _value, _tail))
_UNLABELLED = {
    "qid_number": re.compile(r"(?<![\d])(?P<v>[23]\d(?:[\s-]?\d){9})(?!\d)"),
    "mobile": re.compile(r"(?<![\d+])(?P<v>\+?\s?974[\s-]*[3567](?:[\s-]?\d){7})(?!\d)"),
    "email": re.compile(r"(?P<v>[\w.+-]+@[\w.-]+\.[a-z]{2,})"),
}
_AR_MAP = {"ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ـ": " ", "،": ",", "؛": ";"}
_AR_MAP.update(zip("٠١٢٣٤٥٦٧٨٩", "0123456789"))
_AR_MAP.update(zip("۰۱۲۳۴۵۶۷۸۹", "0123456789"))
_DIACRITICS = set("ًٌٍَُِّْٰ")


# --------------------------------------------------------------------------- data classes
@dataclass
class ExtractedField:
    field: str          # canonical id, see CANONICAL_FIELDS
    label: str          # English label for the UI
    value: str          # normalised (dates ISO yyyy-mm-dd, digits only for numbers)
    confidence: float   # 0..1
    status: str         # "extracted" (confident) | "uncertain" (needs review)
    page: Optional[int]
    bbox: Optional[tuple]
    snippet: str        # <= 80 chars of source text proving the value
    rule: str           # "regex" | "label" | "model"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExtractionResult:
    doc_type: Optional[str]
    type_confidence: float
    fields: list
    notes: list

    def get(self, field: str) -> Optional[ExtractedField]:
        return next((f for f in self.fields if f.field == field), None)

    def to_dict(self) -> dict:
        return {"doc_type": self.doc_type, "type_confidence": self.type_confidence,
                "fields": [f.to_dict() for f in self.fields], "notes": list(self.notes)}


@dataclass
class _Line:
    text: str
    confidence: float
    page: Optional[int]
    bbox: Optional[tuple]
    order: int


# --------------------------------------------------------------------------- helpers
def _fold(raw: str) -> tuple[str, list[int]]:
    """Length-mapped folding: returns the folded string and, per folded char, its index in ``raw``."""
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(raw):
        if ch in _DIACRITICS:
            continue
        f = _AR_MAP.get(ch)
        if f is None:
            f = ch.lower() if ch.isascii() else ch
            if len(f) != 1:
                f = ch
        out.append(f)
        idx.append(i)
    return "".join(out), idx


def _lines_of(ocr: Any) -> list[_Line]:
    lines: list[_Line] = []
    for n, ln in enumerate(getattr(ocr, "lines", None) or []):
        text = str(getattr(ln, "text", "") or "")
        if not text.strip():
            continue
        try:
            conf = float(getattr(ln, "confidence", 1.0))
        except (TypeError, ValueError):
            conf = 0.0
        lines.append(_Line(text, max(0.0, min(1.0, conf)), getattr(ln, "page", None), getattr(ln, "bbox", None), n))
    if lines:
        return lines
    text = str(getattr(ocr, "text", "") or "")
    try:
        conf = float(getattr(ocr, "confidence", 1.0))
    except (TypeError, ValueError):
        conf = 1.0
    page = 1
    for n, raw in enumerate(re.split(r"\n", text)):
        for piece in raw.split("\f"):
            if piece.strip():
                lines.append(_Line(piece, conf, page, None, n))
            if "\f" in raw:
                page += 1
    return lines


def _snippet(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= 80 else text[:77] + "..."


def _compact(text: str) -> str:
    folded, _ = _fold(text or "")
    return re.sub(r"[\s\-./,:;()\[\]|]+", "", folded)


def normalise_value(field: str, raw: str) -> tuple[str, bool, Optional[str]]:
    """``(normalised value, valid, note)`` for a raw string read for ``field``."""
    kind = CANONICAL_FIELDS[field][1]
    folded, _ = _fold(raw.strip().strip(".;,،"))
    if kind == "qid":
        digits = re.sub(r"\D", "", folded)
        if len(digits) != 11:
            return digits or raw.strip(), False, "A QID number has 11 digits."
        if digits[0] not in "23":
            return digits, False, "QID numbers normally start with 2 or 3; please check."
        return digits, True, None
    if kind == "phone":
        digits = re.sub(r"\D", "", folded)
        if digits.startswith("974") and len(digits) == 11:
            digits = digits[3:]
        ok = len(digits) == 8 and digits[0] in ("3567" if field == "mobile" else "4")
        return digits, ok, None if ok else "This does not look like a Qatar %s number." % ("mobile" if field == "mobile" else "landline")
    if kind == "digits":
        digits = re.sub(r"\D", "", folded)
        return digits, bool(digits), None if digits else "Empty."
    if kind == "date":
        iso = parse_date(folded)
        if not iso:
            return raw.strip(), False, "Could not read this as a date."
        return iso, True, None
    if kind == "email":
        value = re.sub(r"\s+", "", raw.strip())
        ok = bool(re.fullmatch(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", value))
        return value.lower(), ok, None if ok else "This does not look like an e-mail address."
    value = re.sub(r"\s+", " ", raw).strip(" .;,،-")
    if field == "full_name":
        if len(value) < 3 or re.search(r"\d", value):
            return value, False, "Please check the name."
        return value, True, None
    if field in ("passport_number", "licence_number", "policy_number", "plate_number"):
        return re.sub(r"\s+", "", value).upper(), len(value) >= 2, None if len(value) >= 2 else "Too short."
    if field == "unit_number":
        return value.upper(), bool(value), None if value else "Empty."
    return value, len(value) >= 2, None if len(value) >= 2 else "Too short."


def classify_type(text: str, doc_type_hint: Optional[str] = None) -> tuple[str, float]:
    """``(doc_type, confidence)`` from cue words; the caller's hint is used when the text is silent."""
    norm = normalize(text[:6000])
    scores = {t: len(re.findall(cues, norm)) for t, cues in TYPE_CUES.items()}
    best = max(scores, key=lambda t: (scores[t], t != "utility_bill"))   # stable tie-break
    best_score = scores[best]
    hint = doc_type_hint if doc_type_hint in DOC_TYPES and doc_type_hint != "unknown" else None
    if best_score == 0:
        return (hint, 0.6) if hint else ("unknown", 0.0)
    runner_up = max((s for t, s in scores.items() if t != best), default=0)
    confidence = min(0.95, 0.55 + 0.15 * best_score - 0.1 * runner_up)
    if hint and hint != best:
        if scores.get(hint, 0) >= best_score:
            return hint, max(confidence, 0.6)
        if best_score < 2:
            return hint, 0.6
    return best, round(max(0.5, confidence), 2)


def redact_for_model(text: str) -> str:
    """Mask every 11-digit number and every Qatar-style 8-digit number before text leaves the process."""
    text = re.sub(r"(?<![\d+])\+?\s?974[\s-]*(?:\d[\s-]?){7}\d(?!\d)", "[PHONE]", text)   # +974 prefixed first
    text = re.sub(r"(?<!\d)(?:\d[\s-]?){10}\d(?!\d)", "[QID]", text)
    text = re.sub(r"(?<![\d+])(?:\d[\s-]?){7}\d(?!\d)", "[PHONE]", text)
    return text


def mask(value: str, kind: str) -> str:
    """``XXXXXXX1234`` for identifiers (qid / phone); anything else unchanged."""
    value = "" if value is None else str(value)
    if kind in ("qid", "phone") and len(value) > 4:
        return "X" * (len(value) - 4) + value[-4:]
    return value


def field_rows(result: ExtractionResult) -> list[list]:
    """Rows for a Gradio Dataframe: ``[label, value, confidence %, status, snippet]``."""
    return [[f.label, f.value, int(round(f.confidence * 100)), f.status, f.snippet] for f in result.fields]


# --------------------------------------------------------------------------- deterministic rules
def _candidate(field: str, raw_value: str, line: _Line, rule: str, today: date,
               force_uncertain: bool = False) -> Optional[tuple[ExtractedField, list[str]]]:
    """``(field, notes)`` for one raw reading, or None when nothing usable was read."""
    value, valid, note = normalise_value(field, raw_value)
    if not value:
        return None
    confidence = line.confidence * (1.0 if valid else 0.6)
    status = "extracted" if valid and line.confidence >= CONFIDENT_LINE and not force_uncertain else "uncertain"
    label = CANONICAL_FIELDS[field][0]
    notes = [f"{label}: {note}"] if note else []
    if field == "expiry_date" and valid and value < today.isoformat():
        notes.append(f"{label}: this date is in the past (the document looks expired).")
    return ExtractedField(field, label, value, round(confidence, 3), status, line.page, line.bbox, _snippet(line.text), rule), notes


def _label_pass(lines: list[_Line], today: date, notes: list[str]) -> dict[str, ExtractedField]:
    found: dict[str, list[tuple[ExtractedField, list[str]]]] = {}
    for line in lines:
        folded, idx = _fold(line.text)
        label_starts = sorted({m.start() for m in _ANY_LABEL_SEP.finditer(folded)})
        for field, rx in _FIELD_RX.items():
            for m in rx.finditer(folded):
                start, end = m.start("v"), m.end("v")
                if CANONICAL_FIELDS[field][1] == "text" and field not in VALUE_PATTERNS:
                    end = len(folded)
                    nxt = next((p for p in label_starts if p > start), None)
                    if nxt is not None:
                        end = nxt
                    cut = re.search(r"\s{3,}|\s\|\s|\t", folded[start:end])
                    if cut:
                        end = start + cut.start()
                if end <= start:
                    continue
                raw_value = line.text[idx[start]:idx[end - 1] + 1]
                cand = _candidate(field, raw_value, line, "label", today)
                if cand:
                    found.setdefault(field, []).append(cand)
                break
    best: dict[str, ExtractedField] = {}
    for field, cands in found.items():
        chosen, chosen_notes = sorted(cands, key=lambda c: (c[0].status != "extracted", -c[0].confidence))[0]
        best[field] = chosen
        notes.extend(chosen_notes)
    return best


def _regex_pass(lines: list[_Line], have: dict[str, ExtractedField], today: date, notes: list[str]) -> None:
    for field, rx in _UNLABELLED.items():
        if field in have:
            continue
        for line in lines:
            folded, idx = _fold(line.text)
            m = rx.search(folded)
            if not m:
                continue
            raw_value = line.text[idx[m.start("v")]:idx[m.end("v") - 1] + 1]
            cand = _candidate(field, raw_value, line, "regex", today, force_uncertain=(field == "qid_number"))
            if cand:
                have[field], cand_notes = cand
                notes.extend(cand_notes)
                if field == "qid_number":
                    notes.append("QID number: found without a label; please confirm it is the QID number.")
                break


# --------------------------------------------------------------------------- model step
MODEL_PROMPT = (
    "You label fields in OCR text from a document used for Qatar government services. Identifiers are already "
    "masked as [QID] and [PHONE]; never guess them. Return ONLY a JSON object {\"field_id\": \"value\"} for the "
    "requested fields whose value appears verbatim in the text (copy it exactly, do not reformat). Omit a field "
    "when the text does not state it. Never invent, infer or complete a value.")


def _model_pass(text: str, lines: list[_Line], wanted: list[str], have: dict[str, ExtractedField]) -> list[ExtractedField]:
    try:
        import llm
        client = llm.get_client()
        if not getattr(client, "configured", False):
            return []
        ask = {f: CANONICAL_FIELDS[f][0] for f in wanted if f in CANONICAL_FIELDS and f not in have}
        if not ask:
            return []
        payload = {"FIELDS": ask, "TEXT": redact_for_model(text)[:6000]}
        result = client.chat([{"role": "system", "content": MODEL_PROMPT}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                             max_tokens=600, json_mode=True, max_retries=0)
        if not result.ok:
            return []
        data = llm.parse_json(result.text)
        if not isinstance(data, dict):
            return []
    except Exception as exc:   # the model is optional; a failure here never removes deterministic results
        log.warning("extraction_model_failed error=%s", type(exc).__name__)
        return []
    compact_text = _compact(text)
    kept: list[ExtractedField] = []
    dropped = 0
    for field, value in data.items():
        if field not in ask or not isinstance(value, (str, int)) or not str(value).strip():
            continue
        raw = str(value).strip()
        needle = _compact(raw)
        if not needle or needle not in compact_text:
            dropped += 1
            continue
        line = next((ln for ln in lines if needle in _compact(ln.text)), None)
        value_n, valid, _ = normalise_value(field, raw)
        if not value_n:
            continue
        conf = min(MODEL_MAX_CONFIDENCE, line.confidence if line else MODEL_MAX_CONFIDENCE) * (1.0 if valid else 0.6)
        kept.append(ExtractedField(field, CANONICAL_FIELDS[field][0], value_n, round(conf, 3), "uncertain",
                                   line.page if line else None, line.bbox if line else None,
                                   _snippet(line.text) if line else "", "model"))
    log.info("extraction_model kept=%s dropped=%s", len(kept), dropped)
    return kept


# --------------------------------------------------------------------------- public API
def extract_fields(ocr: Any, *, doc_type_hint: Optional[str] = None, wanted: Optional[list[str]] = None,
                   use_model: bool = True, today: Optional[date] = None) -> ExtractionResult:
    """Canonical fields with evidence from an ``OcrResult``-like object (``.text``, ``.lines``, ``.confidence``)."""
    today = today or date.today()
    notes: list[str] = []
    lines = _lines_of(ocr)
    text = str(getattr(ocr, "text", "") or "") or "\n".join(ln.text for ln in lines)
    doc_type, type_confidence = classify_type(text, doc_type_hint)
    if not lines:
        return ExtractionResult(doc_type, type_confidence, [], ["No readable text was found in the document."])
    have = _label_pass(lines, today, notes)
    _regex_pass(lines, have, today, notes)
    wanted_ids = [w for w in (wanted or list(CANONICAL_FIELDS)) if w in CANONICAL_FIELDS]
    if use_model:
        for f in _model_pass(text, lines, wanted_ids, have):
            have.setdefault(f.field, f)          # deterministic values always win
    fields = [have[f] for f in CANONICAL_FIELDS if f in have and (wanted is None or f in wanted_ids)]
    if any(f.status == "uncertain" for f in fields):
        notes.append("Some values need a check before they are used.")
    seen: set[str] = set()
    notes = [n for n in notes if not (n in seen or seen.add(n))]
    log.info("extraction doc_type=%s fields=%s uncertain=%s lines=%s", doc_type, len(fields),
             sum(f.status == "uncertain" for f in fields), len(lines))
    return ExtractionResult(doc_type, type_confidence, fields, notes)
