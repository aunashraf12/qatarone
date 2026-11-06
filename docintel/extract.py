"""Document-type classification and field extraction with provenance.

Field names follow the knowledge base's ``readiness_fields`` (``qid_number``,
``expiry_date``, ``passport_number``, ``start_date``, ...). Rules:

* A value is extracted only next to an explicit label ("Expiry date: ...").
  Unlabelled dates or names are never guessed.
* Every field records page, line and confidence; low-confidence or ambiguous
  values are flagged ``uncertain``.
* Identity and account numbers are never stored: only that one is present.
* ``attested`` and ``photo_spec`` are never inferred from text. A stamp or the
  word "attested" is not proof; the user must confirm these.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Optional

from .parse import Line, ParsedDocument


@dataclass(frozen=True)
class DocType:
    key: str
    label: str
    fact: Optional[str]            # engine fact a confirmed document can establish
    fields: tuple[str, ...]
    expires: bool
    patterns: tuple[str, ...]


DOC_TYPES: dict[str, DocType] = {d.key: d for d in [
    DocType("qid", "Qatar ID (QID / residence card)", "kb.has_valid_qid", ("holder_name", "qid_number", "expiry_date"), True,
            (r"\bqatar id\b", r"\bq\.?id\b", r"\bresiden(ce|cy) (permit|card)\b", r"\bsmart card\b", r"البطاقة الشخصية", r"رخصة الإقامة", r"بطاقة الهوية")),
    DocType("passport", "Passport", "kb.has_valid_passport", ("holder_name", "passport_number", "nationality", "expiry_date"), True,
            (r"\bpassport\b", r"جواز السفر")),
    DocType("health_card", "Health card", None, ("holder_name", "expiry_date"), True,
            (r"\bhealth card\b", r"البطاقة الصحية")),
    DocType("driving_license", "Driving licence", "kb.has_valid_driving_license", ("holder_name", "license_number", "expiry_date"), True,
            (r"\bdriving licen[cs]e\b", r"\bdriver'?s licen[cs]e\b", r"رخصة القيادة")),
    DocType("lease_contract", "Lease / tenancy contract", "kb.has_lease_contract", ("holder_name", "start_date", "end_date", "attested"), False,
            (r"\blease\b", r"\btenancy\b", r"\brental agreement\b", r"عقد الإيجار", r"عقد ايجار")),
    DocType("marriage_certificate", "Marriage certificate", "kb.has_marriage_certificate", ("holder_name", "issue_date", "attested"), False,
            (r"\bmarriage (certificate|contract)\b", r"عقد الزواج", r"شهادة الزواج")),
    DocType("birth_certificate", "Birth certificate", "kb.has_birth_certificate", ("holder_name", "date_of_birth"), False,
            (r"\bbirth certificate\b", r"شهادة الميلاد")),
    DocType("salary_certificate", "Salary certificate", "kb.has_salary_certificate", ("holder_name", "issue_date", "salary_amount"), False,
            (r"\bsalary certificate\b", r"شهادة راتب")),
    DocType("employment_contract", "Employment contract", "kb.has_employment_contract", ("holder_name", "start_date"), False,
            (r"\bemployment contract\b", r"\bcontract of employment\b", r"عقد العمل")),
    DocType("commercial_registration", "Commercial registration (CR)", "kb.has_commercial_registration", ("cr_number", "expiry_date"), True,
            (r"\bcommercial registration\b", r"السجل التجاري")),
    DocType("trade_license", "Trade licence", "kb.has_trade_license", ("expiry_date",), True,
            (r"\btrade licen[cs]e\b", r"\bmunicipal licen[cs]e\b", r"الرخصة التجارية", r"رخصة البلدية")),
    DocType("vehicle_registration", "Vehicle registration (Istimara)", "kb.has_vehicle_registration", ("registration_expiry_date",), True,
            (r"\bvehicle registration\b", r"\bistimara\b", r"استمارة")),
    DocType("personal_photo", "Personal photograph", "kb.has_personal_photo", ("photo_spec",), False, ()),
]}
OTHER = DocType("other", "Other document", None, (), False, ())

FIELD_LABELS = {
    "holder_name": "Holder name", "qid_number": "QID number", "passport_number": "Passport number",
    "license_number": "Licence number", "cr_number": "CR number", "nationality": "Nationality",
    "expiry_date": "Expiry date", "registration_expiry_date": "Registration expiry date", "issue_date": "Issue date",
    "start_date": "Start date", "end_date": "End date", "date_of_birth": "Date of birth",
    "salary_amount": "Salary amount", "attested": "Attested (your confirmation)", "photo_spec": "Photo meets specifications (your confirmation)",
    "remaining_validity_months": "Months of validity left",
}
#: Never inferred from document text; only the user can confirm them.
SELF_REPORTED = {"attested", "photo_spec"}
#: Kept only as "present"; the value itself is never stored.
HIDDEN = {"qid_number", "passport_number", "license_number", "cr_number", "salary_amount"}

DATE = r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})"
SEP = r"\s*[:：-]?\s*"
LABELS = {
    "holder_name": [r"(?:full name|holder(?:'s)? name|name of holder|name|tenant|employee name|الاسم)" + SEP + r"([^\d:\n]{3,80})"],
    "nationality": [r"(?:nationality|الجنسية)" + SEP + r"([A-Za-z\u0600-\u06ff ]{3,40})"],
    "expiry_date": [r"(?:date of expiry|expiry date|expiration date|expiry|expires|valid until|valid till|تاريخ الانتهاء)" + SEP + DATE],
    "registration_expiry_date": [r"(?:registration expiry|expiry date|expiry|valid until|تاريخ الانتهاء)" + SEP + DATE],
    "issue_date": [r"(?:date of issue|issue date|issued on|issued|تاريخ الإصدار)" + SEP + DATE],
    "start_date": [r"(?:start date|commencement date|from|starting|تاريخ البدء)" + SEP + DATE],
    "end_date": [r"(?:end date|expiry date|to|until|تاريخ الانتهاء)" + SEP + DATE],
    "date_of_birth": [r"(?:date of birth|birth date|dob|تاريخ الميلاد)" + SEP + DATE],
}
NUMBER_LABELS = {
    "qid_number": r"(?:qid|id|identity)\s*(?:no\.?|number|#)?" + SEP + r"(\d[\d ]{6,})",
    "passport_number": r"passport\s*(?:no\.?|number|#)" + SEP + r"([A-Z0-9]{6,})",
    "license_number": r"licen[cs]e\s*(?:no\.?|number|#)" + SEP + r"([A-Z0-9]{5,})",
    "cr_number": r"(?:cr|registration)\s*(?:no\.?|number|#)" + SEP + r"(\d{4,})",
    "salary_amount": r"(?:salary|total salary|الراتب)" + SEP + r"(?:qar|qr)?\s*([\d,]{3,})",
}
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


@dataclass
class FieldValue:
    name: str
    label: str
    value: Optional[str] = None        # ISO date for dates; None if missing or hidden
    status: str = "missing"            # extracted | uncertain | hidden_present | missing | self_reported | user_entered
    confidence: float = 0.0
    page: Optional[int] = None
    line: Optional[int] = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Extraction:
    doc_type: str
    doc_label: str
    type_confidence: float
    fields: dict[str, FieldValue] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def parse_date(text: str) -> tuple[Optional[str], bool]:
    """Return (ISO date, ambiguous). Qatar documents use day/month order."""
    text = text.strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text).isoformat(), False
        m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", text)
        if m:
            day, month, year = int(m[1]), int(m[2]), int(m[3])
            ambiguous = day <= 12 and month <= 12 and day != month
            return date(year, month, day).isoformat(), ambiguous
        m = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})", text)
        if m and m[2][:3].lower() in MONTHS:
            return date(int(m[3]), MONTHS[m[2][:3].lower()], int(m[1])).isoformat(), False
    except ValueError:
        return None, False
    return None, False


def classify(lines: list[Line]) -> tuple[DocType, float]:
    text = "\n".join(l.text for l in lines[:40])
    scores = {}
    for doc in DOC_TYPES.values():
        hits = sum(1 for p in doc.patterns if re.search(p, text, re.I))
        if hits:
            scores[doc.key] = hits
    if not scores:
        return OTHER, 0.0
    best = max(scores, key=scores.get)
    tied = [k for k, v in scores.items() if v == scores[best]]
    confidence = 0.85 if len(tied) == 1 else 0.45
    return DOC_TYPES[best], confidence


def extract_fields(parsed: ParsedDocument, doc: DocType, today: Optional[date] = None) -> dict[str, FieldValue]:
    today = today or date.today()
    fields = {name: FieldValue(name, FIELD_LABELS.get(name, name)) for name in doc.fields}
    for name, value in fields.items():
        if name in SELF_REPORTED:
            value.status = "self_reported"
            value.note = "Please confirm yourself; a stamp or wording on the document is not proof."
    for line in parsed.lines:
        for name in doc.fields:
            current = fields[name]
            if current.status not in ("missing",):
                continue
            if name in NUMBER_LABELS and re.search(NUMBER_LABELS[name], line.text, re.I):
                current.status, current.confidence = "hidden_present", round(0.9 * line.confidence, 2)
                current.page, current.line = line.page, line.number
                current.note = "Found on the document. Not stored or shown, for your privacy."
                continue
            for pattern in LABELS.get(name, []):
                match = re.search(pattern, line.text, re.I)
                if not match:
                    continue
                raw = match.group(1).strip()
                confidence = 0.9 * line.confidence
                note = ""
                if name.endswith("date") or name == "date_of_birth":
                    iso, ambiguous = parse_date(raw)
                    if iso is None:
                        continue
                    raw = iso
                    if ambiguous:
                        confidence, note = 0.5, "Day and month could be swapped; please check."
                current.value, current.page, current.line = raw, line.page, line.number
                current.confidence = round(confidence, 2)
                current.status = "uncertain" if confidence < 0.7 else "extracted"
                current.note = note or ("Low OCR confidence; please check." if line.confidence < 0.7 else "")
                break
    expiry = fields.get("expiry_date") or fields.get("registration_expiry_date")
    if expiry and expiry.value and date.fromisoformat(expiry.value) < today:
        expiry.note = (expiry.note + " This date has passed.").strip()
    return fields


def analyze(parsed: ParsedDocument, today: Optional[date] = None) -> Extraction:
    doc, confidence = classify(parsed.lines) if parsed.readable else (OTHER, 0.0)
    extraction = Extraction(doc.key, doc.label, confidence, extract_fields(parsed, doc, today), list(parsed.warnings))
    if not parsed.readable:
        extraction.warnings.append("Nothing could be read automatically. Choose the document type and enter the details.")
    elif doc is OTHER:
        extraction.warnings.append("The document type was not recognised. Choose it below if you know it.")
    elif confidence < 0.7:
        extraction.warnings.append("The document type is uncertain; please check it.")
    missing = [f.label for f in extraction.fields.values() if f.status == "missing"]
    if missing:
        extraction.warnings.append("Not found: " + ", ".join(missing) + ".")
    return extraction


def remaining_months(expiry_iso: Optional[str], today: Optional[date] = None) -> Optional[int]:
    if not expiry_iso:
        return None
    today = today or date.today()
    expiry = date.fromisoformat(expiry_iso)
    return (expiry.year - today.year) * 12 + (expiry.month - today.month) - (1 if expiry.day < today.day else 0)
