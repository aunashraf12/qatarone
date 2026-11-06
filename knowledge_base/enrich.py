"""Turn parsed official pages into evidence chunks + structured service facts.

Every structured fact produced here carries ``EvidenceRef(chunk_id, quote)`` where ``quote`` is an
exact substring of the referenced chunk text (checked again by ``validate_dataset.py``).
Extraction is deliberately conservative:

* fees: only amounts literally written next to a currency marker; "no fees" -> not_applicable.
* Metrash: only when an official sentence says the service is done through/in the Metrash app.
* prerequisites: pattern edges are ``required_prerequisite`` only when the sentence contains an
  explicit modal ("must", "need to", "required", "يجب", "يشترط" ...); otherwise they are kept as
  ``unverified_possible`` and are never blocking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .models import (ApplicantType, Channel, Conflict, Dependency, DependencyType, EvidenceChunk, EvidenceRef,
                     FactStatus, FeeItem, Fees, KnownText, Lang, NodeType, Necessity, Requirement,
                     RequirementKind, Step, VerificationStatus)
from .textutil import nfc, sha256_text, short_hash

# ---------------------------------------------------------------------------
# Section normalisation
# ---------------------------------------------------------------------------
SECTION_MAP = {
    "service description": "description", "وصف الخدمة": "description",
    "steps": "steps", "الخطوات": "steps",
    "fees": "fees", "الرسوم": "fees",
    "additional information": "additional", "المعلومات الإضافية": "additional", "معلومات إضافية": "additional",
    "eligibility": "eligibility", "الفئات المستفيدة": "eligibility", "الأهلية": "eligibility",
    "required documents": "documents", "المستندات المطلوبة": "documents", "الوثائق المطلوبة": "documents",
    "terms and conditions": "conditions", "الشروط والأحكام": "conditions", "conditions": "conditions",
    "الشروط": "conditions", "processing time": "processing_time", "مدة الإنجاز": "processing_time",
}
NOISE_KEYS = {"ServiceTypeKey", "ServiceType", "Title", "ProvidedBy", "text", "ServiceFee", "Key", "Value",
              "ServiceCategory", "alignment", "iconText", "displayTextWhen", "style", "title", "Heading", "key"}
GENERIC_HEADINGS = {"instructions", "الإرشادات", "fees", "الرسوم", "additional information", "معلومات إضافية",
                    "المعلومات الإضافية"}
MAX_CHUNK = 1400


def section_key(title: str) -> str:
    t = (title or "").strip().lower()
    return SECTION_MAP.get(t, re.sub(r"[^a-z0-9؀-ۿ]+", "_", t).strip("_") or "other")


@dataclass
class PageSections:
    lang: str
    texts: Dict[str, List[str]] = field(default_factory=dict)       # section key -> lines
    titles: Dict[str, str] = field(default_factory=dict)
    links: Dict[str, List[dict]] = field(default_factory=dict)
    meta: Dict[str, str] = field(default_factory=dict)              # ServiceFee, ProvidedBy, LastUpdated, ...
    apply_links: List[dict] = field(default_factory=list)


def parse_page_sections(page: dict) -> PageSections:
    ps = PageSections(lang=page.get("lang") or "en")
    for sec in page.get("sections") or []:
        key = section_key(sec.get("section"))
        ps.titles.setdefault(key, sec.get("section") or key)
        comp = sec.get("component")
        lines: List[str] = []
        texts = sec.get("texts") or []
        if comp == "ServiceDescription":
            for i, t in enumerate(texts):
                k, v = t.get("key"), t.get("text")
                if k == "SubTitle":
                    lines.append(v)
                elif k in ("ServiceFee", "ProvidedBy", "ServiceType", "ServiceCategory"):
                    ps.meta[k] = v
                elif k == "Value" and i > 0 and texts[i - 1].get("key") == "Key":
                    ps.meta["kv:" + texts[i - 1]["text"]] = v
            ps.apply_links.extend(sec.get("links") or [])
        elif comp == "TableResolver":
            lines.extend("- " + t["text"] for t in texts if t.get("key") == "text")
        elif comp == "GroupList":
            lines.extend("- " + t["text"] for t in texts if t.get("key") == "content")
        else:
            for t in texts:
                k, v = t.get("key"), t.get("text") or ""
                if k == "Heading":
                    if v.strip().lower() not in GENERIC_HEADINGS and v.strip().lower() != (sec.get("section") or "").lower():
                        lines.append(v)
                    continue
                if k in NOISE_KEYS:
                    continue
                lines.append(v)
        lines = [nfc(x) for x in lines if x and nfc(x)]
        if lines:
            ps.texts.setdefault(key, []).extend(lines)
        if sec.get("links") and comp != "ServiceDescription":
            ps.links.setdefault(key, []).extend(sec["links"])
    return ps


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def make_chunks(service_id: str, source_id: str, slug: str, ps: PageSections,
                retrieved_at: Optional[datetime]) -> List[EvidenceChunk]:
    chunks = []
    for key, lines in ps.texts.items():
        buf, parts = [], []
        for line in lines:
            if buf and sum(len(x) + 1 for x in buf) + len(line) > MAX_CHUNK:
                parts.append("\n".join(buf))
                buf = []
            buf.append(line)
        if buf:
            parts.append("\n".join(buf))
        for n, text in enumerate(parts):
            chunks.append(EvidenceChunk(
                chunk_id=f"ev.{slug}.{ps.lang}.{key}.{n}", source_id=source_id, service_id=service_id,
                language=Lang(ps.lang), section=key, section_title=ps.titles.get(key), text=text,
                sha256=sha256_text(text), retrieved_at=retrieved_at))
    return chunks


_SENT_SPLIT = re.compile(r"(?<=[.!?؟。])\s+(?=[A-Z؀-ۿ\-•(])|\n")


def sentences(text: str) -> List[str]:
    out = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if len(s) > 2:
            out.append(s)
    return out


def find_sentences(chunks: List[EvidenceChunk], pattern: re.Pattern, sections: Optional[set] = None
                   ) -> List[Tuple[EvidenceChunk, str]]:
    hits = []
    for c in chunks:
        if sections and c.section not in sections:
            continue
        for s in sentences(c.text):
            if pattern.search(s) and s in c.text:
                hits.append((c, s))
    return hits


def ref(c: EvidenceChunk, quote: Optional[str] = None) -> EvidenceRef:
    return EvidenceRef(chunk_id=c.chunk_id, quote=quote)


# ---------------------------------------------------------------------------
# Fees
# ---------------------------------------------------------------------------
_NO_FEE = re.compile(r"\b(no fees?|free of charge|without (any )?fees?|not subject to (any )?fees?|is free)\b|لا توجد رسوم|لا يوجد رسوم|مجان|بدون رسوم|دون رسوم", re.I)
_VARIABLE = re.compile(r"\bvariabl|vary\b|varies|depend(s|ing)? on|متغير|تختلف|حسب", re.I)
_AMOUNT = re.compile(r"(?:(?:QR|QAR)\s?([\d][\d,]*(?:\.\d+)?)|([\d][\d,]*(?:\.\d+)?)\s?(?:QR|QAR|riyals?|Qatari riyals?|ر\.?\s?ق|ريال))", re.I)


_BARE_AMOUNT = re.compile(r":\s*([\d][\d,]*(?:\.\d+)?)\s*\.?\s*$")
_RANGE = re.compile(r"\bfrom\b.{0,25}\bto\b|\bup to\b|\bmore than\b|\bexceed|من\s.{0,25}إلى|أكثر من|حتى", re.I)


def amounts_in(text: str) -> List[float]:
    vals = []
    for m in _AMOUNT.finditer(text):
        v = (m.group(1) or m.group(2) or "").replace(",", "")
        try:
            vals.append(float(v))
        except ValueError:
            pass
    return vals


def extract_fees(chunks: List[EvidenceChunk], header_fee: Optional[str]) -> Fees:
    fee_chunks = [c for c in chunks if c.section == "fees"]
    if not fee_chunks:
        return Fees(status=FactStatus.unknown)
    text = "\n".join(c.text for c in fee_chunks)
    items, evid = [], []
    for c in fee_chunks:
        for s in sentences(c.text):
            vals = amounts_in(s)
            if vals:
                # one item per sentence (full sentence kept as description). In tiered sentences
                # ("From QR1 to QR5,000: fees are QR100") the fee is the last amount, not the range bound.
                if _RANGE.search(s):
                    picked = [vals[-1]]          # "From QR1 to QR5,000: fees are QR100" -> the fee, not the bounds
                else:
                    picked = list(dict.fromkeys(vals))   # "QR2000 for companies, QR1000 for individuals" -> both
                for v in picked:
                    items.append(FeeItem(amount_qar=v, description=s, applies_to="tier" if _RANGE.search(s) else None,
                                         evidence=[ref(c, s)]))
            if vals:
                evid.append(ref(c, s))
    if items:   # list lines like "- For company sponsorship: 50" next to lines that carry a currency marker
        for c in fee_chunks:
            for s in sentences(c.text):
                m = _BARE_AMOUNT.search(s)
                if m and not amounts_in(s):
                    items.append(FeeItem(amount_qar=float(m.group(1).replace(",", "")), description=s,
                                         applies_to="currency implied by neighbouring lines", evidence=[ref(c, s)]))
                    evid.append(ref(c, s))
    no_fee = [(c, s) for c in fee_chunks for s in sentences(c.text) if _NO_FEE.search(s)]
    variable = any(_VARIABLE.search(s) for c in fee_chunks for s in sentences(c.text))
    first = fee_chunks[0]
    if no_fee and not items:
        c, s = no_fee[0]
        return Fees(status=FactStatus.not_applicable, is_free=True, is_paid=False, raw_en=text if first.language == Lang.en else None,
                    raw_ar=text if first.language == Lang.ar else None, evidence=[ref(c, s)])
    if not items and not variable:
        # e.g. "To know the fee amount ... visit the Qatar Visa Service website": a fee section exists but states no amount
        return Fees(status=FactStatus.unknown, is_paid=True if (header_fee or "").lower() in ("paid", "مدفوعة") else None,
                    raw_en=text if first.language == Lang.en else None, raw_ar=text if first.language == Lang.ar else None,
                    evidence=[ref(first, sentences(first.text)[0] if sentences(first.text) else None)])
    return Fees(status=FactStatus.known, is_free=False if items else None,
                is_paid=True if items else (True if (header_fee or "").lower() in ("paid", "مدفوعة") else None),
                variable=variable or None, items=items,
                raw_en=text if first.language == Lang.en else None, raw_ar=text if first.language == Lang.ar else None,
                evidence=evid or [ref(first, sentences(first.text)[0] if sentences(first.text) else None)])


# ---------------------------------------------------------------------------
# Steps, channels, Metrash, applicant types, processing time
# ---------------------------------------------------------------------------
def extract_steps(chunks: List[EvidenceChunk]) -> List[Tuple[str, EvidenceChunk]]:
    out = []
    for c in chunks:
        if c.section != "steps":
            continue
        for line in c.text.split("\n"):
            line = line.strip()
            if not line:
                continue
            out.append((line, c))
    return out


def clean_step(line: str) -> str:
    return re.sub(r"^[-•]\s*", "", line).strip()


def is_phase_header(line: str) -> bool:
    """'Applying Online:' / 'التقديم إلكترونيًا:' style headings inside a Steps section."""
    t = clean_step(line)
    return t.endswith(":") and len(t) < 60


_METRASH_POS = re.compile(
    r"(through|via|using|in|on|log ?in to|from|download)\s+(the\s+)?Metrash|Metrash\s*2?\s*(mobile\s+)?app|"
    r"(عبر|خلال|من خلال|في|بواسطة)\s+(تطبيق\s+)?مطراش|تطبيق\s+مطراش", re.I)
_NEG = re.compile(r"\b(not|cannot|can't|unavailable)\b|لا يمكن|غير متاح|غير متوفر", re.I)


def metrash_evidence(chunks: List[EvidenceChunk], title_en: str = "") -> List[EvidenceRef]:
    refs = []
    for c, s in find_sentences(chunks, _METRASH_POS):
        if not _NEG.search(s):
            refs.append(ref(c, s))
    return refs[:4]


CHANNEL_HOSTS = [
    (re.compile(r"eservices\.moi\.gov\.qa|portal\.moi\.gov\.qa"), "moi_eservices_portal"),
    (re.compile(r"/mobile-apps/search/(metrash|%D9%85%D8%B7%D8%B1%D8%A7%D8%B4|مطراش)", re.I), "metrash"),
    (re.compile(r"hukoomi\.gov\.qa|^/(en|ar)/"), "hukoomi"),
]


def classify_link(href: str) -> str:
    for rx, name in CHANNEL_HOSTS:
        if rx.search(href or ""):
            return name
    if (href or "").startswith("mailto:"):
        return "email"
    if (href or "").startswith("tel:"):
        return "phone"
    return "agency_portal" if (href or "").startswith("http") else "other"


_APPLICANT_PATTERNS = [
    (ApplicantType.citizen, re.compile(r"\b(Qatari citizens?|citizens?|Qataris|nationals)\b|المواطن|القطريين", re.I)),
    (ApplicantType.resident, re.compile(r"\b(residents?|expatriates?|non-Qataris?)\b|المقيم|الوافد", re.I)),
    (ApplicantType.visitor, re.compile(r"\b(visitors?|tourists?)\b|الزوار|السياح", re.I)),
    (ApplicantType.gcc_national, re.compile(r"\bGCC\b|مجلس التعاون|الخليجي", re.I)),
    (ApplicantType.business, re.compile(r"\b(compan(y|ies)|establishments?|business(es)?|investors?|employers?|corporate)\b|الشركات|المنشآت|المؤسسات|أصحاب العمل", re.I)),
    (ApplicantType.government_entity, re.compile(r"\bgovernment (entities|agencies|bodies)\b|الجهات الحكومية", re.I)),
    (ApplicantType.sponsor, re.compile(r"\bsponsors?\b|الكفيل", re.I)),
]


def extract_applicants(chunks: List[EvidenceChunk]) -> Tuple[List[ApplicantType], List[EvidenceRef]]:
    types, refs = [], []
    for c in chunks:
        if c.section not in ("description", "eligibility", "conditions") or c.language != Lang.en:
            continue
        for s in sentences(c.text):
            for t, rx in _APPLICANT_PATTERNS:
                if rx.search(s) and t not in types:
                    types.append(t)
                    refs.append(ref(c, s))
    return types, refs


_PROC_TIME = re.compile(r"\b(within|takes?|processed in|processing time( is)?)\s+(\d+|one|two|three|five|seven|ten|fifteen|thirty)\s+(working\s+|business\s+)?(days?|hours?|weeks?|minutes?)\b|خلال\s+\d+\s+(يوم|ساعة|أيام|ساعات|أسبوع)", re.I)
_VALIDITY = re.compile(r"\b(valid (for|until)|validity( period)?( of| is)?)\b|صالحة لمدة|مدة الصلاحية|صلاحية", re.I)


def first_match(chunks: List[EvidenceChunk], rx: re.Pattern, lang: Lang) -> Optional[Tuple[EvidenceChunk, str]]:
    for c, s in find_sentences(chunks, rx):
        if c.language == lang:
            return c, s
    return None


# ---------------------------------------------------------------------------
# User-state pattern library (prerequisites expressed in official text)
# ---------------------------------------------------------------------------
STATE_LIBRARY: Dict[str, dict] = {
    "state:has_valid_qid": {"label_en": "Holds a valid Qatar ID (QID / smart card)", "label_ar": "حيازة بطاقة شخصية قطرية سارية",
                            "rx": r"\b(QID|Qatar ID|Qatari ID|ID card|smart ?card|smart ID)\b|البطاقة الشخصية|البطاقة الذكية|بطاقة الهوية"},
    "state:has_metrash_account": {"label_en": "Has a registered Metrash account", "label_ar": "لديه حساب مسجل في مطراش",
                                  "rx": r"(registered |an )?account (in|on) (the )?Metrash|Metrash account|registered (in|with|on) Metrash|Metrash subscri|حساب.{0,20}مطراش|مسجل.{0,15}مطراش|مشترك.{0,15}مطراش"},
    "state:has_nas_account": {"label_en": "Has a National Authentication System (Tawtheeq) account", "label_ar": "لديه حساب في نظام التوثيق الوطني (توثيق)",
                              "rx": r"National Authentication System|\bNAS\b|Tawtheeq|نظام التوثيق الوطني"},
    "state:has_valid_passport": {"label_en": "Holds a valid passport", "label_ar": "حيازة جواز سفر ساري",
                                 "rx": r"\bpassports?\b|جواز السفر|جواز سفر"},
    "state:has_valid_residence_permit": {"label_en": "Holds a valid residence permit", "label_ar": "حيازة إقامة سارية",
                                         "rx": r"valid (residence permit|residency|RP)\b|residence permit (is|must be) valid|إقامة سارية|سريان الإقامة"},
    "state:national_address_registered": {"label_en": "National Address is registered/updated", "label_ar": "العنوان الوطني مسجل ومحدث",
                                          "rx": r"national address|العنوان الوطني"},
    "state:no_outstanding_traffic_violations": {"label_en": "No outstanding traffic violations", "label_ar": "عدم وجود مخالفات مرورية غير مسددة",
                                                "rx": r"(settle|pay|paid|outstanding|no)\b.{0,30}\b(traffic )?violations?|violations?.{0,20}(settled|paid)|سداد.{0,20}المخالفات|المخالفات المرورية"},
    "state:vehicle_insured": {"label_en": "Vehicle has valid insurance", "label_ar": "المركبة مؤمنة بتأمين ساري",
                              "rx": r"(vehicle|car|motor)[^.]{0,40}(insurance|insured)|(insurance|insured)[^.]{0,40}(vehicle|car)|تأمين المركبة|وثيقة التأمين|تأمين ساري"},
    "state:vehicle_passed_inspection": {"label_en": "Vehicle passed technical inspection (Fahes)", "label_ar": "اجتياز المركبة الفحص الفني",
                                        "rx": r"technical inspection|vehicle inspection|\bFahes\b|الفحص الفني|فاحص"},
    "state:has_valid_driving_license": {"label_en": "Holds a valid driving licence", "label_ar": "حيازة رخصة قيادة سارية",
                                        "rx": r"valid driving licen[cs]e|driving licen[cs]e (is|must be) valid|رخصة قيادة سارية"},
    "state:has_commercial_registration": {"label_en": "Holds an active Commercial Registration (CR)", "label_ar": "حيازة سجل تجاري ساري",
                                          "rx": r"commercial registration|commercial register\b|\bCR\b|السجل التجاري"},
    "state:has_establishment_card": {"label_en": "Establishment has a valid establishment (computer) card", "label_ar": "حيازة بطاقة منشأة سارية",
                                     "rx": r"establishment card|computer card|immigration card|بطاقة المنشأة|البطاقة الحاسوبية|بطاقة منشأة"},
    "state:has_trade_license": {"label_en": "Holds a valid trade (municipal) licence", "label_ar": "حيازة رخصة تجارية سارية",
                                "rx": r"trade licen[cs]e|commercial licen[cs]e|municipal licen[cs]e|الرخصة التجارية|رخصة تجارية"},
    "state:medical_exam_completed": {"label_en": "Completed the required medical examination", "label_ar": "إتمام الفحص الطبي المطلوب",
                                     "rx": r"medical (examination|test|check|fitness)|الفحص الطبي|الكشف الطبي"},
    "state:fingerprints_registered": {"label_en": "Fingerprints/biometrics registered", "label_ar": "تسجيل البصمات",
                                      "rx": r"fingerprints?|biometric|البصمة|البصمات"},
    "state:has_lease_contract": {"label_en": "Has a registered lease contract", "label_ar": "لديه عقد إيجار موثق",
                                 "rx": r"lease (contract|agreement)|rental contract|tenancy contract|عقد الإيجار|عقد إيجار"},
    "state:has_marriage_certificate": {"label_en": "Holds an (attested) marriage certificate", "label_ar": "حيازة عقد زواج (مصدق)",
                                       "rx": r"marriage (certificate|contract)|عقد الزواج|عقد زواج|شهادة الزواج"},
    "state:has_birth_certificate": {"label_en": "Holds the birth certificate", "label_ar": "حيازة شهادة الميلاد",
                                    "rx": r"birth certificate|شهادة الميلاد|شهادة ميلاد"},
    "state:has_employment_contract": {"label_en": "Has an employment/work contract", "label_ar": "لديه عقد عمل",
                                      "rx": r"(employment|work|labou?r) contract|عقد العمل|عقد عمل"},
    "state:has_salary_certificate": {"label_en": "Has a salary certificate", "label_ar": "لديه شهادة راتب",
                                     "rx": r"salary certificate|شهادة الراتب|شهادة راتب"},
    "state:has_personal_photo": {"label_en": "Has a recent personal photograph", "label_ar": "صورة شخصية حديثة",
                                 "rx": r"(personal |passport[- ]size |recent )photo(graph)?s?|صورة شخصية|صور شخصية"},
    "state:has_kahramaa_account": {"label_en": "Has a KAHRAMAA customer account", "label_ar": "لديه حساب لدى كهرماء",
                                   "rx": r"KAHRAMAA (account|online portal)|حساب كهرماء|حساب.{0,10}كهرماء"},
    "state:has_vehicle_registration": {"label_en": "Vehicle registration (Istimara) is valid", "label_ar": "استمارة المركبة سارية",
                                       "rx": r"vehicle registration|Istimara|استمارة"},
}
for _k, _v in STATE_LIBRARY.items():
    _v["re"] = re.compile(_v["rx"], re.I)

_MODAL = re.compile(r"\b(must|shall|need to|needs to|is required|are required|required to|is a requirement|mandatory|should|has to|have to|only if|provided that|it is necessary)\b|يجب|يشترط|ضرورة|لابد|لا بد|(?<!ال)مطلوب(?!ة)|إلزامي|شريطة|بشرط|ينبغي|يتعين", re.I)
_INVERTED = re.compile(r"\b(should|must) be expired|\bexpired\b|\bcancel(l)?ed\b|منتهية|ملغاة|منتهي", re.I)
_PORTAL_LOGIN = re.compile(r"log ?in (with|using) (your )?smart ?card|smart ?card (reader|login)|own a smart card to use the service|تسجيل الدخول بالبطاقة الذكية", re.I)
_CONDITIONAL = re.compile(r"\b(if|in case|in the case|when|whether|unless|for (?:applicants|companies|residents|citizens|those|qataris|gcc|non-qataris|minors|vehicles|new vehicles)|where applicable|depending on)\b|إذا|في حال|في حالة|عند|بالنسبة ل|حسب|ما لم", re.I)
_DOC_VERB = re.compile(r"^(submit|attach|provide|present|upload|bring|show|hand over)\b|\b(copy of|original|attested|scan(ned)?)\b|تقديم|إرفاق|إحضار|إبراز|نسخة|صورة من|أصل", re.I)


def classify_sentence(section: str, s: str) -> Tuple[DependencyType, Necessity, Optional[str]]:
    modal = bool(_MODAL.search(s))
    cond_m = _CONDITIONAL.search(s)
    if section == "documents":
        # items listed under an official "Required Documents" heading
        if cond_m:
            return DependencyType.conditional_prerequisite, Necessity.conditional, s
        return DependencyType.documentary_requirement, Necessity.mandatory, None
    if modal and cond_m:
        return DependencyType.conditional_prerequisite, Necessity.conditional, s
    if modal:
        return DependencyType.required_prerequisite, Necessity.mandatory, None
    if section == "steps" and _DOC_VERB.search(re.sub(r"^[-•]\s*", "", s)):
        return DependencyType.documentary_requirement, Necessity.mandatory, None
    return DependencyType.unverified_possible, Necessity.unknown, None


def extract_state_requirements(service_id: str, chunks: List[EvidenceChunk], now: datetime
                               ) -> Tuple[List[Requirement], List[Dependency]]:
    reqs: Dict[str, Requirement] = {}
    deps: Dict[str, Dependency] = {}
    rank = {DependencyType.required_prerequisite: 0, DependencyType.documentary_requirement: 1,
            DependencyType.conditional_prerequisite: 2, DependencyType.unverified_possible: 3}
    for c in chunks:
        if c.section not in ("description", "steps", "documents", "eligibility", "conditions", "additional"):
            continue
        for s in sentences(c.text):
            for node, spec in STATE_LIBRARY.items():
                if not spec["re"].search(s):
                    continue
                # skip login boilerplate where QID is merely a username ("entering QID number and password")
                if node == "state:has_valid_qid" and re.search(r"(QID|ID) number and password|رقم البطاقة الشخصية وكلمة المرور", s, re.I):
                    dtype, nec, cond = DependencyType.conditional_prerequisite, Necessity.conditional, "when applying through the Metrash app (login uses QID number)"
                elif node == "state:has_valid_qid" and _PORTAL_LOGIN.search(s):
                    dtype, nec, cond = DependencyType.conditional_prerequisite, Necessity.conditional, "when applying online through the MOI e-services portal (smart card login)"
                elif node == "state:has_valid_qid" and re.search(r"transaction type|smart card owner|صاحب البطاقة", s, re.I):
                    continue   # UI instruction naming the account type, not a requirement
                elif _INVERTED.search(s):
                    dtype, nec, cond = DependencyType.unverified_possible, Necessity.unknown, None  # state mentioned with inverted meaning (e.g. 'should be expired')
                else:
                    dtype, nec, cond = classify_sentence(c.section, s)
                did = f"dep.{service_id}.{node.split(':')[1]}"
                if did in deps and rank[deps[did].relationship] <= rank[dtype]:
                    deps[did].evidence.append(ref(c, s)) if len(deps[did].evidence) < 3 else None
                    continue
                kind = RequirementKind.account if node in ("state:has_metrash_account", "state:has_nas_account", "state:has_kahramaa_account") \
                    else (RequirementKind.document if dtype == DependencyType.documentary_requirement else RequirementKind.precondition_state)
                rid = f"req.{service_id}.{node.split(':')[1]}"
                reqs[rid] = Requirement(
                    requirement_id=rid, service_id=service_id, kind=kind, necessity=nec,
                    text_en=s if c.language == Lang.en else None, text_ar=s if c.language == Lang.ar else None,
                    condition=cond, state_node=node,
                    document_name=STATE_LIBRARY[node]["label_en"] if kind == RequirementKind.document else None,
                    readiness_checkable=node in READINESS, readiness_fields=READINESS.get(node, []),
                    extraction_method="pattern", verification_status=VerificationStatus.source_extracted,
                    evidence=[ref(c, s)])
                deps[did] = Dependency(
                    dependency_id=did, source_node=node, source_type=NodeType.state, target_node=service_id,
                    target_type=NodeType.service, relationship=dtype, condition=cond,
                    explanation=f"Official {c.section} text for this service mentions: {STATE_LIBRARY[node]['label_en']}.",
                    evidence=[ref(c, s)], verification_status=VerificationStatus.source_extracted if dtype != DependencyType.unverified_possible else VerificationStatus.unverified,
                    blocking=False,  # pattern edges never block until a reviewer confirms them
                    extraction_method="pattern", last_verified_at=now)
    return list(reqs.values()), list(deps.values())


READINESS = {
    "state:has_valid_qid": ["qid_number", "expiry_date"],
    "state:has_valid_passport": ["passport_number", "expiry_date", "remaining_validity_months"],
    "state:has_valid_residence_permit": ["expiry_date"],
    "state:has_valid_driving_license": ["expiry_date", "license_class"],
    "state:vehicle_insured": ["insurance_expiry_date"],
    "state:has_vehicle_registration": ["registration_expiry_date"],
    "state:has_commercial_registration": ["cr_number", "expiry_date"],
    "state:has_establishment_card": ["expiry_date"],
    "state:has_trade_license": ["expiry_date"],
    "state:has_lease_contract": ["start_date", "end_date", "attested"],
    "state:has_marriage_certificate": ["attested"],
    "state:has_birth_certificate": ["attested"],
    "state:has_salary_certificate": ["issue_date", "salary_amount"],
    "state:has_personal_photo": ["photo_spec"],
}


def extract_document_requirements(service_id: str, chunks: List[EvidenceChunk]) -> List[Requirement]:
    """Items under an official 'Required Documents' heading, kept verbatim (duplicates collapsed)."""
    out, seen = [], set()
    for c in chunks:
        if c.section != "documents":
            continue
        for n, line in enumerate(x for x in c.text.split("\n") if x.strip()):
            name = re.sub(r"^[-•]\s*", "", line).strip()
            if not name or re.search(r"at least one attachment|\(required\)$", name, re.I) and len(name) < 45:
                continue
            rid = f"req.{service_id}.doc.{c.language.value}.{short_hash(name, 8)}"
            if rid in seen:
                continue
            seen.add(rid)
            dtype, nec, cond = classify_sentence("documents", line)
            readiness = []
            for node, spec in STATE_LIBRARY.items():
                if spec["re"].search(name) and node in READINESS:
                    readiness = READINESS[node]
                    break
            out.append(Requirement(
                requirement_id=rid, service_id=service_id,
                kind=RequirementKind.document, necessity=nec, document_name=name, condition=cond,
                text_en=name if c.language == Lang.en else None, text_ar=name if c.language == Lang.ar else None,
                original_required=True if re.search(r"\boriginal\b|الأصل|أصل", name, re.I) else None,
                copy_accepted=True if re.search(r"\bcopy\b|scan|نسخة|صورة", name, re.I) else None,
                attestation_required=True if re.search(r"attest|authenticat|مصدق|توثيق", name, re.I) else None,
                readiness_checkable=bool(readiness), readiness_fields=readiness,
                extraction_method="section_parse", verification_status=VerificationStatus.source_extracted,
                evidence=[ref(c, line)]))
    return out


def extract_eligibility(service_id: str, chunks: List[EvidenceChunk]) -> List[Requirement]:
    out, seen = [], set()
    for c in chunks:
        if c.section not in ("eligibility", "conditions"):
            continue
        for line in (x for x in c.text.split("\n") if x.strip()):
            txt = re.sub(r"^[-•]\s*", "", line).strip()
            if (c.language, txt) in seen:
                continue
            seen.add((c.language, txt))
            modal = bool(_MODAL.search(txt))
            out.append(Requirement(
                requirement_id=f"req.{service_id}.elig.{c.language.value}.{short_hash(txt, 8)}", service_id=service_id,
                kind=RequirementKind.eligibility, necessity=Necessity.mandatory if modal else Necessity.unknown,
                text_en=txt if c.language == Lang.en else None, text_ar=txt if c.language == Lang.ar else None,
                extraction_method="section_parse", verification_status=VerificationStatus.source_extracted,
                evidence=[ref(c, line)]))
    return out


def fee_conflicts(service_id: str, fees_en: Fees, fees_ar: Fees, header_en: Optional[str], now: datetime) -> List[Conflict]:
    out = []
    en_amounts = sorted({i.amount_qar for i in fees_en.items if i.amount_qar is not None})
    ar_amounts = sorted({i.amount_qar for i in fees_ar.items if i.amount_qar is not None})
    tiered = any(i.applies_to == "tier" for i in fees_en.items + fees_ar.items)
    if en_amounts and ar_amounts and en_amounts != ar_amounts and not tiered and max(len(en_amounts), len(ar_amounts)) <= 6:
        out.append(Conflict(
            conflict_id=f"conf.{service_id}.fees_en_ar", service_id=service_id, field="fees.items",
            description="English and Arabic official pages list different fee amounts.",
            claims=[{"value": en_amounts, "chunk_id": fees_en.evidence[0].chunk_id if fees_en.evidence else None, "lang": "en"},
                    {"value": ar_amounts, "chunk_id": fees_ar.evidence[0].chunk_id if fees_ar.evidence else None, "lang": "ar"}],
            detected_at=now))
    h = (header_en or "").strip().lower()
    if h == "free" and fees_en.items and any((i.amount_qar or 0) > 0 for i in fees_en.items):
        out.append(Conflict(
            conflict_id=f"conf.{service_id}.fee_header", service_id=service_id, field="fees.is_free",
            description="Page header marks the service as 'Free' but the Fees section lists amounts.",
            claims=[{"value": "Free", "source": "page header ServiceFee"},
                    {"value": en_amounts, "chunk_id": fees_en.evidence[0].chunk_id if fees_en.evidence else None}],
            detected_at=now))
    if h == "paid" and fees_en.status == FactStatus.not_applicable:
        out.append(Conflict(
            conflict_id=f"conf.{service_id}.fee_header", service_id=service_id, field="fees.is_free",
            description="Page header marks the service as 'Paid' but the Fees section says no fees are required.",
            claims=[{"value": "Paid", "source": "page header ServiceFee"},
                    {"value": "no fees", "chunk_id": fees_en.evidence[0].chunk_id if fees_en.evidence else None}],
            detected_at=now))
    return out


_PAY_FEES = re.compile(r"\bpay (the )?(appropriate|applicable|due|service|required)? ?fees?\b|\bfees? (differ|vary|depend|are paid|apply)|سداد الرسوم|دفع الرسوم|تختلف الرسوم", re.I)


def fee_section_conflicts(service_id: str, chunks: List[EvidenceChunk], fees: Fees, now: datetime) -> List[Conflict]:
    """Fees section says 'no fees' while steps/additional info instruct paying fees."""
    if fees.status != FactStatus.not_applicable:
        return []
    hits = [(c, s) for c, s in find_sentences(chunks, _PAY_FEES) if c.section in ("steps", "additional", "description")
            and c.language == Lang.en]
    if not hits:
        return []
    c, s = hits[0]
    return [Conflict(conflict_id=f"conf.{service_id}.fee_section_vs_steps", service_id=service_id, field="fees.status",
                     description="Fees section says no fees are required, but another section of the same official page refers to paying fees.",
                     claims=[{"value": "no fees", "chunk_id": fees.evidence[0].chunk_id if fees.evidence else None},
                             {"value": s, "chunk_id": c.chunk_id}], detected_at=now)]


def parse_last_updated(v: Optional[str]) -> Optional[datetime]:
    if not v:
        return None
    m = re.match(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z", v)
    if not m:
        return None
    from datetime import timezone
    return datetime(*map(int, m.groups()), tzinfo=timezone.utc)
