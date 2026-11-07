"""User-fact registry: how to ASK about a knowledge-base state and how to READ an answer.

The knowledge base defines *which* states matter (``data/graph/state_nodes.jsonl``) and which official
passages require them. This module only supplies conversational wording and offline answer parsing for
those states. It adds no requirement of its own.

Fact ids are ``kb.<state>`` (see ``journey_engine.knowledge_provider.state_fact``).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from matching import normalize

# state -> (question EN, question AR, topic regex on normalized text, optional extra "negative" cue)
_S: dict[str, tuple[str, str, str, Optional[str]]] = {
    "applicant_inside_qatar": ("Are you in Qatar at the moment?", "هل أنت داخل قطر حالياً؟",
                               r"in(side)? (qatar|doha)|في قطر|داخل قطر|بالدوحه|في الدوحه", r"outside|abroad|خارج"),
    "entry_visa_valid_and_in_qatar": ("Is the person getting the permit already in Qatar on a valid entry visa?",
                                      "هل صاحب الطلب موجود في قطر بتأشيرة دخول سارية؟", r"entry visa|work visa|\bvisa\b|تاشير", r"expired|منتهي"),
    "fingerprints_registered": ("Have the fingerprints been taken yet?", "هل تم أخذ البصمات؟", r"fingerprint|biometric|بصم", None),
    "has_birth_certificate": ("Do you have the birth certificate to hand?", "هل لديك شهادة الميلاد؟", r"birth certificate|شهاده (ال)?ميلاد", None),
    "has_commercial_registration": ("Does the business already have an active Commercial Registration (CR)?",
                                    "هل لدى المنشأة سجل تجاري ساري؟", r"commercial regist\w*|\bcr\b|سجل (ال)?تجاري", r"expired|منتهي"),
    "has_employment_contract": ("Do you have a signed employment contract?", "هل لديك عقد عمل موقّع؟", r"(employment|work|job) contract|عقد (ال)?عمل", None),
    "has_establishment_card": ("Does the company have a valid establishment card?", "هل لدى الشركة بطاقة قيد منشأة سارية؟",
                               r"establishment (card|id)|computer card|قيد (ال)?منشا", r"expired|منتهي"),
    "has_kahramaa_account": ("Do you already have a Kahramaa customer account?", "هل لديك حساب لدى كهرماء؟", r"kahramaa account|حساب (في |لدي )?كهرماء", None),
    "kahramaa_online_registration_done": ("Have you registered on the Kahramaa website yet?", "هل سجّلت في موقع كهرماء؟",
                                          r"kahramaa (website|online|registration)|موقع كهرماء", None),
    "has_lease_contract": ("Do you have a registered (authenticated) lease contract for the home?", "هل لديك عقد إيجار موثّق للسكن؟",
                           r"(lease|tenancy|rental)( contract| agreement)?|عقد (ال)?ايجار", None),
    "has_marriage_certificate": ("Do you have an attested marriage certificate?", "هل لديك عقد زواج مصدّق؟", r"marriage (certificate|contract)|(عقد|شهاده) (ال)?زواج", None),
    "has_metrash_account": ("Do you already use Metrash (a registered account)?", "هل لديك حساب مفعّل في مطراش؟", r"metrash|مطراش", None),
    "has_nas_account": ("Do you have a Tawtheeq (National Authentication System) login?", "هل لديك حساب في نظام التوثيق الوطني (توثيق)؟",
                        r"tawtheeq|nas account|national authentication|توثيق", None),
    "has_personal_photo": ("Do you have a recent passport-style photo?", "هل لديك صورة شخصية حديثة؟", r"\bphoto(graph)?\b|صوره شخصيه", None),
    "has_reserved_trade_name": ("Have you already reserved a trade name for the business?", "هل حجزت اسماً تجارياً للنشاط؟", r"trade name|اسم (ال)?تجاري", None),
    "has_salary_certificate": ("Can you get a salary certificate from your employer?", "هل لديك شهادة راتب؟", r"salary certificate|شهاده (ال)?راتب", None),
    "has_trade_license": ("Does the business hold a valid commercial (trade) licence?", "هل لدى المنشأة رخصة تجارية سارية؟",
                          r"(trade|commercial|municipal) licen[cs]e|رخصه (ال)?تجاري", r"expired|منتهي"),
    "has_valid_driving_license": ("Is your driving licence currently valid?", "هل رخصة القيادة سارية حالياً؟",
                                  r"driv(ing|er'?s?) licen[cs]e|رخصه (ال)?(قياده|سواقه)", r"expired|منتهي|انتهت"),
    "has_valid_passport": ("Is your passport valid?", "هل جواز سفرك ساري؟", r"passport|جواز", r"expired|منتهي|انته"),
    "has_valid_qid": ("Is your QID still valid right now, or has it already expired?", "هل بطاقتك الشخصية (الإقامة) ما زالت سارية أم انتهت؟",
                      r"\bq\.?\s?id\b|qatar(i)? id|\bid card\b|smart ?card|بطاق[هت]\w{0,2} (ال)?شخصي|هوي[هت]|اقام[هت]", r"expired|lapsed|\bran out\b|منتهي|انتهت|انتهي|\blost\b|ضاع"),
    "has_valid_residence_permit": ("Do you currently hold a valid residence permit?", "هل لديك إقامة سارية؟",
                                   r"residence permit|residency|\brp\b|اقام[هت]", r"expired|lapsed|منتهي|انتهت|انتهي"),
    "has_vehicle_registration": ("Is the vehicle's registration (Istimara) currently valid?", "هل استمارة المركبة سارية؟",
                                 r"istimara|(car|vehicle) registration|استمار", r"expired|منتهي|انتهت"),
    "lost_card_reported": ("Have you reported the lost card to MOI yet?", "هل بلّغت وزارة الداخلية عن فقدان البطاقة؟", r"report(ed)?\b.{0,20}(loss|lost)|بلاغ|بلغت", None),
    "medical_exam_completed": ("Has the medical examination been done yet?", "هل تم إجراء الفحص الطبي؟", r"medical( exam\w*| test| check\w*)?|فحص (ال)?طبي", None),
    "mortgagee_transfer_approval": ("If the car is financed, has the bank approved the transfer?", "إذا كانت المركبة مرهونة، هل وافق البنك على نقل الملكية؟",
                                    r"mortgag\w*|bank approv\w*|financ\w*|رهن|مرهون", None),
    "national_address_registered": ("Is your National Address already registered and up to date?", "هل عنوانك الوطني مسجّل ومحدّث؟", r"national address|عنوان\w{0,2} (ال)?وطني", None),
    "no_outstanding_traffic_violations": ("Are you clear of unpaid traffic fines?", "هل لا توجد عليك مخالفات مرورية غير مدفوعة؟",
                                          r"(traffic )?(fines?|violations?|tickets?)|مخالف", None),
    "passed_driving_test": ("Have you passed the driving test?", "هل اجتزت اختبار القيادة؟", r"driving test|اختبار (ال)?قياده", r"failed|رسبت"),
    "vehicle_insured": ("Is the car's insurance currently valid?", "هل تأمين السيارة ساري حالياً؟", r"insur\w+|تامين", r"expired|lapsed|منتهي|انته"),
    "vehicle_passed_inspection": ("Has the car passed its Fahes technical inspection?", "هل اجتازت السيارة الفحص الفني (فاحص)؟",
                                  r"fahes|(technical |vehicle |car )?inspection|فحص (ال)?فني|فاحص", r"failed|رسب"),
}
#: Facts where the natural wording is reversed ("I have fines" => the *no fines* state is False).
INVERTED = {"no_outstanding_traffic_violations"}

NEGATION = re.compile(r"\b(don'?t|do not|doesn'?t|does not|didn'?t|haven'?t|have not|hasn'?t|has not|isn'?t|is not|aren'?t|not|no|never|without|yet to)\b|n't\b|(^|\s)(ما|مو|مب|مش|ليس|ليست|بدون|لا|لم|ماعندي)(\s|$)")
POSITIVE = re.compile(r"\b(i have|i'?ve got|i got|i do|have (a|an|my|the)|already|done|completed|complete|passed|valid|registered|active|paid|cleared|taken|yes|yep|yeah)\b|(^|\s)(عندي|لدي|ساري|ساريه|صالح|صالحه|تم|خلصت|سويت|نعم|ايوه|موجود|موجوده)(\s|$)")
_YES = re.compile(r"^\s*(yes|y|yep|yeah|yup|sure|correct|right|i do|i have|it is|they are|both|all of them|of course|true|نعم|اي|ايه|ايوه|ايوا|اكيد|صح|بلى|كلها|كلهم)\b[\s.!,]*", re.I)
_NO = re.compile(r"^\s*(no|n|nope|nah|not yet|i don'?t|i do not|i haven'?t|it isn'?t|neither|none|false|لا|لأ|كلا|مو|ليس بعد|مب|ما عندي|ولا واحد)\b[\s.!,]*", re.I)
_UNSURE = re.compile(r"\b(not sure|don'?t know|do not know|no idea|unsure|maybe|skip|later|لا اعرف|ما ادري|مدري|مو متاكد|لاحقا)\b")

_TOPIC = {k: re.compile(v[2]) for k, v in _S.items()}
_NEG_CUE = {k: re.compile(v[3]) for k, v in _S.items() if v[3]}
_CLAUSE = re.compile(r"[,;.!?،؛\n]|\b(?:and|but|also|though|however)\b|\s+و(?=ال|[ء-ي]{3,})|\s+(?:لكن|بس)\s+")


def fact_id(state: str) -> str:
    return "kb." + state.removeprefix("state:").replace(":", "_")


def state_of(fact: str) -> str:
    return fact.removeprefix("kb.")


def known_facts() -> list[str]:
    return [fact_id(s) for s in _S]


def question_for(fact: str, lang: str = "en") -> str:
    entry = _S.get(state_of(fact))
    if not entry:
        return f"Can you confirm: {state_of(fact).replace('_', ' ')}?"
    return entry[1] if lang == "ar" else entry[0]


def yes_no(message: str) -> Optional[bool]:
    text = normalize(message)
    if _YES.match(text):
        return True
    if _NO.match(text):
        return False
    return None


def is_unsure(message: str) -> bool:
    return bool(_UNSURE.search(normalize(message)))


def _polarity(state: str, clause: str) -> Optional[bool]:
    cue = _NEG_CUE.get(state)
    if cue and cue.search(clause):
        value = False
    elif NEGATION.search(clause):
        value = False
    elif POSITIVE.search(clause):
        value = True
    else:
        return None
    return (not value) if state in INVERTED else value


def extract_facts(message: str, pending: Optional[list[str]] = None) -> dict[str, bool]:
    """Offline fact reading. Only explicit statements become facts; a bare mention never does.

    ``pending`` are the fact ids just asked about: a plain yes/no answers all of them, and a clause that
    names one of them answers that one.
    """
    text = normalize(message)
    pending = list(pending or [])
    facts: dict[str, bool] = {}
    clauses = [c.strip() for c in _CLAUSE.split(text) if c and c.strip()]
    from matching import _REMOVAL
    for clause in clauses:
        if _REMOVAL.search(clause):
            continue      # "not the QID" drops a goal; it says nothing about the QID's validity
        for state, topic in _TOPIC.items():
            if not topic.search(clause):
                continue
            value = _polarity(state, clause)
            if value is not None:
                facts[fact_id(state)] = value
    if pending:
        overall = yes_no(text)
        if overall is None and len(clauses) == 1:
            # "expired" / "still valid" / "not yet" as a whole-message answer to the pending question
            first = state_of(pending[0])
            overall = _polarity(first, text) if first in _S else None
            if overall is not None and first in INVERTED and not _TOPIC[first].search(text):
                overall = not overall      # a bare yes/no-ish cue answers the question as asked
        if overall is not None:
            for fact in pending:
                facts.setdefault(fact, overall)
    # A valid residence permit and a valid QID are the same card for residents; keep them consistent
    # only when the user was explicit about one and silent about the other.
    return facts


# --------------------------------------------------------------------------- documents <-> states
#: Upload types the document pipeline understands, the state each can evidence, and how published
#: requirement text refers to them.
DOC_TYPES: dict[str, dict[str, Any]] = {
    "qid_card": {"label": "QID card", "label_ar": "البطاقة الشخصية", "state": "has_valid_qid",
                 "mention": r"\bq\.?\s?id\b|qatar(i)? id|\bid card\b|smart ?card|residence permit|البطاقه الشخصيه|بطاقه شخصيه"},
    "passport": {"label": "Passport", "label_ar": "جواز السفر", "state": "has_valid_passport", "mention": r"passport|جواز"},
    "health_card": {"label": "Health card", "label_ar": "البطاقة الصحية", "state": None, "mention": r"health card|البطاقه الصحيه"},
    "driving_license": {"label": "Driving licence", "label_ar": "رخصة القيادة", "state": "has_valid_driving_license",
                        "mention": r"driv(ing|er'?s?) licen[cs]e|رخصه (ال)?قياده"},
    "vehicle_registration": {"label": "Vehicle registration (Istimara)", "label_ar": "استمارة المركبة", "state": "has_vehicle_registration",
                             "mention": r"vehicle registration|istimara|registration card|استمار"},
    "vehicle_insurance": {"label": "Vehicle insurance policy", "label_ar": "وثيقة تأمين المركبة", "state": "vehicle_insured",
                          "mention": r"insurance|تامين"},
    "lease_contract": {"label": "Lease contract", "label_ar": "عقد الإيجار", "state": "has_lease_contract",
                       "mention": r"lease|tenancy|rental contract|rent contract|عقد (ال)?ايجار"},
    "utility_bill": {"label": "Kahramaa bill", "label_ar": "فاتورة كهرماء", "state": None,
                     "mention": r"kahramaa bill|electricity bill|utility bill|فاتوره (ال)?كهرباء"},
}
_DOC_MENTION = {k: re.compile(v["mention"]) for k, v in DOC_TYPES.items()}


def doc_types_in(text: str) -> list[str]:
    """Which uploadable document types a published requirement sentence refers to."""
    norm = normalize(text)
    found = [k for k, rx in _DOC_MENTION.items() if rx.search(norm)]
    if "health_card" in found and "qid_card" in found and not re.search(r"\bq\.?\s?id\b|qatar id|شخصي", norm):
        found.remove("qid_card")
    return found
