"""Pluggable natural-language understanding for multi-intent planning.

``NLUProvider`` is the contract. ``OfflineNLUProvider`` is the only
implementation today: deterministic clause splitting, catalog search (BM25 with
the knowledge base's bilingual synonyms) and a small table of explicit fact
phrases. It is a heuristic, not language understanding: its ``method`` and
``confidence`` say so, and ambiguous or unmatched requests are reported rather
than guessed. A model-backed provider (Feature 7) only needs to return the same
``NLUResult``.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

MIN_SCORE = 0.6        # below this a clause has no credible catalog match
CLEAR_MARGIN = 0.08    # top match must beat the runner-up by this much to be "resolved"
OPTION_WINDOW = 0.12   # runner-ups within this distance are offered as alternatives
SEARCH_FILTER = {"current_only": True, "min_verification": "source_extracted"}

ACTIONS = {
    "renew": [r"\brenew(al|ing)?\b", r"تجديد|أجدد|اجدد|نجدد|تجدد"],
    "issue": [r"\b(apply|issue|get|obtain|request|open|start|establish)\b", r"إصدار|استخراج|أطلع|اطلع|فتح"],
    "replace": [r"\b(lost|stolen|damaged|replace(ment)?)\b", r"بدل فاقد|ضاعت|فقدت|تالف"],
    "transfer": [r"\btransfer\b|\bchange (the )?owner", r"نقل"],
    "cancel": [r"\bcancel(l?ation)?\b", r"إلغاء|الغاء"],
    "register": [r"\bregist(er|ration)\b", r"تسجيل"],
}

#: Explicit statements only -> engine fact ids (knowledge-base state facts). Never inferred.
FACT_PATTERNS: list[tuple[str, str, bool]] = [
    (r"\b(my )?(qid|qatar id|id card)\b[^.,;]{0,20}\b(has )?expired\b|\bexpired (qid|qatar id)\b", "kb.has_valid_qid", False),
    (r"\b(i have|i hold|with) (a )?valid (qid|qatar id)\b|\bmy (qid|qatar id) is (still )?valid\b", "kb.has_valid_qid", True),
    (r"\bi (have|am registered (on|with)|use) (a )?metrash\b", "kb.has_metrash_account", True),
    (r"\b(i )?(don'?t|do not) have (a )?metrash\b|\bno metrash\b", "kb.has_metrash_account", False),
    (r"\b(my )?passport\b[^.,;]{0,20}\bexpired\b|\bexpired passport\b", "kb.has_valid_passport", False),
    (r"\b(i have|with) (a )?valid passport\b", "kb.has_valid_passport", True),
    (r"\bi(?:'m| am) (currently )?(in|inside) qatar\b", "kb.applicant_inside_qatar", True),
    (r"\bi(?:'m| am) (currently )?(outside|out of) qatar\b", "kb.applicant_inside_qatar", False),
]

ENTITY_PATTERNS = {
    "qid": r"\bq\.?id\b|\bqatar id\b|\bresiden(cy|ce)( permit| card)?\b|إقامة|اقامة|البطاقة الشخصية",
    "health_card": r"\bhealth card\b|البطاقة الصحية|بطاقة صحية",
    "driving_license": r"\bdriving licen[cs]e\b|\bdriver'?s licen[cs]e\b|رخصة القيادة|رخصة السواقة",
    "passport": r"\bpassport\b|جواز",
    "vehicle": r"\bcar\b|\bvehicle\b|\bistimara\b|سيارة|مركبة|استمارة",
    "visa": r"\bvisa\b|تأشيرة",
    "national_address": r"\bnational address\b|العنوان الوطني",
    "commercial_registration": r"\bcommercial registration\b|\bcr\b|السجل التجاري",
}


#: Words too common in service titles to show that a match is about the user's subject.
GENERIC = {"need", "want", "would", "like", "please", "help", "get", "am", "my", "renew", "renewal", "issue", "issu",
           "request", "apply", "new", "service", "servic", "permit", "card", "certificate", "certific", "licens", "license",
           "registration", "registr", "also", "do", "have", "can", "how", "تجديد", "اصدار", "طلب", "خدمه", "بطاقه", "رخصه",
           "اريد", "ابغى", "احتاج"}
PRONOUN = r"\b(it|them|that|this one)\b"


@dataclass(frozen=True)
class ServiceCandidate:
    service_id: str
    title: str
    title_ar: Optional[str]
    agency: Optional[str]
    score: float
    verification_status: str
    #: Goal id the journey planner accepts, or None if the service cannot be planned.
    intent_id: Optional[str]
    #: Directory entry only: no current official page with procedural details.
    catalog_only: bool = False


@dataclass
class DetectedIntent:
    clause: str
    query: str
    #: "resolved" | "ambiguous" | "unsupported" | "catalog_only"
    status: str
    candidates: list[ServiceCandidate]
    selected: Optional[ServiceCandidate]
    confidence: float
    action: Optional[str] = None


@dataclass
class NLUResult:
    text: str
    language: str
    intents: list[DetectedIntent]
    entities: dict[str, list[str]]
    facts: dict[str, Any]
    ambiguities: list[str]
    confidence: float
    provider: str
    method: str
    notes: list[str] = field(default_factory=list)

    @property
    def service_intents(self) -> list[DetectedIntent]:
        return [i for i in self.intents if i.status in ("resolved", "ambiguous")]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NLUContext:
    """What the dialogue already knows; providers may use it for corrections."""
    known_facts: dict[str, Any] = field(default_factory=dict)
    goal_service_ids: list[str] = field(default_factory=list)


@runtime_checkable
class NLUProvider(Protocol):
    name: str

    def analyze(self, message: str, context: Optional[NLUContext] = None) -> NLUResult: ...


def detect_language(text: str) -> str:
    arabic = len(re.findall(r"[؀-ۿ]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if arabic and latin:
        return "mixed"
    return "ar" if arabic else "en"


def _subject(text: str) -> Optional[str]:
    for pattern in ENTITY_PATTERNS.values():
        match = re.search(pattern, text, re.I)
        if match:
            return match.group(0)
    return None


def _action(text: str) -> Optional[str]:
    for action, patterns in ACTIONS.items():
        if any(re.search(p, text, re.I) for p in patterns):
            return action
    return None


_ACTION_WORD = {"renew": "renew", "issue": "issue", "replace": "replace lost", "transfer": "transfer",
                "cancel": "cancel", "register": "register"}
_ACTION_WORD_AR = {"renew": "تجديد", "issue": "إصدار", "replace": "بدل فاقد", "transfer": "نقل", "cancel": "إلغاء",
                   "register": "تسجيل"}


class OfflineNLUProvider:
    """Deterministic clause splitting + catalog retrieval. No network, no model."""

    name = "offline-catalog-search"
    method = "heuristic: clause splitting + bilingual BM25 catalog search + explicit fact phrases (not an AI model)"

    def __init__(self, kb=None, provider=None):
        if kb is None:
            from knowledge import get_knowledge_base
            kb = get_knowledge_base()
        if provider is None:
            from journey_engine.knowledge_provider import knowledge_catalog
            provider = knowledge_catalog()
        self.kb = kb
        self.provider = provider

    # -------------------------------------------------------------- public
    def analyze(self, message: str, context: Optional[NLUContext] = None) -> NLUResult:
        text = (message or "").strip()
        clauses = self.kb.split_intents(text) if text else []
        shared_action = _action(text)
        intents: list[DetectedIntent] = []
        last_subject: Optional[str] = None
        for clause in clauses:
            action = _action(clause)
            subject = _subject(clause)
            if self._is_fact_statement(clause) and action is None:
                last_subject = subject or last_subject
                continue  # e.g. "my QID expired": a fact, not a service request
            query = clause
            if subject is None and last_subject and re.search(PRONOUN, clause, re.I):
                query = re.sub(PRONOUN, last_subject, clause, count=1, flags=re.I)  # "renew it" -> "renew QID"
            # "renew my QID and health card": a short verb-less phrase shares the request's verb.
            if action is None and shared_action and len(clause.split()) <= 4:
                word = _ACTION_WORD_AR if detect_language(clause) == "ar" else _ACTION_WORD
                query = f"{word[shared_action]} {query}"
                action = shared_action
            last_subject = subject or last_subject
            if not self._has_service_cue(query):
                continue
            intents.append(self._resolve(clause, query, action))
        intents = self._dedupe(intents)
        ambiguities = [f"'{i.clause}' matches several services" for i in intents if i.status == "ambiguous"]
        ambiguities += [f"'{i.clause}' has no current catalog match" for i in intents if i.status == "unsupported"]
        planned = [i.confidence for i in intents if i.status in ("resolved", "ambiguous")]
        notes = ["Confidence is a retrieval heuristic (score margin), not a probability from a language model."]
        return NLUResult(
            text=text, language=detect_language(text), intents=intents, entities=self._entities(text),
            facts=self._facts(text), ambiguities=ambiguities,
            confidence=round(min(planned), 2) if planned else 0.0,
            provider=self.name, method=self.method, notes=notes,
        )

    def candidate_for(self, service_id: str) -> Optional[ServiceCandidate]:
        summary = self.kb.get_service(service_id, include_evidence=False)
        if not summary:
            return None
        return self._candidate({"service_id": summary["service_id"], "title_en": summary["title_en"],
                                "title_ar": summary["title_ar"], "provider_en": summary["provider_en"],
                                "verification_status": summary["verification_status"], "score": 1.0})

    # -------------------------------------------------------------- internals
    @staticmethod
    def _has_service_cue(query: str) -> bool:
        from knowledge_base.synonyms import expand_query
        return bool(expand_query(query) or _action(query)
                    or any(re.search(p, query, re.I) for p in ENTITY_PATTERNS.values()))

    @staticmethod
    def _is_fact_statement(clause: str) -> bool:
        return any(re.search(p, clause, re.I) for p, _, _ in FACT_PATTERNS)

    @staticmethod
    def _credible(query: str, title: str) -> bool:
        """A match must share a distinctive word (or a curated synonym) with the service title."""
        from knowledge_base.synonyms import expand_query
        from knowledge_base.textutil import tokenize
        distinctive = set(tokenize(query)) - GENERIC
        expanded = {t for phrase in expand_query(query) for t in tokenize(phrase)} - GENERIC
        title_tokens = set(tokenize(title))
        if not distinctive and not expanded:
            return False
        return bool((distinctive | expanded) & title_tokens)

    def _candidate(self, hit: dict) -> ServiceCandidate:
        from journey_engine.knowledge_provider import service_intent
        sid = hit["service_id"]
        plannable = self.provider.get_task(sid) is not None
        return ServiceCandidate(
            service_id=sid, title=hit.get("title_en") or hit.get("title_ar") or sid, title_ar=hit.get("title_ar"),
            agency=hit.get("provider_en"), score=round(float(hit.get("score", 0.0)), 3),
            verification_status=hit.get("verification_status", "unknown"),
            intent_id=service_intent(sid) if plannable else None,
            catalog_only=hit.get("verification_status") in ("catalog_only", "stale") or not plannable,
        )

    def _resolve(self, clause: str, query: str, action: Optional[str]) -> DetectedIntent:
        def credible(h):
            return h["score"] >= MIN_SCORE and self._credible(query, f"{h.get('title_en') or ''} {h.get('title_ar') or ''}")
        hits = [h for h in self.kb.search_services(query, SEARCH_FILTER, 6) if credible(h)]
        candidates = [c for c in (self._candidate(h) for h in hits) if c.intent_id]
        if not candidates:
            # Distinguish "only a directory entry exists" from "nothing found at all".
            loose = [h for h in self.kb.search_services(query, None, 3) if credible(h)]
            if loose:
                listed = [self._candidate(h) for h in loose]
                return DetectedIntent(clause, query, "catalog_only", listed, None, 0.0, action)
            return DetectedIntent(clause, query, "unsupported", [], None, 0.0, action)
        top = candidates[0]
        runner = candidates[1].score if len(candidates) > 1 else 0.0
        margin = top.score - runner
        confidence = round(max(0.3, min(0.9, 0.5 + margin / 0.3)), 2)
        if margin >= CLEAR_MARGIN:
            return DetectedIntent(clause, query, "resolved", candidates[:3], top, confidence, action)
        options = [c for c in candidates if top.score - c.score <= OPTION_WINDOW][:3]
        return DetectedIntent(clause, query, "ambiguous", options, None, confidence, action)

    @staticmethod
    def _dedupe(intents: list[DetectedIntent]) -> list[DetectedIntent]:
        seen, out = set(), []
        for intent in intents:
            key = intent.selected.service_id if intent.selected else tuple(c.service_id for c in intent.candidates) or intent.clause
            if key in seen:
                continue
            seen.add(key)
            out.append(intent)
        return out

    def _facts(self, text: str) -> dict[str, Any]:
        facts = {}
        for pattern, fact_id, value in FACT_PATTERNS:
            if re.search(pattern, text, re.I) and self.provider.get_fact_definition(fact_id) is not None:
                facts[fact_id] = value
        return facts

    @staticmethod
    def _entities(text: str) -> dict[str, list[str]]:
        found = {name: sorted({m.group(0) for m in re.finditer(p, text, re.I)}) for name, p in ENTITY_PATTERNS.items()}
        found = {k: v for k, v in found.items() if v}
        action = _action(text)
        if action:
            found["action"] = [action]
        return found
