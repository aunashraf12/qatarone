"""Canonical service matching: everyday wording (EN/AR/mixed) -> knowledge-base service IDs.

Two layers, both deterministic and inspectable:

1. ``data/curation/intent_catalog.json`` routes common goals and life events to
   canonical service IDs (object x action, plus multi-service life events).
2. Anything else goes to the bilingual KB search, guarded by a *relevance gate*
   so that an unrelated query is reported as unsupported instead of returning
   whatever happened to rank first.

Nothing here states a requirement; it only decides WHICH official records the
rest of the pipeline reads.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from knowledge_base.textutil import fold_arabic, has_arabic, tokenize

CATALOG_FILE = Path(__file__).parent / "data" / "curation" / "intent_catalog.json"
SEARCH_FILTER = {"current_only": True, "min_verification": "source_extracted"}

# Patterns run on lower-cased, Arabic-folded text (ة->ه, أإآ->ا, ى->ي).
OBJECTS: list[tuple[str, str]] = [
    ("health_card", r"health card|medical card|hamad card|بطاق[هت]\w{0,2} (ال)?صحي|البطاقه الصحيه"),
    ("health_center", r"health cent(er|re)|phcc (clinic|cent)|(change|switch) (my )?clinic|مركز\w{0,2} (ال)?صحي"),
    ("driving_license", r"driv(ing|er'?s?) licen[cs]e|licen[cs]e to drive|رخص[هت]\w{0,2} (ال)?(قياده|سواقه|سياقه)|ليسن"),
    ("vehicle_transfer", r"transfer (of )?(the |my )?(car |vehicle )?ownership|ownership transfer|(bought|sold|buy|buying|sell|selling) (a |my |the )?(used |second[- ]hand )?(car|vehicle)|نقل ملكي"),
    ("vehicle_registration", r"istimara|estimara|(car|vehicle) (registration|licen[cs]ing)|registration (of|for) (my |the |a )?(new )?(car|vehicle)|regist(er|ering) (my|a|the) (new )?(car|vehicle)|استمار|ترخيص (ال)?(مركب|سيار)|تسجيل (ال)?(مركب|سيار)"),
    ("traffic_violations", r"traffic (fines?|violations?|tickets?)|\b(fines?|violations?)\b|مخالف|غرام"),
    ("national_address", r"national address|العنوان الوطني|عنوان\w{0,2} الوطني"),
    ("kahramaa", r"kahramaa|electricity|utilit(y|ies)|كهرماء|كهرباء"),
    ("lease", r"(lease|tenancy|rental|rent) (contract|agreement)|عقد (ال)?ايجار"),
    ("police_clearance", r"police clearance|good conduct|criminal record|حسن (ال)?سير"),
    ("commercial_registration", r"commercial regist(er|ration)|\bcr\b|سجل\w{0,2} (ال)?تجاري"),
    ("medical_exam", r"medical (exam(ination)?|test|check ?up|commission)|فحص (ال)?طبي"),
    ("family_visa", r"family (visit )?visa|تاشيره (ال)?عائلي|زياره عائلي"),
    ("qid", r"\bq\.?\s?id\b|qatar(i)? id\b|residence permit|residency( permit| card)?|\brp\b|iqama|\bid card\b|اقام[هت]|بطاق[هت]\w{0,2} (ال)?شخصي|(ال)?هوي[هت]"),
]
EVENTS: list[tuple[str, str]] = [
    ("family_sponsorship", r"sponsor(ing|ship)? (for )?(my |of )?(wife|husband|spouse|famil|child|kids|son|daughter|parents)|family sponsorship|sponsor my family|bring(ing)? (over )?my (wife|husband|spouse|family|children|kids|parents)|family residen(ce|cy)|(استقدام|كفاله|اجيب|احضار|اكفل).{0,20}(زوج|عائل|عيال|اولاد|اهل|اسر)"),
    ("start_business", r"(start|open|launch|set ?up|establish|register|form)(ing)? (a |my |an |our )?(new |small )?(business|company|shop|store|startup|llc|restaurant|cafe)|business (registration|set-?up)|company (registration|formation)|(افتح|فتح|تاسيس|اسجل|تسجيل|ابدا) .{0,12}(شركه|مشروع|محل|نشاط)"),
    ("relocate_work", r"(relocat|mov)(e|ing|ed) to (qatar|doha)|(new|a) job in (qatar|doha)|just (arrived|landed|moved)|arriv(e|ed|ing) in (qatar|doha)|(coming|came) to (qatar|doha) (for|to) work|(انتقل|انتقال|جاي|قادم|وصلت|جيت)\w{0,3} .{0,15}(قطر|الدوحه)"),
    ("move_home", r"mov(e|ing|ed) (in)?to (a |an |my |our )?(new )?(rented |rental )?(apartment|flat|villa|house|home|place|compound)|mov(e|ing|ed) (home|house|apartments?|flats?)|(my |a |our )new (apartment|flat|villa|home|house)|rent(ed|ing) (a |an )?(new )?(apartment|flat|villa|house)|chang(e|ing|ed) (my )?(residence|home)|(انتقل|انتقال|نقل)\w{0,3} .{0,25}(شقه|بيت|منزل|سكن|فيلا)|سكن جديد|شقه جديده|بيت جديد"),
]
# First match wins, so the specific verbs come before the weak "new".
ACTIONS: list[tuple[str, str]] = [
    ("replace", r"\blost\b|stolen|damaged|replac|ضاع|ضايع|فقد|مفقود|تالف|بدل فاقد|انسرق"),
    ("renew", r"renew|expir|extend|\b(ran|run|running) out\b|lapsed|تجديد|اجدد|نجدد|يجدد|تجدد|جدد|منتهي|انته"),
    ("transfer", r"transfer|نقل"),
    ("pay", r"\bpay|دفع|سداد"),
    ("update", r"update|change|switch|modify|تغيير|تحديث|تعديل|اغير|احدث"),
    ("new", r"\bnew\b|apply for|\bget\b|\bissue|first|obtain|\bregister(ing)?\b|اصدار|اطلع|استخرج|جديد|تسجيل"),
]
REMOVAL = r"(don'?t|do not|no longer|not) (need|want)|forget( about)?|\bremove\b|\bdrop\b|\bcancel\b|\bskip\b|never ?mind|^\s*not\b|instead of|مش محتاج|لا احتاج|ما ابغ[يى]|ما ابي|الغ|احذف|شيل|بدون"
CLAUSE_SPLIT = r"[,;.!?،؛\n]|\b(?:and|also|plus|then|but|as well as)\b|&|\s+و(?=ال|[ء-ي]{3,})"
#: Words that carry no service meaning for the relevance gate (beyond the tokenizer's stop list).
FILLER = set("""help like would could should get getting know tell about with some thing things also just now today soon new old
have has had am was were not no yes there here what which who when where why any all one two thanks thank hello hi hey
doha qatari going go make making take taking use using looking look find""".split())

#: A clause that reports what the user already has/holds is a FACT, not a request.
STATEMENT = r"\bi (already |do |don'?t |do not |still )?have\b|\bi'?ve (already )?got\b|\bi hold\b|\b(is|are) (still |already |not |now |currently )?(valid|done|active|registered)\b|عندي|لدي|ما عندي|ساري"
_STATEMENT = re.compile(STATEMENT)
_OBJ = [(k, re.compile(p)) for k, p in OBJECTS]
# "I moved to Lusail": a move within Qatar named only by district. Weaker than EVENTS: it starts the move-home
# journey only when the message names no specific service (so "...and update my National Address" stays one task).
_MOVED_TO_AREA = re.compile(r"\bmov(e|ing|ed) to (lusail|the pearl|west bay|al wakrah|wakrah|al khor|al rayyan|rayyan|msheireb"
                            r"|al sadd|al waab|al gharrafa|umm salal|al daayen)\b")
_EVT = [(k, re.compile(p)) for k, p in EVENTS]
_ACT = [(k, re.compile(p)) for k, p in ACTIONS]
_REMOVAL = re.compile(REMOVAL)
_SPLIT = re.compile(CLAUSE_SPLIT)


def normalize(text: str) -> str:
    return fold_arabic((text or "").lower()).replace("’", "'")


def detect_language(text: str) -> str:
    arabic = len(re.findall(r"[؀-ۿ]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    if arabic and latin and min(arabic, latin) / max(arabic, latin) > 0.25:
        return "mixed"
    return "ar" if arabic > latin else "en"


@lru_cache(maxsize=1)
def catalog() -> dict[str, dict]:
    data = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    return {g["id"]: g for g in data["goals"]}


def catalog_for_object(obj: str) -> list[dict]:
    return [g for g in catalog().values() if g.get("object") == obj]


def _kb():
    from knowledge import get_knowledge_base
    return get_knowledge_base()


def service_usable(service_id: str) -> bool:
    """True when the journey engine has a current, source-backed record for this ID."""
    from journey_engine.knowledge_provider import knowledge_catalog
    return knowledge_catalog().get_service(service_id) is not None


# --------------------------------------------------------------------------- offline mention detection
def find_mentions(message: str) -> dict[str, list]:
    """Deterministic multi-intent detection.

    Returns ``{"goals": [mention...], "removals": [mention...]}`` where a mention is
    ``{"catalog_id": str}``, ``{"object": str, "options": [catalog ids]}`` (action unclear) or
    ``{"query": str}`` (free text for KB search).
    """
    text = normalize(message)
    goals: list[dict] = []
    removals: list[dict] = []
    seen: set[str] = set()

    def add(target: list, mention: dict) -> None:
        key = json.dumps(mention, sort_keys=True)
        if key not in seen:
            seen.add(key)
            target.append(mention)

    clauses = [c for c in _SPLIT.split(text) if c and c.strip()]
    parsed = []
    for clause in clauses:
        objects = [k for k, rx in _OBJ if rx.search(clause)]
        if "health_card" in objects or "health_center" in objects:
            # "بطاقة" / "card" inside a health phrase must not also read as a QID.
            if not re.search(r"\bq\.?\s?id\b|qatar(i)? id|residen|iqama|اقام|شخصي|هوي", clause):
                objects = [o for o in objects if o != "qid"]
        if "vehicle_transfer" in objects and "vehicle_registration" in objects and not re.search(r"istimara|استمار|registration", clause):
            objects.remove("vehicle_registration")
        events = [k for k, rx in _EVT if rx.search(clause)]
        action = next((k for k, rx in _ACT if rx.search(clause)), None)
        removal = bool(_REMOVAL.search(clause))
        if _STATEMENT.search(clause) and action is None and not removal:
            objects = []      # "I already have a valid QID" states a fact; facts.py reads it
        parsed.append({"clause": clause, "objects": objects, "events": events, "action": action, "removal": removal})
    # A verb stated once applies to neighbouring objects: "renew my QID and health card".
    for i, item in enumerate(parsed):
        if item["objects"] and not item["action"]:
            before = next((p["action"] for p in reversed(parsed[:i]) if p["action"] and p["objects"]), None)
            after = next((p["action"] for p in parsed[i + 1:] if p["action"] and p["objects"]), None)
            item["action"] = before or after
    event_objects = {"move_home": {"national_address", "kahramaa", "lease"}, "relocate_work": {"medical_exam"},
                     "family_sponsorship": {"family_visa"}, "start_business": set()}
    if not any(p["objects"] or p["events"] for p in parsed):
        for item in parsed:
            if _MOVED_TO_AREA.search(item["clause"]):
                item["events"] = ["move_home"]
    all_events = {e for item in parsed for e in item["events"]}
    covered = set().union(*(event_objects[e] for e in all_events)) if all_events else set()
    for item in parsed:
        target = removals if item["removal"] else goals
        for event in item["events"]:
            add(target, {"catalog_id": f"event.{event}"})
        for obj in item["objects"]:
            if obj in covered and not item["removal"]:
                continue        # already part of the life event mentioned in the same message
            options = catalog_for_object(obj)
            match = next((g for g in options if g["action"] == item["action"]), None)
            if match is None and len(options) == 1:
                match = options[0]
            if match is None and item["removal"]:
                for g in options:
                    add(removals, {"catalog_id": g["id"]})
            elif match is not None:
                add(target, {"catalog_id": match["id"]})
            else:
                add(target, {"object": obj, "options": [g["id"] for g in options]})
    if not goals and not removals:
        # A bare "my card" / "my licence" is a real request, just an unclear one: offer the likely meanings.
        if re.search(r"\bcard\b|بطاق", text):
            add(goals, {"object": "card", "options": ["qid.renew", "qid.replace", "health_card.renew", "health_card.new"]})
        elif re.search(r"\blicen[cs]e\b|رخص", text):
            add(goals, {"object": "license", "options": ["driving_license.renew", "driving_license.new",
                                                         "vehicle_registration.renew"]})
    return {"goals": goals, "removals": removals}


# --------------------------------------------------------------------------- KB search with a relevance gate
def content_tokens(query: str) -> list[str]:
    return [t for t in dict.fromkeys(tokenize(query)) if t not in FILLER and len(t) > 1 and not t.isdigit()]


def _title_tokens(service) -> set[str]:
    parts = [service.title_en or "", service.title_ar or "", *service.alt_names, *service.search_terms]
    return set(tokenize(" ".join(parts), drop_stop=False))


def search(query: str, limit: int = 4, include_unverified_listings: bool = False) -> list[dict]:
    """Gated KB search. Each hit: ``{service_id, title, provider, coverage, score, verification_status}``.

    ``coverage`` is the share of the query's meaningful words (or their curated synonyms) found in the
    service's title/search terms. Hits below 0.6 are dropped: they are lexical accidents, not matches.
    """
    kb = _kb()
    tokens = content_tokens(query)
    if not tokens:
        return []
    flt = None if include_unverified_listings else SEARCH_FILTER
    hits = kb.search_services(query, flt, limit=12)
    out = []
    for h in hits:
        service = kb.services[h["service_id"]]
        title = _title_tokens(service)
        covered = sum(1 for t in tokens if t in title)
        coverage = covered / len(tokens)
        if coverage < 0.7:
            continue
        out.append({"service_id": h["service_id"], "title": service.title_en or service.title_ar,
                    "title_ar": service.title_ar, "provider": service.provider_en, "coverage": round(coverage, 2),
                    "score": h["score"], "verification_status": service.verification_status.value,
                    "current": service.lifecycle.in_current_portal is not False})
    out.sort(key=lambda r: (-r["coverage"], -r["score"]))
    return out[:limit]


def resolve_query(query: str) -> dict[str, Any]:
    """Free text -> ``{"status": resolved|ambiguous|listing_only|unsupported, ...}``."""
    hits = [h for h in search(query) if service_usable(h["service_id"])]
    if hits:
        top = hits[0]
        clear = top["coverage"] >= 0.99 and (len(hits) == 1 or hits[1]["coverage"] < top["coverage"]
                                             or top["score"] - hits[1]["score"] >= 0.08)
        if clear:
            return {"status": "resolved", "service_ids": [top["service_id"]], "label": top["title"]}
        return {"status": "ambiguous", "options": [{"service_id": h["service_id"], "label": h["title"],
                                                    "provider": h["provider"]} for h in hits[:3]]}
    listing = [h for h in search(query, include_unverified_listings=True) if not service_usable(h["service_id"])]
    if listing and listing[0]["coverage"] >= 0.99:
        top = listing[0]
        return {"status": "listing_only", "service_id": top["service_id"], "label": top["title"]}
    return {"status": "unsupported"}


def label_for(catalog_id: str, lang: str = "en") -> str:
    goal = catalog().get(catalog_id)
    if not goal:
        return catalog_id
    return goal["label_ar"] if lang == "ar" and goal.get("label_ar") else goal["label_en"]
