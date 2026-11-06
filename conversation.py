"""The conversational pipeline.

    user message
      -> understand()            Qwen structured extraction, or the labelled offline rules
      -> canonical matching      matching.py (intent catalog + gated KB search)
      -> context update          goals, facts, corrections, choices
      -> graph recalculation     journey.py over journey_engine (strict policy)
      -> execution.advance()     safe internal steps
      -> clarification planning  journey.questions_to_ask()
      -> grounded draft          composed here from knowledge-base records only
      -> write_reply()           Qwen rewords the draft; kept only if every official detail survived

The model UNDERSTANDS the message and WORDS the reply. It is never the source of a requirement, step or
fee: those come from knowledge-base records in the draft, and a rewrite that changes a link, number,
service name or quoted official text is discarded in favour of the draft. ``state["ai"]`` records, per
turn, who understood the message (``understanding``) and who wrote the reply (``reply``).
"""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from typing import Any, Optional

import workflow_execution as execution
import facts as F
import journey
import llm
import matching
import storage
import web_rag

MAX_HISTORY = 80
SUGGESTIONS = ("renewing a QID, health card or driving licence, vehicle registration, moving home, "
               "sponsoring family or registering a business")

QUESTION_PATTERNS = [
    ("fees", r"how much|\bcost|\bfees?\b|\bprice|كم (ال)?(تكلف|رسوم|سعر)|رسوم"),
    ("documents", r"(what|which) (documents|papers)|what do i need|documents (do i|required|needed)|required documents|المستندات|الاوراق|وش احتاج|ماذا احتاج"),
    ("time", r"how long|processing time|how many days|كم (يوم|ياخذ|يستغرق)|المده"),
    ("steps", r"how (do|can) i|how to\b|what are the steps|procedure|الخطوات|كيف (اقدم|اسوي|اجدد)"),
    ("next", r"what('?s| is) next|what now|next step|what should i do|where do i start|وش التالي|الخطوه التاليه|ماذا بعد"),
    ("status", r"\bstatus\b|\bprogress\b|where am i|summary|وين وصلت|الحاله"),
]
COMMAND_PATTERNS = [
    ("reset", r"^(start over|new journey|reset|restart|ابدا من جديد|رحله جديده)\b"),
    ("paid", r"\bi('?ve| have)? (already )?paid\b|payment (is )?done|دفعت"),
    ("done", r"\bi('?ve| have)? (already )?(done|completed|submitted|finished) (it|this|that)\b|^(done|submitted|completed)[.! ]*$|خلصت|قدمت الطلب"),
    ("approve", r"^(approve|approved|i approve|go ahead|looks good|looks right|confirm|موافق|اعتمد)\b"),
    ("skip", r"^(skip|skip it|skip this|تخطي)\b"),
]
_Q = [(k, re.compile(p)) for k, p in QUESTION_PATTERNS]
_C = [(k, re.compile(p)) for k, p in COMMAND_PATTERNS]
_GREETING = re.compile(r"^(hi|hello|hey|good (morning|afternoon|evening)|salam|السلام عليكم|مرحبا|هلا|اهلا)\b[\s!.,]*$")
_THANKS = re.compile(r"^(thanks|thank you|thx|great|perfect|ok|okay|cool|شكرا|مشكور|تمام)\b[\s!.,]*$")

SYSTEM_PROMPT = """You are the language-understanding component of QatarOne, an assistant for Qatar government services.
You do NOT answer the user and you NEVER state requirements, fees or advice. You convert the user's latest message into ONE JSON object.

Keys (all required):
"language": "en" | "ar" | "mixed"
"goals": array, one entry per distinct government service the user ASKS FOR in this message. Each entry is
  {"catalog_id": an id from CATALOG or null, "object": null, "search_query": null}.
  - A verb applies to every object it governs: "renew my QID and health card" is two goals.
  - Use an "event.*" id when the user describes a life event in general terms.
  - If no catalog id fits, set "search_query" to a short English phrase in official service vocabulary.
  - If the user names a document but not what to do with it, set "object" to one of
    "qid","health_card","driving_license","vehicle_registration","card","license" and leave the rest null.
  - Do not repeat anything already in CURRENT_GOALS unless the user is changing it.
"remove_goals": array of catalog ids from CURRENT_GOALS the user no longer wants or is correcting away from.
"facts": object mapping ids from FACTS to true/false, ONLY for what the user explicitly states about their own
  situation in this message. This includes a yes/no reply to PENDING_QUESTION and corrections of earlier answers.
  Never infer a fact the user did not state.
"unsure": true if the user says they do not know the answer to PENDING_QUESTION, else false.
"choice": 1-based index when the user picks one of PENDING_OPTIONS, else null.
"question": "fees" | "documents" | "steps" | "time" | "next" | "status" | null (what the user asks about their plan).
"command": "reset" | "approve" | "done" | "paid" | "skip" | null.
"smalltalk": "greeting" | "thanks" | null.
Understand English, Arabic (including Gulf dialect) and mixed messages. Reply with the JSON object only."""


def new_state() -> dict:
    return {"v": 1, "journey_key": storage.new_key(), "created_at": journey.now(), "lang": "en", "goals": [], "goal_seq": 0,
            "facts": {}, "fact_sources": {}, "asked": [], "pending": None, "completed": {}, "profile": {}, "documents": [],
            "forms": {}, "execution": {}, "events": [], "history": [], "unsupported": [],
            "ai": {"status": "offline", "category": "no_token"}}


def redact_sensitive(text: str) -> str:
    """Mask identifiers and secrets before text is stored in history or sent to the model."""
    text = re.sub(r"(?i)\b(password|passcode|otp|pin|verification code)\s*(is|[:=])?\s*\S+", r"\1: [REDACTED]", text)
    text = re.sub(r"(?<!\d)\d{11}(?!\d)", "[QID_REDACTED]", text)
    text = re.sub(r"(?<!\d)(?:\+?974[ -]?)?[3567]\d{7}(?!\d)", "[PHONE_REDACTED]", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", text)
    return text


# --------------------------------------------------------------------------- understanding
def _empty(language: str = "en") -> dict:
    return {"language": language, "goals": [], "removals": [], "facts": {}, "unsure": False, "choice": None,
            "question": None, "command": None, "smalltalk": None, "guess": False, "source": "rules"}


def _pending_options(state: dict) -> list[dict]:
    pending = state.get("pending") or {}
    if pending.get("kind") != "choice":
        return []
    goal = next((g for g in state["goals"] if g["id"] == pending.get("goal_id")), None)
    return list(goal.get("options", [])) if goal else []


def _pick_option(message: str, options: list[dict]) -> Optional[int]:
    text = matching.normalize(message)
    m = re.match(r"^\s*(?:option |number |#)?([1-9])\b", text)
    if m and int(m[1]) <= len(options):
        return int(m[1])
    for word, index in (("first", 1), ("second", 2), ("third", 3), ("fourth", 4), ("الاول", 1), ("الثاني", 2), ("الثالث", 3)):
        if re.search(rf"\b{word}\b", text) and index <= len(options):
            return index
    action = next((k for k, rx in matching._ACT if rx.search(text)), None)
    objects = [k for k, rx in matching._OBJ if rx.search(text)]
    scored = []
    for i, option in enumerate(options, 1):
        entry = matching.catalog().get(option.get("catalog_id") or "", {})
        score = (2 if action and entry.get("action") == action else 0) + (2 if entry.get("object") in objects else 0)
        label_tokens = set(matching.content_tokens(option["label"]))
        score += len(label_tokens & set(matching.content_tokens(message)))
        scored.append((score, i))
    scored.sort(reverse=True)
    if scored and scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]
    return None


def understand_offline(state: dict, message: str) -> dict:
    u = _empty(matching.detect_language(message))
    text = matching.normalize(message).strip()
    pending = state.get("pending") or {}
    options = _pending_options(state)
    if options:
        u["choice"] = _pick_option(message, options)
    if _GREETING.match(text):
        u["smalltalk"] = "greeting"
    elif _THANKS.match(text) and pending.get("kind") != "checkpoint":
        u["smalltalk"] = "thanks"
    u["command"] = next((k for k, rx in _C if rx.search(text)), None)
    u["question"] = next((k for k, rx in _Q if rx.search(text)), None)
    if u["choice"] is None:
        mentions = matching.find_mentions(message)
        u["goals"], u["removals"] = mentions["goals"], mentions["removals"]
    pending_facts = pending.get("fact_ids", []) if pending.get("kind") == "facts" else []
    u["facts"] = F.extract_facts(message, pending_facts)
    u["unsure"] = bool(pending_facts) and F.is_unsure(message)
    if pending.get("kind") == "checkpoint" and not u["command"]:
        answer = F.yes_no(message)
        if answer is not None and not u["goals"]:
            u["command"] = "yes" if answer else "no"
    nothing = not (u["goals"] or u["removals"] or u["facts"] or u["question"] or u["command"] or u["smalltalk"]
                   or u["choice"] or u["unsure"])
    if nothing and matching.content_tokens(message):
        u["goals"] = [{"query": message.strip()}]          # last resort: treat the whole message as a search
        u["guess"] = True
    return u


def _validator(state: dict):
    catalog = matching.catalog()
    known_facts = set(F.known_facts())
    current = {g.get("catalog_id") for g in state["goals"]}
    option_count = len(_pending_options(state))

    def validate(data: Any) -> dict:
        if not isinstance(data, dict):
            raise ValueError("top level must be a JSON object")
        u = _empty(data.get("language") if data.get("language") in ("en", "ar", "mixed") else "en")
        goals = data.get("goals") or []
        if isinstance(goals, (str, dict)):
            goals = [goals]
        if not isinstance(goals, list):
            raise ValueError("'goals' must be an array")
        for g in goals[:6]:
            if isinstance(g, str):                       # a bare id or phrase instead of an object
                g = {"catalog_id": g} if g in catalog else {"search_query": g}
            if not isinstance(g, dict):
                continue
            cid, obj, query = g.get("catalog_id"), g.get("object"), g.get("search_query")
            if isinstance(cid, str) and cid in catalog:
                u["goals"].append({"catalog_id": cid})
            elif isinstance(obj, str) and obj in ("card", "license"):
                u["goals"].append({"object": obj, "options": {"card": ["qid.renew", "qid.replace", "health_card.renew", "health_card.new"],
                                                              "license": ["driving_license.renew", "driving_license.new", "vehicle_registration.renew"]}[obj]})
            elif isinstance(obj, str) and matching.catalog_for_object(obj):
                u["goals"].append({"object": obj, "options": [c["id"] for c in matching.catalog_for_object(obj)]})
            elif isinstance(query, str) and query.strip():
                u["goals"].append({"query": query.strip()[:120]})
        removals = data.get("remove_goals") or []
        if not isinstance(removals, list):
            removals = [removals]
        u["removals"] = [{"catalog_id": r} for r in removals if isinstance(r, str) and r in current]
        fact_values = data.get("facts") or {}
        if not isinstance(fact_values, dict):
            fact_values = {}
        u["facts"] = {k: v for k, v in fact_values.items() if k in known_facts and type(v) is bool}
        u["unsure"] = data.get("unsure") is True
        choice = data.get("choice")
        if isinstance(choice, str) and choice.strip().isdigit():
            choice = int(choice)
        u["choice"] = choice if type(choice) is int and 1 <= choice <= option_count else None
        u["question"] = data.get("question") if data.get("question") in ("fees", "documents", "steps", "time", "next", "status") else None
        u["command"] = data.get("command") if data.get("command") in ("reset", "approve", "done", "paid", "skip") else None
        u["smalltalk"] = data.get("smalltalk") if data.get("smalltalk") in ("greeting", "thanks") else None
        return u
    return validate


def understand(state: dict, message: str) -> tuple[dict, llm.LLMResult]:
    """Structured understanding. Uses Qwen when it answers; otherwise the offline rules (and says so)."""
    offline = understand_offline(state, message)
    client = llm.get_client()
    pending = state.get("pending") or {}
    payload = {
        "CATALOG": {k: v["label_en"] for k, v in matching.catalog().items()},
        "FACTS": {f: F.question_for(f) for f in F.known_facts()},
        "CURRENT_GOALS": [g.get("catalog_id") or g["label"] for g in state["goals"]],
        "PENDING_QUESTION": pending.get("fact_ids", []) if pending.get("kind") == "facts" else [],
        "PENDING_OPTIONS": [o["label"] for o in _pending_options(state)],
        "MESSAGE": redact_sensitive(message)[:1500],
    }
    result = client.structured(SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False), _validator(state))
    if not result.ok:
        return offline, result                              # source stays "rules"
    u = result.data
    u["source"] = "model"
    model_empty = not (u["goals"] or u["removals"] or u["facts"] or u["question"] or u["command"] or u["smalltalk"]
                       or u["unsure"] or u["choice"] is not None)
    if model_empty:
        # The model answered but extracted nothing. Explicit, rule-readable signals are still honoured, and
        # the turn is then labelled as understood by the rules. The rules' last-resort guess (search for
        # the whole message) is NOT applied over the model's verdict that nothing was asked for.
        if not offline["guess"] and any(offline[k] for k in ("goals", "removals", "facts", "question", "command",
                                                             "smalltalk", "unsure", "choice")):
            offline["language"] = u["language"]
            return offline, result
        return u, result
    # Deterministic safety net: explicit, rule-readable signals are never lost to a vague model answer.
    helped = False
    if u["choice"] is None and offline["choice"] is not None:
        u["choice"], helped = offline["choice"], True
    for fact, value in offline["facts"].items():
        if fact not in u["facts"]:
            u["facts"][fact], helped = value, True
    if not u["command"] and offline["command"]:
        u["command"], helped = offline["command"], True
    if helped:
        u["source"] = "model+rules"
    return u, result


# --------------------------------------------------------------------------- reply writing
WRITER_PROMPT = """You are QatarOne, an AI assistant that helps people get Qatar government services done. Write the reply the user will read.

You receive JSON with LANGUAGE, the user's MESSAGE and a DRAFT. The DRAFT was assembled from official government records and the user's own plan. It is your ONLY source of facts.

Rules:
- Say what the DRAFT says in a natural, friendly, concise voice, and respond to how the user phrased their MESSAGE. Write in LANGUAGE ("ar" = Arabic, otherwise English).
- Do not copy the DRAFT's sentences stiffly: explain it the way a helpful person would, in plain everyday words and short paragraphs. When a service was just added to the plan, briefly explain what it is, who runs it, where to apply, and what it costs or needs, as far as the DRAFT says. If the DRAFT states the same fact twice, say it once.
- Never add a requirement, document, fee, amount, date, duration, step, eligibility rule, service or link that is not in the DRAFT, and never leave one out. If the DRAFT says something is not published or not found, say so; do not fill the gap.
- Copy unchanged: every Markdown link [text](url), every **bold** name, every number, and any text inside “curly quotation marks”.
- If the DRAFT asks the user a question or lists numbered options, end with the same question and the same options in the same order.
- If the MESSAGE is small talk or asks about you, answer that in one short sentence (you are QatarOne, an AI assistant for Qatar government services, not a government official), then continue with the DRAFT. Do not answer questions unrelated to Qatar government services.
- Never ask for passwords, OTPs, card details or ID numbers.
Output only the reply text in Markdown. No preamble, no JSON, no code fence."""

_URL = re.compile(r"https?://[^\s)\]>\"']+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _facts_of(text: str) -> tuple[set, set]:
    urls = set(_URL.findall(text))
    numbers = {n.rstrip(".,") for n in _NUM.findall(_URL.sub(" ", text).translate(_DIGITS))}
    return urls, numbers


def check_rewrite(draft: str, text: str) -> str:
    """Why ``text`` may not replace ``draft`` ("" = it may). Every official detail must survive unchanged."""
    if not text.strip():
        return "empty"
    if len(text) > 2 * len(draft) + 400:
        return "too_long"
    draft_urls, draft_numbers = _facts_of(draft)
    urls, numbers = _facts_of(text)
    if urls != draft_urls:
        return "links_changed"
    if numbers != draft_numbers:
        return "numbers_changed"
    if any(name not in text for name in re.findall(r"\*\*(.+?)\*\*", draft)):
        return "names_changed"
    if any(quote not in text for quote in re.findall(r"“[^”]+”", draft)):
        return "quotes_changed"
    if redact_sensitive(text) != text:
        return "sensitive"
    return ""


def write_reply(state: dict, message: str, draft: str) -> tuple[str, str]:
    """Let the model word the reply. Returns ``(reply, writer)`` where writer is "model" or "template:<why>"."""
    if os.getenv("QATARONE_AI_REPLIES", "1") == "0":
        return draft, "template:switched_off"
    if redact_sensitive(draft) != draft:
        return draft, "template:private_details"            # never send personal details just to reword them
    client = llm.get_client()
    payload = {"LANGUAGE": state["lang"], "MESSAGE": redact_sensitive(message)[:1500], "DRAFT": draft}
    result = client.chat([{"role": "system", "content": WRITER_PROMPT},
                          {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                         max_tokens=client.config.max_tokens, max_retries=0)
    if not result.ok:
        return draft, f"template:{result.category}"
    text = re.sub(r"(?s)<think>.*?</think>", "", result.text).strip()
    text = re.sub(r"^```(?:markdown|md)?\s*\n(?s:(.*?))\n```$", r"\1", text).strip()
    problem = check_rewrite(draft, text)
    if problem:
        llm.log.warning("reply_rewrite_discarded request_id=%s reason=%s", result.request_id, problem)
        return draft, f"template:{problem}"
    return text, "model"


# --------------------------------------------------------------------------- context update
def _goal_by_catalog(state: dict, catalog_id: str) -> Optional[dict]:
    return next((g for g in state["goals"] if g.get("catalog_id") == catalog_id), None)


def _add_catalog_goal(state: dict, catalog_id: str, notes: dict) -> None:
    entry = matching.catalog()[catalog_id]
    if _goal_by_catalog(state, catalog_id):
        notes["already"].append(matching.label_for(catalog_id, state["lang"]))
        return
    if entry.get("object"):
        for old in [g for g in state["goals"] if matching.catalog().get(g.get("catalog_id") or "", {}).get("object") == entry["object"]
                    or g.get("object") == entry["object"]]:
            state["goals"].remove(old)
            if old.get("status") == "resolved":
                notes["switched"].append((old["label"], matching.label_for(catalog_id, state["lang"])))
    usable = [s for s in entry["service_ids"] if matching.service_usable(s)]
    state["goals"].append({"id": journey.new_goal_id(state), "catalog_id": catalog_id, "label": matching.label_for(catalog_id, state["lang"]),
                           "status": "resolved", "service_ids": usable, "origin": "user"})
    notes["added"].append(matching.label_for(catalog_id, state["lang"]))
    assumed = False
    for fact, value in (entry.get("premises") or {}).items():
        if fact not in state["facts"]:
            state["facts"][fact] = value
            state["fact_sources"][fact] = "assumed for this goal"
            assumed = True
    if assumed:
        notes["premises"].append(entry["premise_text_ar"] if state["lang"] == "ar" else entry["premise_text_en"])


def _apply_mention(state: dict, mention: dict, notes: dict) -> None:
    if "catalog_id" in mention:
        _add_catalog_goal(state, mention["catalog_id"], notes)
        return
    if "options" in mention:
        obj = mention["object"]
        objects = {"card": ("qid", "health_card"), "license": ("driving_license", "vehicle_registration")}.get(obj, (obj,))
        if any(matching.catalog().get(g.get("catalog_id") or "", {}).get("object") in objects or g.get("object") == obj for g in state["goals"]):
            return                                  # they are referring to something already in the plan
        options = [{"catalog_id": c, "label": matching.label_for(c, state["lang"])} for c in mention["options"]]
        state["goals"].append({"id": journey.new_goal_id(state), "object": obj, "label": obj.replace("_", " "),
                               "status": "ambiguous", "options": options, "origin": "user"})
        return
    query = mention["query"]
    resolved = matching.resolve_query(query)
    if resolved["status"] == "resolved":
        sid = resolved["service_ids"][0]
        if sid in journey.journey_service_ids(state):
            notes["already"].append(resolved["label"])
            return
        state["goals"].append({"id": journey.new_goal_id(state), "label": resolved["label"], "status": "resolved",
                               "service_ids": [sid], "origin": "user", "query": query[:120]})
        notes["added"].append(resolved["label"])
    elif resolved["status"] == "ambiguous":
        options = [{"service_id": o["service_id"], "label": o["label"], "provider": o["provider"]} for o in resolved["options"]]
        state["goals"].append({"id": journey.new_goal_id(state), "label": query[:60], "status": "ambiguous", "options": options,
                               "origin": "user", "query": query[:120]})
    elif _web_fallback(state, query, resolved, notes):
        return
    elif resolved["status"] == "listing_only":
        if not any(g.get("listing_id") == resolved["service_id"] for g in state["goals"]):
            state["goals"].append({"id": journey.new_goal_id(state), "label": resolved["label"], "status": "listing_only",
                                   "listing_id": resolved["service_id"], "origin": "user"})
        notes["listing_only"].append(resolved["label"])
    else:
        notes["unsupported"].append(query[:80])
        if query[:80] not in state["unsupported"]:
            state["unsupported"] = (state["unsupported"] + [query[:80]])[-10:]


def _add_web_goal(state: dict, detail: dict, notes: dict, query: str = "") -> None:
    if any(g.get("status") == "web" and g["web"]["id"] == detail["id"] for g in state["goals"]):
        notes["already"].append(detail["title"])
        return
    state["goals"].append({"id": journey.new_goal_id(state), "label": detail["title"], "status": "web", "web": detail,
                           "origin": "user", "query": query[:120]})
    notes["added"].append(detail["title"])
    notes["web"].append(detail)


def _web_fallback(state: dict, query: str, resolved: dict, notes: dict) -> bool:
    """Local RAG was not enough: search official sources live. True when the plan was updated from them."""
    if web_rag.assess(resolved)["sufficient"]:
        return False
    hints = []
    if resolved.get("status") == "listing_only":
        try:
            hints = [journey.service_detail(resolved["service_id"]).get("page_url")]
        except Exception:
            hints = []
    found = web_rag.lookup(query, [h for h in hints if h])
    notes["web_status"] = found["status"]
    if found["status"] != "found":
        return False
    results = found["results"]
    top = results[0]
    # The official index can find a page the local word-matching missed. If that page is one of the reviewed
    # saved records, use the saved record (it carries reviewed prerequisites) and report any fee difference.
    from knowledge_base.textutil import hukoomi_slug, service_id_from_slug
    local_id = service_id_from_slug(hukoomi_slug(top["page_url"]) or "")
    if len(results) == 1 or top["relevance"] > results[1]["relevance"]:
        if matching.service_usable(local_id):
            local = journey.service_detail(local_id)
            if local_id in journey.journey_service_ids(state):
                notes["already"].append(local["title"])
                return True
            state["goals"].append({"id": journey.new_goal_id(state), "label": local["title"], "status": "resolved",
                                   "service_ids": [local_id], "origin": "user", "query": query[:120]})
            notes["added"].append(local["title"])
            live = web_rag.refresh(local)
            notes["web_notes"] += [web_rag.conflict_sentence(c) for c in (live or {}).get("conflicts", [])]
            return True
        _add_web_goal(state, top, notes, query)
        return True
    options = [{"web": r, "label": r["title"], "provider": r["provider"]} for r in results[:3]]
    state["goals"].append({"id": journey.new_goal_id(state), "label": query[:60], "status": "ambiguous", "options": options,
                           "origin": "user", "query": query[:120]})
    notes["web_options"] = True
    return True


def _choose(state: dict, index: int, notes: dict) -> None:
    pending = state.get("pending") or {}
    goal = next((g for g in state["goals"] if g["id"] == pending.get("goal_id")), None)
    if not goal or index > len(goal.get("options", [])):
        return
    option = goal["options"][index - 1]
    state["goals"].remove(goal)
    if option.get("catalog_id"):
        _add_catalog_goal(state, option["catalog_id"], notes)
    elif option.get("web"):
        _add_web_goal(state, option["web"], notes, goal.get("query", ""))
    else:
        state["goals"].append({"id": journey.new_goal_id(state), "label": option["label"], "status": "resolved",
                               "service_ids": [option["service_id"]], "origin": "user"})
        notes["added"].append(option["label"])


def _apply_command(state: dict, command: str) -> Optional[str]:
    point = execution.current(state)
    if point is None:
        return None
    actions = [a for a, _ in point["actions"]]
    wanted = {"approve": ["approve_form", "practice_submit", "docs_ready"], "yes": actions[:1],
              "done": ["official_done", "docs_ready", "paid"], "paid": ["paid"], "skip": ["skip_practice"],
              "no": actions[1:2]}.get(command, [])
    action = next((a for a in wanted if a in actions), None)
    return execution.perform(state, action) if action else None


def update_context(state: dict, u: dict) -> dict:
    notes = _blank_notes()
    if u["language"] in ("en", "ar"):
        state["lang"] = u["language"]
    elif u["language"] == "mixed":
        state["lang"] = "en"
    if u["choice"]:
        _choose(state, u["choice"], notes)
    for removal in u["removals"]:
        goal = _goal_by_catalog(state, removal.get("catalog_id", ""))
        if goal:
            state["goals"].remove(goal)
            notes["removed"].append(goal["label"])
    for mention in u["goals"]:
        _apply_mention(state, mention, notes)
    for fact, value in u["facts"].items():
        previous = state["facts"].get(fact)
        if previous is not None and previous != value:
            notes["corrected"].append(fact)
        elif previous is None:
            notes["learned"].append(fact)
        state["facts"][fact] = value
        state["fact_sources"][fact] = "you said"
    pending = state.get("pending") or {}
    if u["unsure"] and pending.get("kind") == "facts":
        notes["unsure"] = True
    notes["effects"] = journey.apply_fact_effects(state) if state["goals"] else []
    if u["command"] and u["command"] != "reset":
        notes["action"] = _apply_command(state, u["command"])
    return notes


# --------------------------------------------------------------------------- reply composition
def _join(items: list[str], lang: str = "en") -> str:
    items = [f"**{i}**" for i in items]
    word = " و" if lang == "ar" else " and "
    return items[0] if len(items) == 1 else ("، " if lang == "ar" else ", ").join(items[:-1]) + word + items[-1]


def _link(detail: dict) -> str:
    return f" ([official page]({detail['page_url']}))" if detail.get("page_url") else ""


def _why(view: dict) -> str:
    item = (view["blockers"] or view["needs"] or [None])[0]
    if not item:
        return ""
    quote = next((s for s in item["sources"] if s.get("quote")), None)
    text = item["text"].split(": ", 1)[-1] if item["text"].startswith(("Requirement is not met", "Prerequisite")) else item["text"]
    if quote:
        return f"{text} The official text says: “{quote['quote'].strip()}” ([source]({quote['url']}))."
    return text


OPEN = ("ready", "in_progress", "waiting_you")


def _plan_lines(views: list[dict], before: Optional[dict] = None, lang: str = "en") -> list[str]:
    """Sentences for tasks whose status changed this turn (``before`` = task id -> previous status)."""
    before = before if before is not None else {}
    lines = []

    def changed(view: dict) -> bool:
        old = before.get(view["id"])
        new = view["status"]
        return old != new and not (old in OPEN and new in OPEN)

    def name(view: dict) -> str:
        return (view["detail"].get("title_ar") or view["title"]) if lang == "ar" else view["title"]

    by_id = {v["id"]: v for v in views}
    unlocked = [name(v) for v in views if v["status"] in OPEN and before.get(v["id"]) not in (None, *OPEN) and changed(v)]
    if unlocked:
        lines.append(AR["start"].format(items=_join(unlocked[:4], "ar")) if lang == "ar" else
                     ("You can now start " if len(unlocked) > 1 else "You can now start on ") + _join(unlocked[:4]) + ".")
    for view in views:
        if not changed(view):
            continue
        if view["status"] == "after" and view["after_ids"]:
            firsts = [name(by_id[i]) for i in view["after_ids"][:2] if i in by_id]
            lines.append(AR["after"].format(b=name(view), a=firsts[0]) if lang == "ar" else f"**{name(view)}** comes after {_join(firsts)}.")
        elif view["status"] == "blocked":
            lines.append(AR["blocked"].format(t=name(view)) if lang == "ar" else f"**{name(view)}** is on hold: {_why(view)}")
    return lines


def _targets(state: dict, message: str, views: list[dict]) -> list[dict]:
    text = matching.normalize(message)
    objects = [k for k, rx in matching._OBJ if rx.search(text)]
    if objects:
        picked = []
        for view in views:
            for goal in state["goals"]:
                entry = matching.catalog().get(goal.get("catalog_id") or "", {})
                if entry.get("object") in objects and view["id"] in goal.get("service_ids", []):
                    picked.append(view)
        if picked:
            return picked[:3]
    open_views = [v for v in views if v["status"] != "done"]
    return (open_views or views)[:3]


def answer_question(state: dict, topic: str, message: str, views: list[dict]) -> str:
    if not views:
        return "Tell me what you need to get done first, and I'll look up the official details."
    if topic == "status":
        p = execution.progress(state, views)
        return (f"{p['completed']} of {p['total']} steps are completed ({p['user_reported']} reported by you, {p['already_done']} already done, "
                f"{p['externally_verified']} confirmed by an agency). {p['simulated']} had a practice run only.")
    if topic == "next":
        point = execution.current(state, views)
        return point["prompt"] if point else (" ".join(_plan_lines(views, {}, state["lang"])) or "Everything in your plan is completed.")
    out = []
    for view in _targets(state, message, views):
        d = view["detail"]
        lead, extra = "", ""
        field = web_rag.TOPIC_FIELD.get(topic, "steps")
        covered = d["documents"] or d["other_requirements"] if topic == "documents" else d.get(field)
        if d.get("conflicts") and topic == "fees":
            out.append(f"**{d['title']}**: " + " ".join(web_rag.conflict_sentence(c) for c in d["conflicts"]))
            continue
        if not covered and d.get("verification") != "web_live":
            # Coverage gap: the saved record does not say. Check the service's own official page, live.
            live = web_rag.refresh(d)
            if live is not None:
                if live.get(field):
                    d = dict(d, **{field: live[field]}, page_url=live["page_url"])
                    lead = f"my saved record doesn't include this, so I checked the official page (retrieved {live['verified_on']}): "
                else:
                    lead = f"I checked the official page as well (retrieved {live['verified_on']}); "
                extra = "".join(" " + web_rag.conflict_sentence(c) for c in live.get("conflicts", []))
        if topic == "fees":
            body = d["fees"] or "the official page does not publish a fee, so I can't quote one."
        elif topic == "time":
            body = d["processing_time"] or "the official page does not publish a processing time."
        elif topic == "documents":
            items = d["documents"] + [r for r in d["other_requirements"] if r not in d["documents"]]
            body = ("; ".join(items[:6]) + ".") if items else "the official page does not list required documents."
        else:
            body = (" ".join(f"{i}. {s}" for i, s in enumerate(d["steps"][:5], 1))) if d["steps"] else "the official page does not publish step-by-step instructions."
        out.append(f"**{d['title']}**: {lead}{body}{_link(d)}{extra}")
    return "\n\n".join(out)


def _question_text(state: dict, fact_ids: list[str], views: list[dict]) -> str:
    lang = state["lang"]
    questions = [F.question_for(f, lang) for f in fact_ids]
    if lang == "ar":
        return " ".join(questions)
    reason = ""
    order_view = next((v for v in views if fact_ids[0] in v["order_facts"]), None)
    if order_view:
        doc = next((F.DOC_TYPES[t]["label"] for t in order_view["detail"]["doc_types"]
                    if F.DOC_TYPES[t]["state"] and F.fact_id(F.DOC_TYPES[t]["state"]) == fact_ids[0]), None)
        reason = (f" “{order_view['title']}” lists your {doc} among its documents, so this decides which goes first." if doc
                  else f" “{order_view['title']}” depends on it, so this decides which goes first.")
    if len(questions) == 1:
        return questions[0] + reason
    return questions[0] + " And " + questions[1][0].lower() + questions[1][1:]


def _choice_text(goal: dict, lang: str) -> str:
    labels = [o["label"] for o in goal["options"]]
    if lang == "ar":
        return "ماذا تريد بالتحديد؟ " + " ".join(f"{i}) {l}" for i, l in enumerate(labels, 1))
    obj = {"qid": "your QID", "health_card": "your health card", "driving_license": "your driving licence",
           "vehicle_registration": "the vehicle registration", "card": "which card", "license": "which licence"}.get(goal.get("object") or "")
    lead = f"What do you need to do with {obj}?" if obj and goal.get("object") not in ("card", "license") else "Which of these do you mean?"
    return lead + " " + " ".join(f"**{i}.** {l}" for i, l in enumerate(labels, 1))


AR = {
    "added": "تمام، أضفت إلى خطتك: {items}. كل خطوة مرتبطة بمصدرها الرسمي.",
    "unsupported": "لم أجد خدمة حكومية رسمية مطابقة لـ«{q}» في البيانات التي أعتمد عليها، ولن أخمّن. أستطيع المساعدة في تجديد الإقامة أو البطاقة الصحية أو رخصة القيادة، استمارة المركبة، الانتقال لسكن جديد، استقدام العائلة أو تأسيس نشاط تجاري.",
    "start": "يمكنك البدء الآن في: {items}.",
    "after": "«{b}» تأتي بعد «{a}».",
    "blocked": "«{t}» متوقفة حالياً لوجود متطلب رسمي لم يكتمل.",
    "hello": "أهلاً بك. أخبرني بما تريد إنجازه من المعاملات الحكومية في قطر وسأرتب لك الخطوات مع مصادرها الرسمية.",
}


def _overview(view: dict, lang: str, brief: bool = False) -> str:
    """One short paragraph explaining a service that was just added, using only its official record."""
    d = view["detail"]
    if lang == "ar":
        bits = [f"**{d.get('title_ar') or d['title']}**" + (f" ({d['provider']})" if d.get("provider") else "") + "."]
        if d.get("fees"):
            bits.append(f"الرسوم حسب الصفحة الرسمية: {d['fees']}.")
        return " ".join(bits) + _link(d)
    summary = re.split(r"(?<=[.!?])\s", (d.get("summary") or "").strip(), maxsplit=1)[0][:260]
    bits = [f"**{d['title']}**" + (f" is a {d['provider']} service." if d.get("provider") else ".")]
    if summary:
        bits.append(summary if summary.endswith((".", "!", "?")) else summary + ".")
    if d.get("channels"):
        bits.append(f"You apply through {' or '.join(d['channels'][:2])}.")
    if d.get("fees"):
        bits.append(d["fees"] if d["fees"].startswith("The official page") else f"Official fee: {d['fees'].rstrip('.')}.")
    bits.extend(web_rag.conflict_sentence(c) for c in d.get("conflicts", []))
    if d.get("documents") and not brief:
        more = len(d["documents"]) - 3
        bits.append("Documents listed: " + "; ".join(x.rstrip(".") for x in d["documents"][:3])
                    + (f" and {more} more (see the Plan tab)." if more > 0 else "."))
    if d.get("processing_time") and not brief:
        bits.append(d["processing_time"].rstrip(".") + ".")
    return " ".join(bits) + _link(d)


def _title(view: dict, lang: str) -> str:
    return (view["detail"].get("title_ar") or view["title"]) if lang == "ar" else view["title"]


def compose_reply(state: dict, u: dict, notes: dict, views: list[dict], message: str, pending: Optional[dict],
                  before: Optional[dict] = None) -> str:
    lang = state["lang"]
    parts: list[str] = []
    if u["smalltalk"] == "greeting" and not state["goals"]:
        return AR["hello"] if lang == "ar" else ("Hello! Tell me what you need to get done with Qatar government services, in your own words. "
                                                 "For example: “I need to renew my QID and health card.”")
    if notes["unsupported"]:
        q = notes["unsupported"][0]
        searched = {"not_found": " A live search of the official government portal found no matching service page either.",
                    "unavailable": " I also tried the official government portal just now, but couldn't reach it, so I can't "
                                   "rule out that the service exists."}.get(notes["web_status"], "")
        parts.append(AR["unsupported"].format(q=q) if lang == "ar" else
                     f"I couldn't find an official Qatar government service matching “{q}” in the records I work from, so I won't guess."
                     f"{searched} I can help with things like {SUGGESTIONS}.")
    for label in notes["listing_only"]:
        parts.append(f"There is a catalogue listing called “{label}”, but none of my sources has a current official page describing the procedure. "
                     "I can't give you verified steps for it, so I've left it out of your plan.")
    if notes["switched"]:
        old, new = notes["switched"][0]
        parts.append(f"Understood, switched from **{old}** to **{new}**.")
    elif notes["added"]:
        if lang == "ar":
            parts.append(AR["added"].format(items=_join(notes["added"], "ar")))
        elif len(notes["added"]) == 1 and len(views) > 1 and len(state["goals"]) == 1:
            parts.append(f"Got it: {_join(notes['added'])}. That involves {len(views)} official services, which I've laid out in order.")
        else:
            parts.append(f"Got it: {_join(notes['added'])}. " + ("Both are" if len(notes["added"]) == 2 else "It's" if len(notes["added"]) == 1 else "They're")
                         + " in your plan with the official sources.")
    for detail in notes["web"]:
        when = (f"from the copy retrieved on {detail['verified_on']}" if detail.get("cache") in ("hit", "stale")
                else f"just now (retrieved {detail['verified_on']})")
        parts.append(f"That wasn't in my saved records, so I looked it up on the official government portal {when}. "
                     "It's a live page I haven't reviewed, so check it before you apply.")
    if notes["web_options"]:
        parts.append("That wasn't in my saved records, so I searched the official government portal and found more than one matching service.")
    parts.extend(notes["web_notes"])
    if (notes["added"] or notes["switched"]) and before is not None:
        # explain, in the chat, what was just put in the plan (not only in the side panel)
        new = [v for v in views if v["id"] not in before][:3]
        parts.extend(_overview(v, lang, brief=len(new) > 1) for v in new)
    if notes["removed"]:
        parts.append(f"Removed {_join(notes['removed'])} from your plan.")
    busy = notes["added"] or notes["corrected"] or notes["learned"] or notes["removed"] or notes["action"] or u["question"]
    if notes["already"] and not busy:
        parts.append(f"{_join(notes['already'])} is already in your plan.")
    parts.extend(notes["premises"])
    if notes["corrected"]:
        parts.append("Thanks for the correction, I've updated your plan.")
    if notes["unsure"]:
        parts.append("No problem, we can come back to that. I'll keep that step marked as needing the detail.")
    parts.extend(notes["effects"])
    if notes["action"]:
        parts.append(notes["action"])
    if u["question"] and u["question"] != "next":
        parts.append(answer_question(state, u["question"], message, views))
    changed = bool(notes["added"] or notes["switched"] or notes["removed"] or notes["corrected"] or notes["learned"] or notes["effects"])
    lines = _plan_lines(views, before, lang)[:4] if views else []
    if (notes["learned"] or notes["corrected"]) and not lines and not notes["effects"] and not notes["corrected"]:
        parts.append("شكراً، سجّلت ذلك." if lang == "ar" else "Thanks, noted.")
    parts.extend(lines)
    if u["smalltalk"] == "thanks" and not parts:
        parts.append("عفواً." if lang == "ar" else "You're welcome.")
    # the one thing we need from the user next
    if pending and pending["kind"] == "choice":
        goal = next(g for g in state["goals"] if g["id"] == pending["goal_id"])
        parts.append(_choice_text(goal, lang))
    elif pending and pending["kind"] == "facts":
        parts.append(_question_text(state, pending["fact_ids"], views))
    elif pending and pending["kind"] == "checkpoint":
        point = execution.current(state, views)
        refused = bool(notes["action"]) and notes["action"].startswith(("The form isn't complete", "That doesn't apply"))
        key = f"{point['task']['id']}:{point['step']['id']}:{point['prompt'][:40]}" if point else None
        repeat = key is not None and key == state.get("last_prompt") and u["question"] != "next"
        if point and not refused and not (repeat and parts):
            if repeat:
                parts.append(("ما زالت الخطوة التالية كما هي: " if lang == "ar" else "The next step is still the same: ") + point["prompt"])
            else:
                parts.append(point["prompt"])
        state["last_prompt"] = key
    elif views and all(v["status"] == "done" for v in views) and (notes["action"] or not parts):
        parts.append("That's everything in your plan completed. You can download the progress report from the Progress tab.")
    if not parts:
        if not state["goals"]:
            parts.append(AR["hello"] if lang == "ar" else f"I'm not sure what you'd like to do. I can help with things like {SUGGESTIONS}.")
        else:
            point = execution.current(state, views)
            parts.append(point["prompt"] if point else "I've noted that. Is there anything else you'd like to add to your plan?")
    return "\n\n".join(p for p in parts if p)


def plan_pending(state: dict, views: list[dict]) -> Optional[dict]:
    ambiguous = next((g for g in state["goals"] if g.get("status") == "ambiguous"), None)
    if ambiguous:
        return {"kind": "choice", "goal_id": ambiguous["id"]}
    fact_ids = journey.questions_to_ask(state, views)
    if fact_ids:
        state["asked"] = list(dict.fromkeys(state["asked"] + fact_ids))
        return {"kind": "facts", "fact_ids": fact_ids}
    if execution.current(state, views):
        return {"kind": "checkpoint"}
    return None


def refresh(state: dict) -> tuple[list[dict], Optional[dict]]:
    """Recalculate graph + execution + what to ask next (used after uploads and button actions too)."""
    views = execution.advance(state) if state["goals"] else []
    pending = plan_pending(state, views)
    state["pending"] = pending
    return views, pending


def handle_message(state: Optional[dict], message: str) -> tuple[dict, str]:
    """Full pipeline for one user turn. Returns the new state and the assistant reply."""
    state = deepcopy(state) if state else new_state()
    message = (message or "").strip()
    if not message:
        return state, ""
    u, result = understand(state, message)
    previous_ai = state.get("ai", {})
    state["ai"] = dict(result.public(), understanding=u["source"], reply="template")
    if u["command"] == "reset":
        fresh = new_state()
        fresh["ai"] = state["ai"]
        reply = "Started a new journey. What would you like to get done?"
        fresh["history"] = [{"role": "assistant", "content": reply}]
        return fresh, reply
    before = {v["id"]: v["status"] for v in journey.task_views(state)} if state["goals"] else {}
    notes = update_context(state, u)
    views, pending = refresh(state)
    reply = compose_reply(state, u, notes, views, message, pending, before)
    if result.ok:                                            # the model is reachable: let it word the reply
        reply, state["ai"]["reply"] = write_reply(state, message, reply)
    if result.status == "degraded" and previous_ai.get("category") != result.category:
        reply += f"\n\n_{result.user_message}_"
    state["history"] = (state["history"] + [{"role": "user", "content": redact_sensitive(message)},
                                            {"role": "assistant", "content": reply}])[-MAX_HISTORY:]
    return state, reply


def system_note(state: dict, text: str) -> dict:
    """Append an assistant message produced by a non-chat action (upload, button)."""
    state["history"] = (state["history"] + [{"role": "assistant", "content": text}])[-MAX_HISTORY:]
    return state


def _mark_no_model(state: dict) -> None:
    """Buttons and uploads do not involve the model: do not leave the last chat turn's label on screen."""
    if state.get("ai", {}).get("status") == "live":
        state["ai"] = dict(state["ai"], understanding="none", reply="template")


def _blank_notes() -> dict:
    return {"added": [], "already": [], "switched": [], "removed": [], "unsupported": [], "listing_only": [], "corrected": [],
            "learned": [], "effects": [], "action": None, "unsure": False, "premises": [],
            "web": [], "web_status": None, "web_notes": [], "web_options": False}


def after_change(state: dict, lead: list[str], before: dict, user_text: Optional[str] = None) -> tuple[dict, str]:
    """Recalculate and narrate after a non-chat change (document confirmed, form saved, ...)."""
    views, pending = refresh(state)
    notes = _blank_notes()
    notes["effects"] = list(lead) + journey.apply_fact_effects(state)
    if notes["effects"][len(lead):]:
        views, pending = refresh(state)
    reply = compose_reply(state, _empty(state["lang"]), notes, views, "", pending, before)
    _mark_no_model(state)
    turn = ([{"role": "user", "content": user_text}] if user_text else []) + [{"role": "assistant", "content": reply}]
    state["history"] = (state["history"] + turn)[-MAX_HISTORY:]
    return state, reply


def handle_action(state: dict, action: str, label: str) -> tuple[dict, str]:
    """A checkpoint button was pressed: apply it, recalculate, and say what happens next."""
    state = deepcopy(state)
    before = {v["id"]: v["status"] for v in journey.task_views(state)} if state["goals"] else {}
    message = execution.perform(state, action)
    views, pending = refresh(state)
    notes = _blank_notes()
    notes["action"] = message
    reply = compose_reply(state, _empty(state["lang"]), notes, views, "", pending, before)
    _mark_no_model(state)
    state["history"] = (state["history"] + [{"role": "user", "content": label}, {"role": "assistant", "content": reply}])[-MAX_HISTORY:]
    return state, reply
