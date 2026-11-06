"""LEGACY single-intent agent (three hardcoded intents).

The Gradio app no longer uses this module: ``app.py`` talks to ``conversation.py`` (multi-intent,
journey-engine backed, reliable model client in ``llm.py``). It is kept because ``journey_engine.integration``
and the original tests import ``local_extract`` / ``process_message``. Do not build new features on it.
"""
import json
import os
import re
from copy import deepcopy

from knowledge import SERVICES_BY_ID, search_services, get_service
from workflows import INTENTS, FIELDS, get_missing_question, make_plan, new_state

MODEL_ID = os.getenv("HF_MODEL", "Qwen/Qwen3.8-27B")


def redact_sensitive(text):
    """Redact obvious sensitive identifiers before external inference."""
    text = re.sub(r"(?i)\b(password|passcode|otp|verification code)\s*[:=]\s*\S+", r"\1: [REDACTED]", text)
    text = re.sub(r"\b\d{11}\b", "[QID_REDACTED]", text)
    text = re.sub(r"\b(?:\+?974[ -]?)?[3567]\d{7}\b", "[PHONE_REDACTED]", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", text)
    return text


def _parse_json(raw):
    if not raw:
        return {}
    text = str(raw).strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
    return {}


def model_extract(message, current_state):
    """Use HF inference for bilingual intent/slot extraction, no untrusted rules."""
    if not os.getenv("HF_TOKEN"):
        return {}, "offline"
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(api_key=os.environ["HF_TOKEN"])
        system = (
            "You are a Qatar government-service intent classifier, NOT a government official. "
            "Return a JSON object ONLY, with keys intent and facts. "
            "intent is one of move_home, new_health_card, change_health_center, unsupported, null. "
            "facts is an object with boolean fields chosen ONLY from: "
            + ", ".join(FIELDS) + ". "
            "Extract a fact only if the user explicitly provides it; NEVER infer age, eligibility, tenancy or QID validity. "
            "Examples: 'I'm renting' -> renting:true; 'I own' -> renting:false; "
            "'my lease is not authenticated' -> lease_authenticated:false; "
            "'I have a valid health card' -> has_health_card:true. "
            "If the message is just yes/no and there is a pending question, assign it to that field. "
            "Do not generate advice or invent services. Understand English and Arabic."
        )
        candidates = search_services(message, limit=3)
        retrieved = [{"service": s["title"], "summary": s["summary"], "source_url": s["source_url"]} for s in candidates]
        payload = {"user_message": redact_sensitive(message),
                   "verified_retrieval": retrieved,
                   "current_intent": current_state.get("intent"),
                   "pending_question_field": current_state.get("last_question")}
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            temperature=0,
            max_tokens=250,
        )
        parsed = _parse_json(response.choices[0].message.content)
        if not isinstance(parsed, dict):
            return {}, "error"
        return parsed, "live"
    except Exception:
        # Do not expose tokens or server traces to end users.
        return {}, "error"


def yes_no(text):
    raw = text.strip().lower().strip(".!?؟ ")
    if raw in ("yes", "y", "yep", "yeah", "yes i do", "yes, i do", "نعم", "اي", "أيوه", "ايوا"):
        return True
    if raw in ("no", "n", "nope", "nah", "لا", "لأ"):
        return False
    return None


def local_extract(message):
    """Transparent fallback for development when no HF token is configured."""
    lower = message.lower()
    intent = None
    if any(x in lower for x in ["health center", "health centre", "change clinic", "change phcc", "مركز صحي", "تغيير المركز"]):
        intent = "change_health_center"
    elif any(x in lower for x in ["health card", "medical card", "بطاقة صحية"]):
        intent = "new_health_card"
    elif any(x in lower for x in ["mov", "relocat", "new apartment", "new home", "national address", "electricity", "kahramaa", "انتقل", "نقل سكن", "تغيير العنوان"]):
        intent = "move_home"
    facts = {}
    if any(x in lower for x in ["renting", "rented", "i rent", "tenant", "rental apartment", "مستأجر"]):
        facts["renting"] = True
    if any(x in lower for x in ["i own", "i'm the owner", "i am the owner", "مالك"]):
        facts["renting"] = False
    if "not authenticated" in lower or "not attested" in lower:
        facts["lease_authenticated"] = False
    elif "authenticated lease" in lower or "authenticated contract" in lower or "attested lease" in lower:
        facts["lease_authenticated"] = True
    if any(x in lower for x in ["utilities arranged", "utilities connected", "kahramaa arranged"]):
        facts["utilities_arranged"] = True
    return {"intent": intent, "facts": facts}


def _merge_extraction(state, extraction):
    intent = extraction.get("intent")
    if intent in INTENTS and intent != "unsupported":
        if state.get("intent") != intent:
            state["facts"] = {}
            state["asked"] = []
        state["intent"] = intent
    if not state.get("intent") and intent == "unsupported":
        state["intent"] = "unsupported"
    facts = extraction.get("facts", {})
    if isinstance(facts, dict):
        for name, value in facts.items():
            if name in FIELDS and type(value) is bool:
                state["facts"][name] = value


def _format_plan(steps):
    if not steps:
        return "### Your action plan\n\nDescribe a supported goal to get started."
    lines = ["### Your Qatar action plan", "*Recommendations are guidance, not submitted transactions.*", ""]
    for index, step in enumerate(steps, 1):
        lines.append(f"**{index}. {step['title']}** · {step['status']}")
        lines.append(f"\n{step['detail']}\n")
        lines.append(f"[Official service]({step['url']}) · [Source]({step['source_url']})\n")
    lines.append("---\n**Privacy:** Do not enter QID numbers, passwords, OTPs or private document contents.")
    lines.append("\nSource records were checked on 6 November 2026. Verify current requirements on the agency website.")
    return "\n".join(lines)


def _journey_reply(session, planning, first, documents=()):
    from planning.render import checklist_titles, compose_reply, plan_markdown
    if documents:
        # Facts from documents the user confirmed count before choosing the next question.
        from docintel.readiness import sync_document_facts
        session.setdefault("notices", []).extend(
            sync_document_facts(session, list(documents), planning.planner.provider))
    session, graph = planning.refresh(session)
    reply = compose_reply(session, graph, planning.planner.provider, first=first)
    return reply, plan_markdown(session, graph), checklist_titles(graph), session


def _journey_turn(message, state):
    """Continue a multi-intent journey: answers, corrections, added or removed goals."""
    from planning.session import PlanningSession
    planning = PlanningSession()
    session = planning.handle(message, state["journey"])
    reply, plan_md, titles, session = _journey_reply(session, planning, first=False,
                                                     documents=state.get("documents", []))
    state["journey"] = session
    return reply, plan_md, titles, state, "offline"


def _maybe_start_journey(message, documents=()):
    """Start a multi-intent journey when a message names two or more distinct services."""
    from planning.session import PlanningSession
    planning = PlanningSession()
    result = planning.nlu.analyze(message)
    if not PlanningSession.is_multi_intent(result, local_extract(message).get("intent")):
        return None
    session = planning.start(result)
    reply, plan_md, titles, session = _journey_reply(session, planning, first=True, documents=documents)
    state = {**new_state(), "intent": "journey", "journey": session, "documents": list(documents)}
    return reply, plan_md, titles, state, "offline"


def process_message(message, state):
    state = deepcopy(state or new_state())
    if state.get("intent") == "journey" and state.get("journey"):
        return _journey_turn(message, state)
    # Search results are choices, not inferred goals or policy. A user selects
    # a result before any catalog workflow is created. No HF call is needed.
    choices = state.get("service_choices", [])
    selection = re.fullmatch(r"\s*(?:choose\s+|select\s+)?([1-3])\s*[.!]?\s*", message, re.I)
    explicit = re.fullmatch(r"\s*service:\s*(svc\.[a-z0-9_-]+)\s*", message)
    sid = None
    if selection and choices and int(selection[1]) <= len(choices):
        sid = choices[int(selection[1]) - 1]
    elif explicit:
        try:
            record = get_service(explicit[1])
            if record.get("verification_status") in ("source_extracted", "reviewed"):
                sid = record["id"]
        except KeyError:
            pass
    if sid:
        state.update(intent="catalog_service", facts={}, last_question=None,
                     selected_service_ids=[sid], service_choices=[])
        steps = make_plan(state)
        return ("Here is the published guidance for your selected service. Confirm any unknown or conflicting details with the agency.",
                _format_plan(steps), [s["title"] for s in steps], state, "offline")
    if state.get("intent") == "catalog_service" and message.strip().lower() in ("thanks", "thank you"):
        steps = make_plan(state)
        return "You're welcome. Follow the official links in your plan.", _format_plan(steps), [s["title"] for s in steps], state, "offline"
    if not state.get("last_question"):
        journey = _maybe_start_journey(message, state.get("documents", []))
        if journey:
            return journey
    pending = state.get("last_question")
    extracted, model_status = model_extract(message, state)
    if not extracted:
        extracted = local_extract(message)
    if pending and pending not in extracted.get("facts", {}):
        answer = yes_no(message)
        if answer is not None:
            extracted.setdefault("facts", {})[pending] = answer
    _merge_extraction(state, extracted)
    intent = state.get("intent")
    if intent is None or intent == "unsupported" or (intent == "catalog_service" and not extracted.get("intent")):
        fallback = search_services(message)
        if fallback:
            state["service_choices"] = [service["id"] for service in fallback]
            answer = "I found these source-backed service matches. **Reply with a number to choose one:**\n\n" + "\n".join(
                f"{i}. [{service['title']}]({service['source_url']}) — {service['agency']}"
                for i, service in enumerate(fallback, 1))
            answer += "\n\nThese are search matches, not an eligibility decision. Describe your goal more precisely if none fits."
        else:
            answer = "The prototype currently supports **moving home**, **new PHCC health cards**, and **changing your PHCC health center**. Which one are you trying to do?"
        state["last_question"] = None
        return answer, _format_plan([]), [], state, model_status

    field, question = get_missing_question(state)
    state["last_question"] = field
    steps = make_plan(state)
    if question:
        response = "I found the relevant official services. To tailor your checklist: **" + question + "**\n\nYou can already review the provisional plan on the right."
    else:
        response = "Your personalized checklist is ready. It contains official links and conditional guidance. You can ask another question or start a different journey."
    return response, _format_plan(steps), [step["title"] for step in steps], state, model_status
