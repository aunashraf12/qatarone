"""The single place where session state meets the journey engine.

``build_graph`` feeds the user's resolved services, confirmed facts and completed tasks to
``journey_engine.JourneyPlanner`` (strict policy: only reviewed, quoted official prerequisites can block).
``task_views`` turns the resulting graph into the records every other layer reads (chat reply, workflow
panel, execution, report), so a status shown to the user is always the status the backend computed.

No requirement text originates here: steps, documents, fees and prerequisites are copied from knowledge-base
records together with their source links, and anything the official page does not publish is listed as such.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Optional

import facts as F
from matching import normalize

STATUS_LABEL = {
    "done": "Done", "ready": "Ready to start", "in_progress": "In progress", "waiting_you": "Waiting for you",
    "after": "After an earlier step", "blocked": "Blocked", "needs_info": "Need one detail",
}
STATUS_LABEL_AR = {
    "done": "تم", "ready": "جاهز للبدء", "in_progress": "قيد التنفيذ", "waiting_you": "بانتظارك",
    "after": "بعد خطوة سابقة", "blocked": "متوقف", "needs_info": "نحتاج معلومة",
}
COMPLETION_LABEL = {
    "user_reported": "You reported this as completed",
    "simulated": "Practice run only, not submitted officially",
    "externally_verified": "Confirmed by the agency",
    "already_done": "You told me this was already done",
}


@lru_cache(maxsize=1)
def planner():
    from journey_engine import EnginePolicy, JourneyPlanner
    from journey_engine.knowledge_provider import knowledge_catalog
    return JourneyPlanner(knowledge_catalog(), EnginePolicy.strict())


def _kb():
    from knowledge import get_knowledge_base
    return get_knowledge_base()


def intent_of(service_id: str) -> str:
    from journey_engine.knowledge_provider import service_intent
    return service_intent(service_id)


def journey_service_ids(state: dict) -> list[str]:
    seen: dict[str, None] = {}
    for goal in state.get("goals", []):
        if goal.get("status") == "resolved":
            for sid in goal.get("service_ids", []):
                seen.setdefault(sid)
    return list(seen)


def build_graph(state: dict):
    """Recompute the journey from scratch (pure function of goals + facts + completions)."""
    provider = planner().provider
    known = {k: v for k, v in state.get("facts", {}).items() if provider.get_fact_definition(k) is not None}
    return planner().create_journey([intent_of(s) for s in journey_service_ids(state)], known,
                                    [t for t in state.get("completed", {}) if not is_web_task(t)])


@lru_cache(maxsize=1)
def _producer_index() -> dict[str, list[str]]:
    provider = planner().provider
    return {F.fact_id(node_id): [p for p in node.satisfied_by_service_ids if provider.get_service(p)]
            for node_id, node in _kb().states.items()}


def producers(fact: str) -> list[str]:
    """Current, source-backed services recorded as producing this state."""
    return list(_producer_index().get(fact, []))


def produced_by(service_id: str) -> list[str]:
    return [fact for fact, ids in _producer_index().items() if service_id in ids]


def _dedupe_texts(texts: list[str]) -> list[str]:
    out: list[str] = []
    keys: list[str] = []
    english_present = any(t and not re.search(r"[؀-ۿ]", t) for t in texts)
    for text in texts:
        text = (text or "").lstrip("-• ").strip()
        if not text or (english_present and re.search(r"[؀-ۿ]", text)):
            continue
        key = re.sub(r"\b(copy|copies|of|the|a|an|original|valid)\b|[^a-z0-9؀-ۿ]+", " ", normalize(text)).split()
        key_s = " ".join(key)
        if not key_s or any(key_s == k or (len(key) <= 3 and set(key) <= set(k.split())) for k in keys):
            continue
        keys.append(key_s)
        out.append(text)
    return out


@lru_cache(maxsize=512)
def service_detail(service_id: str) -> dict[str, Any]:
    """Display-ready, evidence-backed facts about one service. Missing fields stay missing."""
    kb = _kb()
    record = kb.get_service(service_id, include_evidence=False)
    if record is None:                       # the four hand-curated PHCC / MOI / Kahramaa records
        from knowledge import get_service
        legacy = get_service(service_id)
        return {"id": service_id, "title": legacy["title"], "title_ar": None, "provider": legacy["agency"],
                "summary": legacy.get("summary", ""), "steps": [], "documents": [], "other_requirements":
                list(legacy.get("requirements", [])), "doc_types": [], "fees": None, "fee_is_paid": None,
                "processing_time": None, "channels": [], "page_url": legacy.get("source_url"),
                "apply_url": legacy.get("service_url"), "verification": "curated", "metrash": None,
                "unknown": [], "caveats": [], "verified_on": legacy.get("verified_on")}
    from knowledge_base.adapter import to_app_record
    app = to_app_record(kb, service_id) or {}
    steps, phase_seen = [], None
    for step in record.get("application_steps", []):
        text = step.get("text_en") or step.get("text_ar")
        if not text:
            continue
        if phase_seen is None:
            phase_seen = step.get("phase")
        if step.get("phase") != phase_seen:
            break                            # show one channel's steps; the page link has the others
        steps.append(text.strip())
    documents, other = [], []
    for req in record.get("requirements", []):
        text = req.get("text_en") or req.get("document_name") or req.get("text_ar")
        if not text or req.get("necessity") == "optional":
            continue
        (documents if req.get("kind") == "document" else other).append(text)
    documents = _dedupe_texts(documents)
    other = [t for t in _dedupe_texts(other) if t not in steps]
    doc_types = list(dict.fromkeys(dt for text in documents for dt in F.doc_types_in(text)))
    fees = record.get("fees") or {}
    ptime = record.get("processing_time") or {}
    time_text = None
    if ptime.get("status") == "known":
        time_text = ptime.get("value_en") or ptime.get("raw_en") or ptime.get("text_en")
    channels = []
    for ch in record.get("channels", []):
        name = {"metrash": "Metrash app", "moi_eservices_portal": "MOI e-services portal", "hukoomi": "Hukoomi portal",
                "service_center": "Service centre (in person)", "agency_portal": "Agency website",
                "mobile_app": "Mobile app", "phone": "Phone", "email": "Email"}.get(ch.get("channel"), ch.get("name") or "Other")
        if name not in channels:
            channels.append(name)
    status = record.get("verification_status")
    return {"id": service_id, "title": record.get("title_en") or record.get("title_ar"), "title_ar": record.get("title_ar"),
            "provider": record.get("provider_en"), "summary": (record.get("description_en") or {}).get("value_en") or "",
            "steps": steps[:8], "documents": documents[:8], "other_requirements": other[:6], "doc_types": doc_types,
            "fees": fee_text(fees), "fee_is_paid": fees.get("is_paid") if fees.get("status") == "known" else None,
            "processing_time": time_text, "channels": channels, "page_url": app.get("source_url"),
            "apply_url": app.get("service_url"), "verification": status, "metrash": record.get("metrash"),
            "unknown": list(record.get("unknown_fields") or []), "caveats": [c for c in app.get("caveats", []) if "disagree" in c],
            "verified_on": (record.get("last_verified_at") or "")[:10] or None}


def fee_text(fees: dict) -> Optional[str]:
    """Display text for a fee record (knowledge-base or live page). None when no fee fact is published."""
    if fees.get("status") != "known" and not fees.get("is_free"):
        return None
    if fees.get("is_free"):
        return "The official page states there is no fee."
    if fees.get("items"):
        parts = []
        for item in fees["items"][:4]:
            amount = item.get("amount_qar")
            text = (item.get("description") or "").strip().lstrip("-• ").rstrip(".")
            if amount is not None and not re.search(r"\b(QR|QAR)\s?\d", text):
                text = f"QAR {amount:g} ({text})" if text else f"QAR {amount:g}"
            parts.append(text)
        return "; ".join(p for p in parts if p)
    if fees.get("raw_en"):
        return fees["raw_en"].strip()[:300]
    return "A fee applies; the amount is on the official page."


def verification_label(detail: dict) -> str:
    return {"reviewed": "Reviewed against the official page", "source_extracted": "Extracted from the official page",
            "curated": "Hand-checked agency source",
            "web_live": "Retrieved live from the official page · not yet reviewed"}.get(detail.get("verification"), "Catalogue listing only")


def is_web_task(task_id: str) -> bool:
    return str(task_id).startswith("web:")


def _web_views(state: dict) -> list[dict]:
    """Tasks that came from the live official-web fallback. They stand alone: no prerequisite is inferred."""
    completed = state.get("completed", {})
    views = []
    for goal in state.get("goals", []):
        if goal.get("status") != "web":
            continue
        detail = goal["web"]
        record = state.get("execution", {}).get(detail["id"]) or {}
        done = detail["id"] in completed
        status = "done" if done else record.get("status") if record.get("status") in ("waiting_you", "in_progress") else "ready"
        views.append({"id": detail["id"], "title": detail["title"], "provider": detail["provider"], "status": status,
                      "engine_status": "completed" if done else "ready", "goals": [goal["label"]], "is_goal": True,
                      "blockers": [], "needs": [], "advisories": [], "after": [], "after_ids": [], "order_facts": [],
                      "detail": detail, "completion": (completed.get(detail["id"]) or {}).get("mode"),
                      "stage": 10 ** 6, "execution": record})
    return views


def _sources(source_ids) -> list[dict]:
    provider = planner().provider
    out = []
    for sid in source_ids:
        src = provider.get_source(sid)
        if src and src.url:
            out.append({"title": src.title, "url": src.url, "quote": src.note if src.id.startswith("kb.evidence.") else None})
    return out


def task_views(state: dict, graph=None) -> list[dict]:
    """One record per task in the journey, in dependency order, with the status the user sees."""
    graph = graph or build_graph(state)
    provider = planner().provider
    facts = state.get("facts", {})
    completed = state.get("completed", {})
    nodes = [n for n in graph.nodes if n.relevant or n.id in completed]
    in_plan = {n.id for n in nodes}
    done = {n.id for n in nodes if n.status.value == "completed"}
    titles = {n.id: (n.task.title if n.task else n.id) for n in nodes}
    goal_labels: dict[str, list[str]] = {}
    for goal in state.get("goals", []):
        for sid in goal.get("service_ids", []) if goal.get("status") == "resolved" else []:
            goal_labels.setdefault(sid, []).append(goal["label"])
    views = []
    for node in nodes:
        detail = service_detail(node.id)
        blockers, needs, advisories, after, order_facts = [], [], [], [], []
        for ev in node.evaluations:
            if ev.outcome in ("satisfied", "inactive"):
                continue
            dep = provider.dependencies.get(ev.dependency_id)
            fact_ids = dep.requirement.fact_ids() if dep is not None and dep.requirement is not None else []
            item = {"text": ev.explanation, "fact_ids": fact_ids, "sources": _sources(ev.source_ids),
                    "prerequisites": [titles.get(p, p) for p in ev.prerequisite_task_ids if p not in done]}
            if ev.enforced:
                (blockers if ev.outcome == "unsatisfied" else needs).append(item)
            else:
                advisories.append(item)
            waiting_here = []
            for fact in fact_ids:
                if facts.get(fact) is not True:
                    waiting_here += [p for p in producers(fact) if p in in_plan and p != node.id and p not in done]
                    if waiting_here and fact not in facts and not ev.enforced:
                        order_facts.append(fact)       # unknown, and it decides the order of two steps in this plan
            waiting_here += [p for p in ev.prerequisite_task_ids if p in in_plan and p not in done]
            item["covered"] = bool(waiting_here)
            after += waiting_here
        for doc_type in detail["doc_types"]:
            state_name = F.DOC_TYPES[doc_type]["state"]
            fact = F.fact_id(state_name) if state_name else None
            if not fact or facts.get(fact) is True:
                continue
            waiting = [p for p in producers(fact) if p in in_plan and p != node.id and p not in done]
            if not waiting:
                continue
            if facts.get(fact) is False:
                after += waiting
                advisories.append({"text": f"The published documents list includes your {F.DOC_TYPES[doc_type]['label']}, "
                                           f"so finish “{titles[waiting[0]]}” first.", "fact_ids": [fact], "sources": [],
                                   "prerequisites": [titles[w] for w in waiting], "covered": True})
            else:
                order_facts.append(fact)
        after = list(dict.fromkeys(after))
        order_facts = list(dict.fromkeys(order_facts))
        engine = node.status.value
        record = state.get("execution", {}).get(node.id) or {}
        if engine == "completed":
            status = "done"
        elif engine == "blocked":
            # Blocked only by things another step in this plan delivers => it is simply "next", not stuck.
            status = "after" if blockers and all(b.get("covered") for b in blockers) else "blocked"
        elif engine == "needs_info":
            status = "needs_info"
        elif after and any(facts.get(f) is False for item in blockers + advisories for f in item["fact_ids"]):
            status = "after"
        elif record.get("status") in ("waiting_you", "in_progress"):
            status = record["status"]
        else:
            status = "ready"
        views.append({
            "id": node.id, "title": detail["title"], "provider": detail["provider"], "status": status,
            "engine_status": engine, "goals": goal_labels.get(node.id, []), "is_goal": node.is_goal,
            "blockers": blockers, "needs": needs, "advisories": advisories,
            "after": [titles[a] for a in after], "after_ids": after, "order_facts": order_facts,
            "detail": detail, "completion": (completed.get(node.id) or {}).get("mode"),
            "stage": node.stage, "execution": record,
        })
    views.extend(_web_views(state))
    rank = {"done": 9}
    views.sort(key=lambda v: (rank.get(v["status"], 0), len(v["after_ids"]) > 0, v["stage"]))
    return views


def questions_to_ask(state: dict, views: list[dict], limit: int = 2) -> list[str]:
    """Pick the few facts worth asking about now.

    Tier 1: facts an official, reviewed prerequisite depends on (the task cannot be assessed without them).
    Tier 2: facts that decide the ORDER of two tasks already in the plan.
    Tier 3: advisory facts shared by two or more tasks.
    Facts already known, or already asked and left unanswered, are never asked again.
    """
    facts, asked = state.get("facts", {}), set(state.get("asked", []))
    open_views = [v for v in views if v["status"] != "done"]

    def fresh(fact: str) -> bool:
        return fact not in facts and fact not in asked

    counts: dict[str, int] = {}
    for view in open_views:
        for item in view["needs"]:
            for fact in item["fact_ids"]:
                if fresh(fact):
                    counts[fact] = counts.get(fact, 0) + 1
    if counts:
        return sorted(counts, key=lambda f: (-counts[f], f))[:limit]
    ordering = list(dict.fromkeys(f for v in open_views for f in v["order_facts"] if fresh(f)))
    if ordering:
        return ordering[:1]
    shared: dict[str, int] = {}
    for view in open_views:
        for fact in {f for item in view["advisories"] for f in item["fact_ids"]}:
            if fresh(fact):
                shared[fact] = shared.get(fact, 0) + 1
    return sorted((f for f, n in shared.items() if n >= 2), key=lambda f: (-shared[f], f))[:1]


def apply_fact_effects(state: dict) -> list[str]:
    """Keep goals consistent with what the user has told us. Returns human-readable notes.

    * A bundled/prerequisite step whose outcome the user says they already have is marked "already done".
    * When a reviewed prerequisite is missing and exactly one official service provides it, that service
      joins the plan (the user is told). With several possible routes we list them and let the user choose.
    """
    notes: list[str] = []
    facts = state.get("facts", {})
    for _ in range(4):
        changed = False
        graph = build_graph(state)
        views = task_views(state, graph)
        explicit = {sid for g in state.get("goals", []) if g.get("status") == "resolved" and len(g.get("service_ids", [])) == 1
                    and g.get("origin") != "prerequisite" for sid in g["service_ids"]}
        for view in views:
            made = produced_by(view["id"])
            if (view["status"] != "done" and view["id"] not in explicit and made
                    and all(facts.get(f) is True for f in made)
                    and all(state.get("fact_sources", {}).get(f, "").startswith(("you", "document")) for f in made)):
                state.setdefault("completed", {})[view["id"]] = {"mode": "already_done", "at": now()}
                notes.append(f"Marked “{view['title']}” as already done, since you told me that's sorted.")
                changed = True
        in_plan = {v["id"] for v in views}
        for view in views:
            for item in view["blockers"]:
                for fact in item["fact_ids"]:
                    if facts.get(fact) is not False:
                        continue
                    options = [p for p in producers(fact) if p != view["id"]]
                    if len(options) == 1 and options[0] not in in_plan:
                        detail = service_detail(options[0])
                        state.setdefault("goals", []).append({
                            "id": new_goal_id(state), "label": detail["title"], "status": "resolved",
                            "service_ids": [options[0]], "origin": "prerequisite", "for": view["id"]})
                        notes.append(f"Added “{detail['title']}” to your plan, because “{view['title']}” officially requires it first.")
                        in_plan.add(options[0])
                        changed = True
        if not changed:
            break
    return notes


def complete_task(state: dict, task_id: str, mode: str) -> None:
    """Record a completion and the states that service produces (so dependents unlock)."""
    state.setdefault("completed", {})[task_id] = {"mode": mode, "at": now()}
    if mode in ("user_reported", "externally_verified", "already_done"):
        for fact in produced_by(task_id):
            state.setdefault("facts", {})[fact] = True
            state.setdefault("fact_sources", {})[fact] = f"completed:{task_id}"


def new_goal_id(state: dict) -> str:
    state["goal_seq"] = int(state.get("goal_seq", 0)) + 1
    return f"g{state['goal_seq']}"


def now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
