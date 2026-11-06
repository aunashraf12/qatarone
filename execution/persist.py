"""Convert the app's session state to a minimised, storable snapshot and back.

Stored: goals and their chosen services, yes/no knowledge-base facts, completed and
skipped tasks, and document metadata (type, confirmed, expiry date). Not stored:
chat messages, document names, holder names, ID numbers, file contents.
Restored documents keep their readiness effect but their files are gone.
"""
from __future__ import annotations

from typing import Any

SNAPSHOT_VERSION = 1
GOAL_KEYS = ("key", "clause", "status", "confidence", "service_id", "intent_id", "title", "agency", "verification_status")
OPTION_KEYS = ("service_id", "title", "agency", "intent_id", "verification_status")


def snapshot_from_state(state: dict[str, Any]) -> dict[str, Any]:
    session = (state or {}).get("journey") or {}
    goals = [{**{k: g.get(k) for k in GOAL_KEYS}, "options": [{k: o.get(k) for k in OPTION_KEYS} for o in g.get("options", [])]}
             for g in session.get("goals", [])]
    facts = {k: v for k, v in session.get("facts", {}).items() if k.startswith("kb.") and isinstance(v, bool)}
    documents = [{"id": d["id"], "doc_type": d["doc_type"], "doc_label": d["doc_label"], "confirmed": d["confirmed"],
                  "expiry_date": next((d["fields"].get(n, {}).get("value") for n in ("expiry_date", "registration_expiry_date", "end_date")
                                       if d["fields"].get(n, {}).get("value")), None)}
                 for d in (state or {}).get("documents", [])]
    return {"version": SNAPSHOT_VERSION, "intent": (state or {}).get("intent"), "goals": goals, "facts": facts,
            "completed": list(session.get("completed", [])), "skipped": list(session.get("skipped", [])),
            "doc_facts": {k: v for k, v in session.get("doc_facts", {}).items() if isinstance(v, bool)},
            "documents": documents}


def state_from_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    from workflows import new_state
    if snapshot.get("intent") != "journey":
        return new_state()
    session = {"goals": snapshot.get("goals", []), "facts": dict(snapshot.get("facts", {})),
               "completed": list(snapshot.get("completed", [])), "skipped": list(snapshot.get("skipped", [])),
               "history": [], "pending": None, "notices": [], "doc_facts": dict(snapshot.get("doc_facts", {})),
               "nlu": {"provider": "restored", "method": "restored from your saved journey", "confidence": None}}
    documents = []
    for d in snapshot.get("documents", []):
        fields = {"expiry_date": {"name": "expiry_date", "label": "Expiry date", "value": d.get("expiry_date"),
                                  "status": "user_entered" if d.get("expiry_date") else "missing", "confidence": 1.0,
                                  "page": None, "line": None, "note": "Restored from your saved journey."}}
        documents.append({"id": d["id"], "kind": "restored", "display_name": "Saved document (file not kept)",
                          "doc_type": d["doc_type"], "doc_label": d["doc_label"], "type_confidence": 1.0,
                          "method": "none", "readable": False, "fields": fields,
                          "warnings": ["Restored from your saved journey. The file itself was not kept."],
                          "confirmed": bool(d.get("confirmed"))})
    return {**new_state(), "intent": "journey", "journey": session, "documents": documents}
