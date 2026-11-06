"""Reusable clarification manager.

Decides the next question from structured sources only:

1. Goals whose catalog match is ambiguous (the user picks the service; we never guess).
2. Facts the journey engine reports as missing, blocking ones first, ordered by how many tasks
   they affect (the engine's own ordering).
3. Optional (advisory) facts once the blocking ones are settled.

It never asks the user to guess an official rule: questions are only about the user's own
situation, and every fact question comes from a catalog ``FactDefinition``. Answers are
interpreted deterministically; "not sure" keeps a fact unknown instead of recording "no".
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

YES = {"yes", "y", "yeah", "yep", "sure", "correct", "i do", "i have", "نعم", "اي", "أيوه", "ايوه", "ايوا", "صح"}
NO = {"no", "n", "nope", "nah", "i don't", "i do not", "not yet", "لا", "لأ", "مو", "ما عندي"}
SKIP = {"skip", "not sure", "i'm not sure", "im not sure", "don't know", "dont know", "i don't know", "unsure",
        "later", "لا أعرف", "مو متأكد", "ما أدري", "ما ادري"}
NONE = {"none", "neither", "none of them", "none of these", "ولا واحد", "لا شيء"}
CORRECTION = r"^\s*(actually|correction|sorry|i meant|no wait|wait|scratch that|بالعكس|عفوا|عفواً|قصدي)\b[\s,:-]*"


def _norm(text: str) -> str:
    return re.sub(r"[\s.!?؟,،]+", " ", (text or "").strip().lower()).strip()


def parse_yes_no(text: str) -> Optional[bool]:
    value = _norm(text)
    if value in YES or value.startswith(("yes ", "yeah ", "نعم ")):
        return True
    if value in NO or value.startswith(("no ", "nope ", "لا ")):
        return False
    return None


def is_skip(text: str) -> bool:
    return _norm(text) in SKIP


def split_correction(text: str) -> tuple[bool, str]:
    """('actually, no' -> (True, 'no'))."""
    match = re.match(CORRECTION, text or "", re.I)
    return (True, text[match.end():]) if match else (False, text)


@dataclass
class Question:
    #: "choose_service" or "fact"
    kind: str
    key: str
    text: str
    options: list[dict[str, Any]] = field(default_factory=list)
    value_type: str = "boolean"
    blocking: bool = True
    #: Titles of tasks whose status depends on the answer.
    affects: list[str] = field(default_factory=list)
    why: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClarificationManager:
    """Stateless: everything it needs is in the session dict and the journey graph."""

    def next_question(self, session: dict[str, Any], graph) -> Optional[Question]:
        for goal in session["goals"]:
            if goal["status"] == "ambiguous":
                return self._service_question(goal)
        titles = {n.id: (n.task.title if n.task else n.id) for n in graph.nodes} if graph else {}
        settled = set(session["skipped"]) | set(session["facts"])
        missing = [m for m in (graph.missing_facts if graph else []) if m.fact_id not in settled]
        for blocking in (True, False):
            for fact in missing:
                if fact.blocking == blocking:
                    return self._fact_question(fact, titles)
        return None

    @staticmethod
    def _service_question(goal: dict[str, Any]) -> Question:
        options = [{"value": o["service_id"], "label": o["title"], "agency": o.get("agency"),
                    "verification_status": o.get("verification_status")} for o in goal["options"]]
        return Question(kind="choose_service", key=goal["key"], value_type="choice", options=options,
                        text=f"“{goal['clause']}” matches more than one official service. Which one fits your situation?",
                        why="The catalog search could not pick one service with confidence; choosing avoids guessing.")

    @staticmethod
    def _fact_question(fact, titles: dict[str, str]) -> Question:
        affects = [titles.get(t, t) for t in fact.needed_by]
        why = ("An enforced, evidence-backed prerequisite depends on this." if fact.blocking
               else "Optional: an unverified or advisory rule mentions this; it will not block you.")
        options = ([{"value": True, "label": "Yes"}, {"value": False, "label": "No"}] if fact.value_type == "boolean"
                   else [{"value": o, "label": o} for o in (fact.options or [])])
        return Question(kind="fact", key=fact.fact_id, text=fact.question, options=options,
                        value_type=fact.value_type, blocking=fact.blocking, affects=affects, why=why)

    # ------------------------------------------------------------------ answers
    @staticmethod
    def interpret(question: dict[str, Any], message: str) -> Optional[tuple[str, Any]]:
        """Return ("answer", value), ("skip", None), ("none", None) or None if it is not an answer."""
        text = (message or "").strip()
        if is_skip(text):
            return ("skip", None)
        if question["kind"] == "choose_service":
            if _norm(text) in NONE:
                return ("none", None)
            match = re.fullmatch(r"\s*(?:option\s*)?([1-9])\s*[.)!]?\s*", text, re.I)
            if match and int(match[1]) <= len(question["options"]):
                return ("answer", question["options"][int(match[1]) - 1]["value"])
            lowered = _norm(text)
            hits = [o for o in question["options"] if lowered and lowered in _norm(o["label"])]
            return ("answer", hits[0]["value"]) if len(hits) == 1 else None
        if question["value_type"] == "boolean":
            value = parse_yes_no(text)
            return ("answer", value) if value is not None else None
        for option in question["options"]:
            if _norm(text) == _norm(str(option["label"])):
                return ("answer", option["value"])
        return None
