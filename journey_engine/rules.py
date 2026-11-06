"""Deterministic three-valued condition evaluation.

Conditions come from the dataset, so they are *data*, never code: each
operator is interpreted explicitly below. Nothing is passed to ``eval``/``exec``.

Semantics (Kleene logic):

=============  ===========================================================
operator       result
=============  ===========================================================
equals         UNKNOWN if the fact is unknown, else ``fact == value``
not_equals     UNKNOWN if the fact is unknown, else ``fact != value``
in             UNKNOWN if the fact is unknown, else ``fact in values``
exists         UNKNOWN if unknown, FALSE if known-absent (``None``), else TRUE
all_of         FALSE if any child FALSE; else UNKNOWN if any UNKNOWN; else TRUE
any_of         TRUE if any child TRUE; else UNKNOWN if any UNKNOWN; else FALSE
not            swaps TRUE/FALSE, keeps UNKNOWN
=============  ===========================================================

``missing_facts`` lists only the unknown facts that could still change the
result, so a decided ``all_of``/``any_of`` never asks needless questions.
Booleans never compare equal to numbers (``True != 1``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .models import Condition, Operator, Tri, UserContext


@dataclass(frozen=True)
class EvalResult:
    value: Tri
    missing_facts: tuple[str, ...] = field(default=())

    @property
    def is_true(self) -> bool:
        return self.value is Tri.TRUE

    @property
    def is_false(self) -> bool:
        return self.value is Tri.FALSE

    @property
    def is_unknown(self) -> bool:
        return self.value is Tri.UNKNOWN


TRUE = EvalResult(Tri.TRUE)
FALSE = EvalResult(Tri.FALSE)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def _of(flag: bool) -> EvalResult:
    return TRUE if flag else FALSE


def _merge_missing(results: Iterable[EvalResult]) -> tuple[str, ...]:
    return tuple(sorted({f for r in results for f in r.missing_facts}))


def evaluate(condition: Optional[Condition], context: UserContext) -> EvalResult:
    """Evaluate ``condition`` against ``context``. ``None`` is always TRUE."""
    if condition is None:
        return TRUE
    op = condition.op
    if op in (Operator.ALL_OF, Operator.ANY_OF):
        results = [evaluate(child, context) for child in condition.conditions or []]
        decisive, other = (Tri.FALSE, Tri.TRUE) if op is Operator.ALL_OF else (Tri.TRUE, Tri.FALSE)
        if any(r.value is decisive for r in results):
            return EvalResult(decisive)
        unknown = [r for r in results if r.is_unknown]
        if unknown:
            return EvalResult(Tri.UNKNOWN, _merge_missing(unknown))
        return EvalResult(other)
    if op is Operator.NOT:
        inner = evaluate(condition.conditions[0], context)
        if inner.is_unknown:
            return inner
        return _of(inner.is_false)

    fact = condition.fact
    if not context.is_known(fact):
        return EvalResult(Tri.UNKNOWN, (fact,))
    actual = context.facts[fact]
    if op is Operator.EXISTS:
        return _of(actual is not None)
    if op is Operator.EQUALS:
        return _of(_same(actual, condition.value))
    if op is Operator.NOT_EQUALS:
        return _of(not _same(actual, condition.value))
    if op is Operator.IN:
        return _of(any(_same(actual, v) for v in condition.values or []))
    raise ValueError(f"unsupported operator {op!r}")  # pragma: no cover - enum is closed


# ------------------------------------------------------------------ builder helpers
def eq(fact: str, value: Any) -> Condition:
    return Condition(op=Operator.EQUALS, fact=fact, value=value)


def ne(fact: str, value: Any) -> Condition:
    return Condition(op=Operator.NOT_EQUALS, fact=fact, value=value)


def is_in(fact: str, values: list[Any]) -> Condition:
    return Condition(op=Operator.IN, fact=fact, values=list(values))


def exists(fact: str) -> Condition:
    return Condition(op=Operator.EXISTS, fact=fact)


def all_of(*conditions: Condition) -> Condition:
    return Condition(op=Operator.ALL_OF, conditions=list(conditions))


def any_of(*conditions: Condition) -> Condition:
    return Condition(op=Operator.ANY_OF, conditions=list(conditions))


def not_(condition: Condition) -> Condition:
    return Condition(op=Operator.NOT, conditions=[condition])
