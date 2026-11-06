"""Three-valued condition evaluation and model validation."""
import pytest
from pydantic import ValidationError

from journey_engine import Condition, Dependency, Tri, UserContext, evaluate
from journey_engine.rules import all_of, any_of, eq, exists, is_in, ne, not_


def ctx(**facts):
    return UserContext(facts={k.replace("__", "."): v for k, v in facts.items()})


def test_equals_three_valued():
    cond = eq("a.x", True)
    assert evaluate(cond, ctx(a__x=True)).value is Tri.TRUE
    assert evaluate(cond, ctx(a__x=False)).value is Tri.FALSE
    unknown = evaluate(cond, ctx())
    assert unknown.value is Tri.UNKNOWN and unknown.missing_facts == ("a.x",)


def test_unknown_is_distinct_from_false_and_none():
    cond = ne("a.x", True)
    assert evaluate(cond, ctx()).is_unknown            # unknown never silently false/true
    assert evaluate(cond, ctx(a__x=False)).is_true
    assert evaluate(exists("a.x"), ctx(a__x=None)).is_false   # known absent
    assert evaluate(exists("a.x"), ctx(a__x=False)).is_true   # known value
    assert evaluate(exists("a.x"), ctx()).is_unknown


def test_in_operator_and_bool_number_separation():
    assert evaluate(is_in("a.t", ["used", "new"]), ctx(a__t="used")).is_true
    assert evaluate(is_in("a.t", ["used"]), ctx(a__t="new")).is_false
    assert evaluate(eq("a.n", 1), ctx(a__n=True)).is_false    # True is not 1
    assert evaluate(eq("a.n", 1), ctx(a__n=1)).is_true


def test_all_of_kleene():
    cond = all_of(eq("a.x", True), eq("a.y", True))
    assert evaluate(cond, ctx(a__x=True, a__y=True)).is_true
    decided = evaluate(cond, ctx(a__x=False))             # false short-circuits unknown
    assert decided.is_false and decided.missing_facts == ()
    pending = evaluate(cond, ctx(a__x=True))
    assert pending.is_unknown and pending.missing_facts == ("a.y",)


def test_any_of_kleene():
    cond = any_of(eq("a.x", True), eq("a.y", True))
    assert evaluate(cond, ctx(a__y=True)).is_true          # true short-circuits unknown
    assert evaluate(cond, ctx(a__x=False, a__y=False)).is_false
    pending = evaluate(cond, ctx(a__x=False))
    assert pending.is_unknown and pending.missing_facts == ("a.y",)


def test_not_keeps_unknown():
    assert evaluate(not_(eq("a.x", True)), ctx(a__x=True)).is_false
    assert evaluate(not_(eq("a.x", True)), ctx()).is_unknown
    assert evaluate(None, ctx()).is_true


def test_conditions_are_data_not_code():
    # An expression string is never evaluated: invalid shapes are rejected.
    with pytest.raises(ValidationError):
        Condition.model_validate({"op": "eval", "fact": "a.x", "value": "__import__('os')"})
    with pytest.raises(ValidationError):
        Condition.model_validate({"op": "equals", "fact": "__import__('os')", "value": 1})
    with pytest.raises(ValidationError):
        Condition.model_validate({"op": "all_of", "conditions": []})
    with pytest.raises(ValidationError):
        Condition.model_validate({"op": "equals", "fact": "a.x"})  # no value
    cond = Condition.model_validate({"op": "any_of", "conditions": [
        {"op": "equals", "fact": "a.x", "value": True}, {"op": "in", "fact": "a.y", "values": ["z"]}]})
    assert cond.fact_ids() == ["a.x", "a.y"]


def test_dependency_shape_validation():
    with pytest.raises(ValidationError):
        Dependency(id="d", target_task_id="t", type="task", verification_status="verified", explanation="x")
    with pytest.raises(ValidationError):
        Dependency(id="d", target_task_id="t", type="fact", prerequisite_task_ids=["a"],
                   verification_status="verified", explanation="x")


def test_user_context_rejects_bad_fact_ids():
    with pytest.raises(ValidationError):
        UserContext(facts={"Bad Fact": True})
