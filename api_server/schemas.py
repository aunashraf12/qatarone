"""Request/response models for the v1 API.

The journey graph itself is the engine's own contract
(``journey_engine.serializer.JourneyGraphPayload``); it is reused here, not
redefined. Requests accept only client-controlled data: intents, facts and
self-reported completed task ids. Every model forbids extra fields, so a client
cannot smuggle in task statuses, service definitions, dependency rules or
verification statuses.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints

from journey_engine.models import FACT_ID_PATTERN, RECORD_ID_PATTERN, FactValue, TaskStatus
from journey_engine.serializer import JourneyGraphPayload

IntentId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
FactId = Annotated[str, StringConstraints(pattern=FACT_ID_PATTERN, max_length=128)]
TaskId = Annotated[str, StringConstraints(pattern=RECORD_ID_PATTERN, max_length=200)]
JourneyId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Facts = Annotated[dict[FactId, FactValue], Field(max_length=200)]

FACTS_DESCRIPTION = ("User facts keyed by the engine's dotted fact ids (e.g. `residency.has_qid`). Omit a fact "
                     "when it is unknown; `false` and `null` (known absent) are known values.")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------ shared response parts
class PolicyInfo(BaseModel):
    mode: Literal["strict", "demo"] = Field(description="`strict`: only verified rules can block. `demo`: "
                                                        "illustrative synthetic rules are also enforced.")
    enforced_verification_statuses: list[str]
    synthetic_rules_enforced: bool
    synthetic_rules_present: bool = Field(description="True when this journey references synthetic records.")
    notice: str = Field(description="Display this to users when `synthetic_rules_present` is true.")


class JourneyResponse(BaseModel):
    api_version: str = "v1"
    policy: PolicyInfo
    graph: JourneyGraphPayload


# ------------------------------------------------------------------ plan
class PlanRequest(_Strict):
    intents: Annotated[list[IntentId], Field(min_length=1, max_length=20,
                                             description="Goal ids, see GET /api/v1/intents.")]
    facts: Facts = Field(default_factory=dict, description=FACTS_DESCRIPTION)
    completed_task_ids: Annotated[list[TaskId], Field(max_length=500)] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "intents": ["residency_setup", "housing_setup", "family_sponsorship", "vehicle_registration"],
        "facts": {"residency.has_qid": False, "vehicle.owns_vehicle": True, "vehicle.purchase_type": "new"},
    }]})


# ------------------------------------------------------------------ from-message
class MessageRequest(_Strict):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)] = Field(
        description="Free-text description of the user's situation. Do not include ID numbers.",
        examples=["I recently arrived in Qatar for work, rented an apartment and need to register a car."])


class ApiWarning(BaseModel):
    code: str
    message: str


class Extraction(BaseModel):
    mode: Literal["offline"] = Field(description="`offline` = deterministic keyword extraction, no AI call.")
    intents: list[str] = Field(description="Goals detected in the message.")
    supported_intents: list[str]
    facts: dict[str, FactValue] = Field(description="Only facts the user stated explicitly.")


class MessageJourneyResponse(BaseModel):
    api_version: str = "v1"
    recognized: bool = Field(description="False when no supported goal was found; `graph` is then null.")
    extraction: Extraction
    warnings: list[ApiWarning]
    policy: PolicyInfo
    graph: Optional[JourneyGraphPayload]


# ------------------------------------------------------------------ transition
class JourneyStateIn(_Strict):
    """The `graph.state` object from a previous response, sent back unchanged."""

    journey_id: Optional[JourneyId] = None
    requested_intents: Annotated[list[IntentId], Field(max_length=20)] = Field(
        validation_alias=AliasChoices("requested_intents", "intents"))
    facts: Facts = Field(default_factory=dict, description=FACTS_DESCRIPTION)
    completed_task_ids: Annotated[list[TaskId], Field(max_length=500)] = Field(default_factory=list)


class UpdateFactsAction(_Strict):
    type: Literal["update_facts"]
    facts: Annotated[dict[FactId, FactValue], Field(min_length=1, max_length=200)]


class ForgetFactsAction(_Strict):
    type: Literal["forget_facts"]
    fact_ids: Annotated[list[FactId], Field(min_length=1, max_length=200)]


class CompleteTaskAction(_Strict):
    type: Literal["complete_task"]
    task_id: TaskId


class UncompleteTaskAction(_Strict):
    type: Literal["uncomplete_task"]
    task_id: TaskId


class SetIntentsAction(_Strict):
    type: Literal["set_intents"]
    intents: Annotated[list[IntentId], Field(min_length=1, max_length=20)]


class RecomputeAction(_Strict):
    type: Literal["recompute"]


Action = Annotated[
    Union[UpdateFactsAction, ForgetFactsAction, CompleteTaskAction, UncompleteTaskAction, SetIntentsAction,
          RecomputeAction],
    Field(discriminator="type"),
]


class TransitionRequest(_Strict):
    state: JourneyStateIn
    action: Action

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "state": {"journey_id": "journey_3dcf24fdfc69", "requested_intents": ["residency_setup"],
                  "facts": {}, "completed_task_ids": []},
        "action": {"type": "update_facts", "facts": {"residency.has_qid": False}},
    }]})


class StatusChange(BaseModel):
    task_id: str
    previous_status: Optional[TaskStatus] = Field(description="null if the task was not in the previous graph.")
    status: Optional[TaskStatus] = Field(description="null if the task left the graph (e.g. goals changed).")


class TransitionResponse(JourneyResponse):
    action: str
    status_changes: list[StatusChange] = Field(description="Tasks whose status changed because of the action.")


# ------------------------------------------------------------------ catalog / demo / health
class IntentsResponse(BaseModel):
    api_version: str = "v1"
    intents: list[str]


class DemoScenario(BaseModel):
    id: str
    title: str
    description: str
    intents: list[str]
    facts: dict[str, FactValue]
    illustrative: bool = True
    supported: bool = Field(description="False if the configured catalog lacks one of the scenario's goals.")


class DemoScenariosResponse(BaseModel):
    api_version: str = "v1"
    disclaimer: str
    verification_mode: Literal["strict", "demo"]
    scenarios: list[DemoScenario]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    api_version: str
    verification_mode: Literal["strict", "demo"]
