"""Application service: a thin orchestration layer over ``journey_engine``.

All planning decisions (graph construction, rule evaluation, task states) are
made by ``JourneyPlanner``. This layer only:

* validates client input against the trusted provider (known facts / tasks),
* rebuilds the graph from the client's state snapshot (stateless model),
* calls the matching engine method for an action,
* reports which task statuses changed, and
* maps engine exceptions to API errors.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

from journey_engine import (
    EnginePolicy, InvalidFactError, JourneyGraph, JourneyPlanner, ServiceDataProvider, TaskStatus, UnknownTaskError,
    VerificationStatus, fixture_catalog, load_catalog, to_payload,
)
from journey_engine.fixtures import ILLUSTRATIVE_JOURNEYS
from journey_engine.integration import detect_facts, detect_intents

from .config import Settings, logger
from .errors import ApiError
from .schemas import (
    Action, ApiWarning, CompleteTaskAction, DemoScenario, Extraction, ForgetFactsAction, JourneyResponse,
    JourneyStateIn, MessageJourneyResponse, PlanRequest, PolicyInfo, RecomputeAction, SetIntentsAction, StatusChange,
    TransitionResponse, UncompleteTaskAction, UpdateFactsAction,
)

DEMO_NOTICE = ("Demo mode: illustrative synthetic rules are enforced to demonstrate the planner. "
               "They are NOT official Qatar government requirements.")
STRICT_NOTICE = ("Strict mode: only verified rules can block or rule out tasks. Synthetic and unverified "
                 "rules are shown as advisory warnings only.")
SCENARIO_DISCLAIMER = ("Synthetic development scenarios for demonstrating the journey planner. Illustrative only; "
                       "not official Qatar government guidance.")


def build_provider(settings: Settings) -> ServiceDataProvider:
    """The single place where the data source is chosen.

    The dataset workstream connects here: set ``QATARONE_CATALOG_PATH`` to a
    ``CatalogBundle`` JSON file, or replace this function's body with their own
    ``ServiceDataProvider`` implementation.
    """
    if settings.catalog_path:
        logger.info("Loading service catalog from QATARONE_CATALOG_PATH")
        return load_catalog(settings.catalog_path)
    if settings.demo_mode:
        return fixture_catalog()
    from journey_engine.knowledge_provider import knowledge_catalog
    return knowledge_catalog()


class JourneyService:
    def __init__(self, provider: ServiceDataProvider, settings: Settings):
        self.provider = provider
        self.settings = settings
        self.policy = EnginePolicy.development() if settings.demo_mode else EnginePolicy.strict()
        self.planner = JourneyPlanner(provider, self.policy)

    # ------------------------------------------------------------------ queries
    def known_intents(self) -> list[str]:
        return sorted(self.provider.known_intents())

    def scenarios(self) -> list[DemoScenario]:
        known = set(self.known_intents())
        return [DemoScenario(id=name, title=name.replace("_", " ").capitalize(), description=spec["description"],
                             intents=sorted(spec["intents"]), facts=dict(sorted(spec["facts"].items())),
                             supported=set(spec["intents"]) <= known)
                for name, spec in sorted(ILLUSTRATIVE_JOURNEYS.items())]

    # ------------------------------------------------------------------ commands
    def plan(self, request: PlanRequest) -> JourneyResponse:
        graph = self._create(request.intents, request.facts, request.completed_task_ids)
        if not graph.intents:
            raise ApiError(422, "no_supported_intents", "None of the requested goals is supported.",
                           [{"loc": "body.intents", "type": "unsupported_intent",
                             "msg": f"Unsupported goal '{i}'."} for i in graph.unsupported_intents])
        return JourneyResponse(policy=self._policy_info(graph), graph=to_payload(graph))

    def from_message(self, message: str) -> MessageJourneyResponse:
        intents = detect_intents(message)
        known = set(self.known_intents())
        supported = [i for i in intents if i in known]
        facts, warnings = {}, []
        for fact_id, value in detect_facts(message).items():
            if self.provider.get_fact_definition(fact_id) is None:
                warnings.append(ApiWarning(code="fact_not_supported",
                                           message=f"Detected fact '{fact_id}' is not used by the current catalog."))
            else:
                facts[fact_id] = value
        warnings += [ApiWarning(code="unsupported_intent", message=f"Goal '{i}' is not supported yet.")
                     for i in intents if i not in known]
        extraction = Extraction(mode="offline", intents=intents, supported_intents=supported, facts=facts)
        if not supported:
            warnings.append(ApiWarning(code="request_not_recognized", message=(
                "No supported goal was recognized in the message. Try describing a goal such as residency, "
                "housing, family sponsorship, vehicle registration or health cards, or choose goals explicitly.")))
            return MessageJourneyResponse(recognized=False, extraction=extraction, warnings=warnings,
                                          policy=self._policy_info(None), graph=None)
        graph = self._create(supported, facts, [])
        return MessageJourneyResponse(recognized=True, extraction=extraction, warnings=warnings,
                                      policy=self._policy_info(graph), graph=to_payload(graph))

    def transition(self, state: JourneyStateIn, action: Action) -> TransitionResponse:
        before = self._create(state.requested_intents, state.facts, state.completed_task_ids, state.journey_id,
                              loc="body.state.facts")
        after = self._apply(before, state, action)
        return TransitionResponse(action=action.type, policy=self._policy_info(after), graph=to_payload(after),
                                  status_changes=_status_changes(before, after))

    # ------------------------------------------------------------------ internals
    def _apply(self, graph: JourneyGraph, state: JourneyStateIn, action: Action) -> JourneyGraph:
        planner = self.planner
        if isinstance(action, UpdateFactsAction):
            self._check_facts(action.facts, "body.action.facts")
            return self._engine(planner.update_facts, graph, action.facts)
        if isinstance(action, ForgetFactsAction):
            return planner.forget_facts(graph, action.fact_ids)   # idempotent for unknown facts
        if isinstance(action, CompleteTaskAction):
            node = _find(graph, action.task_id)
            if node is None:
                raise _unknown_task(action.task_id)
            if node.status is TaskStatus.COMPLETED:
                return graph                                       # idempotent
            if node.status is TaskStatus.NOT_APPLICABLE:
                raise ApiError(409, "task_not_applicable", "This task does not apply to the current journey.",
                               [{"loc": "body.action.task_id", "type": "task_not_applicable",
                                 "msg": f"Task '{action.task_id}' is not applicable."}])
            try:
                return planner.complete_task(graph, action.task_id)
            except UnknownTaskError:
                raise _unknown_task(action.task_id) from None
        if isinstance(action, UncompleteTaskAction):
            if _find(graph, action.task_id) is None and action.task_id not in graph.context.completed_task_ids:
                raise _unknown_task(action.task_id)
            return planner.uncomplete_task(graph, action.task_id)  # idempotent
        if isinstance(action, SetIntentsAction):
            return planner.set_intents(graph, action.intents)
        if isinstance(action, RecomputeAction):
            return graph
        raise ApiError(422, "unsupported_action", "Unsupported action type.")  # pragma: no cover

    def _create(self, intents: Iterable[str], facts: dict[str, Any], completed: Iterable[str],
                journey_id: Optional[str] = None, loc: str = "body.facts") -> JourneyGraph:
        self._check_facts(facts, loc)
        return self._engine(self.planner.create_journey, list(intents), facts, list(completed), journey_id)

    def _check_facts(self, facts: dict[str, Any], loc: str) -> None:
        """Only facts defined by the trusted provider are accepted."""
        unknown = sorted(f for f in facts if self.provider.get_fact_definition(f) is None)
        if unknown:
            raise ApiError(422, "unknown_fact", "One or more facts are not recognized.",
                           [{"loc": f"{loc}.{f}", "type": "unknown_fact", "msg": f"Unknown fact '{f}'."}
                            for f in unknown])

    @staticmethod
    def _engine(fn, *args):
        try:
            return fn(*args)
        except InvalidFactError as exc:
            raise ApiError(422, "invalid_fact_value", "A fact value has the wrong type or option.",
                           [{"loc": "facts", "type": "invalid_fact_value", "msg": str(exc)}]) from None

    def _policy_info(self, graph: Optional[JourneyGraph]) -> PolicyInfo:
        enforced = sorted(s.value for s in self.policy.enforced_statuses)
        present = bool(graph) and any(w.code == "synthetic_rules_in_use" for w in graph.warnings)
        return PolicyInfo(mode=self.settings.verification_mode, enforced_verification_statuses=enforced,
                          synthetic_rules_enforced=VerificationStatus.SYNTHETIC.value in enforced,
                          synthetic_rules_present=present,
                          notice=DEMO_NOTICE if self.settings.demo_mode else STRICT_NOTICE)


def _find(graph: JourneyGraph, task_id: str):
    return next((n for n in graph.nodes if n.id == task_id), None)


def _unknown_task(task_id: str) -> ApiError:
    return ApiError(404, "unknown_task", "That task is not part of this journey.",
                    [{"loc": "body.action.task_id", "type": "unknown_task", "msg": f"Unknown task '{task_id}'."}])


def _status_changes(before: JourneyGraph, after: JourneyGraph) -> list[StatusChange]:
    old = {n.id: n.status for n in before.nodes}
    new = {n.id: n.status for n in after.nodes}
    return [StatusChange(task_id=t, previous_status=old.get(t), status=new.get(t))
            for t in sorted(old.keys() | new.keys()) if old.get(t) != new.get(t)]
