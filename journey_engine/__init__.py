"""QatarOne multi-intent dependency graph engine.

Quick start::

    from journey_engine import JourneyPlanner, fixture_catalog, to_json

    planner = JourneyPlanner(fixture_catalog())
    graph = planner.create_journey(["housing_setup", "vehicle_registration"], {"housing.renting": True})
    graph = planner.update_facts(graph, {"vehicle.owns_vehicle": False})
    graph = planner.complete_task(graph, graph.ready_task_ids[0])
    print(to_json(graph))

See ``docs/journey_engine.md``.
"""
from .adapters import CatalogBundle, InMemoryCatalog, ServiceDataProvider, legacy_knowledge_bundle, load_catalog, merge_bundles
from .fixtures import ILLUSTRATIVE_JOURNEYS, fixture_catalog, synthetic_bundle
from .models import (
    Condition, Dependency, DependencyType, DocumentRequirement, FactDefinition, JourneyGraph, PrerequisiteMode,
    ServiceDefinition, SourceReference, TaskDefinition, TaskStatus, Tri, UserContext, VerificationStatus,
)
from .planner import EnginePolicy, InvalidFactError, JourneyPlanner, UnknownTaskError, build_journey
from .rules import evaluate
from .serializer import SCHEMA_VERSION, to_dict, to_json, to_payload

__all__ = [
    "CatalogBundle", "Condition", "Dependency", "DependencyType", "DocumentRequirement", "EnginePolicy",
    "FactDefinition", "ILLUSTRATIVE_JOURNEYS", "InMemoryCatalog", "InvalidFactError", "JourneyGraph",
    "JourneyPlanner", "PrerequisiteMode", "SCHEMA_VERSION", "ServiceDataProvider", "ServiceDefinition",
    "SourceReference", "TaskDefinition", "TaskStatus", "Tri", "UnknownTaskError", "UserContext",
    "VerificationStatus", "build_journey", "evaluate", "fixture_catalog", "legacy_knowledge_bundle",
    "load_catalog", "merge_bundles", "synthetic_bundle", "to_dict", "to_json", "to_payload",
]
