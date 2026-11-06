"""Builders for tiny catalogs with fictional ids (example_task_A, ...)."""
from journey_engine import (
    CatalogBundle, Dependency, DependencyType, FactDefinition, InMemoryCatalog, JourneyPlanner,
    PrerequisiteMode, ServiceDefinition, SourceReference, TaskDefinition, VerificationStatus,
)

V = VerificationStatus.VERIFIED
U = VerificationStatus.UNVERIFIED
S = VerificationStatus.SYNTHETIC
SRC = "official_source_001"


def task(id, intents=(), applicability=None, status=V, service="example_service_A", documents=()):
    return TaskDefinition(id=id, title=f"Title {id}", service_id=service, intents=list(intents),
                          applicability=applicability, required_documents=list(documents),
                          source_ids=[SRC], verification_status=status)


def after(id, target, prereqs, mode=PrerequisiteMode.ALL_OF, condition=None, status=V):
    return Dependency(id=id, target_task_id=target, type=DependencyType.TASK, prerequisite_task_ids=list(prereqs),
                      mode=mode, condition=condition, source_ids=[SRC], verification_status=status,
                      explanation=f"{target} needs {', '.join(prereqs)}")


def needs(id, target, requirement, condition=None, status=V):
    return Dependency(id=id, target_task_id=target, type=DependencyType.FACT, requirement=requirement,
                      condition=condition, source_ids=[SRC], verification_status=status,
                      explanation=f"{target} requirement")


def bool_fact(id):
    return FactDefinition(id=id, question=f"Question about {id}?", value_type="boolean")


def catalog(tasks, deps=(), facts=(), services=None, sources=None):
    services = services if services is not None else [ServiceDefinition(
        id="example_service_A", title="Example service A", provider="Example agency", category="example",
        source_ids=[SRC], verification_status=V)]
    sources = sources if sources is not None else [SourceReference(
        id=SRC, title="Example official source", url="https://example.invalid/source", verification_status=V)]
    return InMemoryCatalog(CatalogBundle(services=services, tasks=list(tasks), dependencies=list(deps),
                                         facts=list(facts), sources=sources))


def planner(tasks, deps=(), facts=(), **kwargs):
    return JourneyPlanner(catalog(tasks, deps, facts, **kwargs))
