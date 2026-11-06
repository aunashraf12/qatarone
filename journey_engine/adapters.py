"""Data-provider contract between the journey engine and the services dataset.

The engine only talks to a ``ServiceDataProvider``. Today it is backed by an
``InMemoryCatalog`` loaded from synthetic fixtures plus the existing curated
``data/services.json`` records (via ``legacy_knowledge_bundle``). The dataset
workstream can later supply its own provider, or simply produce a
``CatalogBundle`` JSON file and use ``load_catalog``. See
``docs/journey_engine.md`` for the field-by-field mapping.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from .models import (
    Dependency, FactDefinition, JourneyWarning, ServiceDefinition, SourceReference,
    TaskDefinition, VerificationStatus,
)


@runtime_checkable
class ServiceDataProvider(Protocol):
    """Read-only access to service, task, dependency and evidence records."""

    def known_intents(self) -> list[str]: ...

    def tasks_for_intent(self, intent: str) -> list[TaskDefinition]: ...

    def get_task(self, task_id: str) -> Optional[TaskDefinition]: ...

    def get_service(self, service_id: str) -> Optional[ServiceDefinition]: ...

    def dependencies_for_task(self, task_id: str) -> list[Dependency]: ...

    def get_fact_definition(self, fact_id: str) -> Optional[FactDefinition]: ...

    def get_source(self, source_id: str) -> Optional[SourceReference]: ...

    def load_warnings(self) -> list[JourneyWarning]: ...


class CatalogBundle(BaseModel):
    """Serializable bundle of records — the file format for dataset hand-off."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    services: list[ServiceDefinition] = Field(default_factory=list)
    tasks: list[TaskDefinition] = Field(default_factory=list)
    dependencies: list[Dependency] = Field(default_factory=list)
    facts: list[FactDefinition] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)


def merge_bundles(*bundles: CatalogBundle) -> CatalogBundle:
    merged = CatalogBundle()
    for bundle in bundles:
        merged.services.extend(bundle.services)
        merged.tasks.extend(bundle.tasks)
        merged.dependencies.extend(bundle.dependencies)
        merged.facts.extend(bundle.facts)
        merged.sources.extend(bundle.sources)
    return merged


class InMemoryCatalog:
    """Dictionary-backed ``ServiceDataProvider``.

    Duplicate records with identical content are merged silently. Conflicting
    duplicates keep the first record and emit a ``conflicting_record`` warning
    (surfaced in every journey) rather than guessing which one is right.
    """

    def __init__(self, bundle: CatalogBundle):
        self._warnings: list[JourneyWarning] = []
        self.services = self._index("service", bundle.services)
        self.tasks = self._index("task", bundle.tasks)
        self.dependencies = self._index("dependency", bundle.dependencies)
        self.facts = self._index("fact", bundle.facts)
        self.sources = self._index("source", bundle.sources)
        self._deps_by_target: dict[str, list[Dependency]] = {}
        for dep in self.dependencies.values():
            self._deps_by_target.setdefault(dep.target_task_id, []).append(dep)
        for deps in self._deps_by_target.values():
            deps.sort(key=lambda d: d.id)

    def _index(self, kind: str, records: Iterable) -> dict:
        index: dict = {}
        for record in records:
            existing = index.get(record.id)
            if existing is None:
                index[record.id] = record
            elif existing != record:
                self._warnings.append(JourneyWarning(
                    code="conflicting_record",
                    message=f"Two different {kind} records share id '{record.id}'; the first was kept.",
                    task_id=record.id if kind == "task" else None,
                    dependency_id=record.id if kind == "dependency" else None,
                ))
        return dict(sorted(index.items()))

    # -- ServiceDataProvider -------------------------------------------------
    def known_intents(self) -> list[str]:
        intents = {i for t in self.tasks.values() for i in t.intents}
        intents |= {i for s in self.services.values() for i in s.intents}
        return sorted(intents)

    def tasks_for_intent(self, intent: str) -> list[TaskDefinition]:
        """Tasks listing the intent, plus tasks with no intents of their own
        whose *service* lists it."""
        found = []
        for task in self.tasks.values():
            if intent in task.intents:
                found.append(task)
            elif not task.intents and task.service_id in self.services \
                    and intent in self.services[task.service_id].intents:
                found.append(task)
        return found

    def get_task(self, task_id: str) -> Optional[TaskDefinition]:
        return self.tasks.get(task_id)

    def get_service(self, service_id: str) -> Optional[ServiceDefinition]:
        return self.services.get(service_id)

    def dependencies_for_task(self, task_id: str) -> list[Dependency]:
        return list(self._deps_by_target.get(task_id, []))

    def get_fact_definition(self, fact_id: str) -> Optional[FactDefinition]:
        return self.facts.get(fact_id)

    def get_source(self, source_id: str) -> Optional[SourceReference]:
        return self.sources.get(source_id)

    def load_warnings(self) -> list[JourneyWarning]:
        return list(self._warnings)

    def to_bundle(self) -> CatalogBundle:
        return CatalogBundle(
            services=list(self.services.values()), tasks=list(self.tasks.values()),
            dependencies=list(self.dependencies.values()), facts=list(self.facts.values()),
            sources=list(self.sources.values()),
        )


def load_catalog(path: str | Path) -> InMemoryCatalog:
    """Load a ``CatalogBundle`` JSON file (validates every record)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return InMemoryCatalog(CatalogBundle.model_validate(data))


def legacy_knowledge_bundle(records: Optional[list[dict]] = None) -> CatalogBundle:
    """Map the existing curated ``data/services.json`` records into the engine.

    Only service metadata and official source links are mapped. The free-text
    ``requirements`` strings are kept as metadata, NOT converted into
    machine-enforced rules, because they were written as guidance.
    """
    if records is None:
        from knowledge import SERVICES as records  # existing read-only module
    services, sources = [], []
    for record in records:
        source_id = f"src.{record['id']}"
        status = VerificationStatus.VERIFIED if record.get("verified_on") else VerificationStatus.UNVERIFIED
        sources.append(SourceReference(
            id=source_id, title=record["title"], publisher=record.get("agency"),
            url=record.get("source_url"), retrieved_on=record.get("verified_on"),
            verification_status=status,
        ))
        services.append(ServiceDefinition(
            id=record["id"], title=record["title"], provider=record.get("agency", "Unknown"),
            category=record.get("category", "general"), description=record.get("summary", ""),
            service_url=record.get("service_url"), source_ids=[source_id],
            verification_status=status,
            metadata={"guidance_requirements": list(record.get("requirements", []))},
        ))
    return CatalogBundle(services=services, sources=sources)
