"""Bridge official KB records to the existing journey planner contract.

Only unconditional, reviewed, quoted state prerequisites may block. Natural
language conditions and machine-extracted rules remain advisory. Producer
links are not converted into mandatory steps: obtaining a state can have
multiple routes, and the app must ask the user rather than choose one.
"""
from functools import lru_cache
from hashlib import sha256

from knowledge import get_knowledge_base
from knowledge_base.adapter import to_app_record
from .adapters import CatalogBundle, InMemoryCatalog, legacy_knowledge_bundle, merge_bundles
from .models import (Condition, Dependency, DependencyType, FactDefinition, ServiceDefinition,
                     SourceReference, TaskDefinition, VerificationStatus)


GOALS = {
    "residency_setup": ["svc.request-to-issue-or-reactivate-residence-permit-by-visa-number"],
    "housing_setup": ["svc.request-to-add-or-update-national-address-for-individuals",
                      "svc.register-moving-to-new-premises"],
    "vehicle_registration": ["svc.request-vehicle-registration-and-licensing"],
    "health_card": ["phcc_health_card"],
    "health_center_change": ["phcc_change_center"],
    # Family residence is not mapped to the similarly named family VISIT visa.
}


def service_intent(service_id):
    """Stable API-safe goal id; canonical IDs remain in task/service records."""
    return "service_" + sha256(service_id.encode()).hexdigest()[:16]


def state_fact(state_id):
    return "kb." + state_id.removeprefix("state:").replace(":", "_")


@lru_cache(maxsize=1)
def knowledge_catalog():
    kb = get_knowledge_base()
    bundle = CatalogBundle()
    # Preserve the four more carefully scoped PHCC/MOI/Kahramaa records.
    legacy = legacy_knowledge_bundle()
    known_services = {}
    for sid, record in sorted(kb.services.items()):
        if record.verification_status.value not in ("source_extracted", "reviewed") or record.lifecycle.in_current_portal is False:
            continue
        adapted = to_app_record(kb, sid)
        if adapted:
            known_services[sid] = adapted
    legacy_records = {s.id: s for s in legacy.services}
    for sid in [*known_services, *legacy_records]:
        adapted = known_services.get(sid)
        status = VerificationStatus.UNVERIFIED
        intents = [service_intent(sid)] + [goal for goal, ids in GOALS.items() if sid in ids]
        if adapted:
            source_id = "kb.source." + sha256(sid.encode()).hexdigest()[:16]
            status = VerificationStatus.VERIFIED if adapted["verification_status"] == "reviewed" else status
            bundle.sources.append(SourceReference(
                id=source_id, title=adapted["title"], publisher=adapted["agency"],
                url=adapted["source_url"], retrieved_on=adapted["verified_on"], verification_status=status,
                note="AI-reviewed against official text, not government/expert approval." if status == VerificationStatus.VERIFIED else "Automatically extracted official source text; review required."))
            description = adapted["summary"]
            if adapted["requirements"]:
                description += " Published requirements: " + "; ".join(adapted["requirements"])
            if adapted["unknown_fields"]:
                description += " Unknown/not published: " + ", ".join(adapted["unknown_fields"]) + "."
            description += " " + " ".join(adapted["caveats"])
            definition = ServiceDefinition(
                id=sid, title=adapted["title"], provider=adapted["agency"] or "Unknown",
                category="government_services", description=description.strip(), intents=intents,
                service_url=adapted["service_url"], source_ids=[source_id], verification_status=status,
                metadata={"unknown_fields": adapted["unknown_fields"], "caveats": adapted["caveats"],
                          "guidance_requirements": adapted["requirements"]})
        else:
            definition = legacy_records[sid].model_copy(update={"intents": intents})
        bundle.services.append(definition)
        bundle.tasks.append(TaskDefinition(
            id=sid, service_id=sid, title=definition.title, description=definition.description,
            intents=intents, source_ids=definition.source_ids, verification_status=definition.verification_status,
            metadata=definition.metadata))
    for state in kb.states.values():
        bundle.facts.append(FactDefinition(id=state_fact(state.node_id), question="Please confirm: " + state.label_en + "?",
                                           value_type="boolean", description=state.description))
    for sid in known_services:
        for dep in kb.get_dependencies(sid, as_models=True):
            if dep.source_type.value != "state" or dep.source_node not in kb.states:
                continue
            if dep.relationship.value not in ("required_prerequisite", "conditional_prerequisite"):
                continue
            if not dep.evidence:
                continue
            # A quoted, reviewed edge alone is insufficient when the condition
            # is free text: it cannot safely be evaluated as a boolean.
            enforce = (dep.blocking and dep.verification_status.value == "reviewed"
                       and dep.relationship.value == "required_prerequisite" and not dep.condition
                       and all(e.quote and e.chunk_id in kb.chunks and e.quote in kb.chunks[e.chunk_id].text
                               for e in dep.evidence))
            source_ids = []
            for i, evidence in enumerate(dep.evidence):
                chunk = kb.chunks.get(evidence.chunk_id)
                source = kb.sources.get(chunk.source_id) if chunk else None
                if not source:
                    continue
                source_id = "kb.evidence." + sha256(f"{dep.dependency_id}:{i}".encode()).hexdigest()[:16]
                bundle.sources.append(SourceReference(
                    id=source_id, title=source.title or "Official source", url=source.url,
                    verification_status=VerificationStatus.VERIFIED if enforce else VerificationStatus.UNVERIFIED,
                    note=evidence.quote))
                source_ids.append(source_id)
            if not source_ids:
                continue
            explanation = dep.explanation
            if dep.condition:
                explanation += " Applies when: " + dep.condition
            bundle.dependencies.append(Dependency(
                id=dep.dependency_id, target_task_id=sid, type=DependencyType.FACT,
                requirement=Condition(op="equals", fact=state_fact(dep.source_node), value=True),
                source_ids=source_ids,
                verification_status=VerificationStatus.VERIFIED if enforce else VerificationStatus.UNVERIFIED,
                explanation=explanation))
    # Only bring legacy evidence, not duplicate service definitions.
    return InMemoryCatalog(merge_bundles(bundle, CatalogBundle(sources=legacy.sources)))
