"""Synthetic, ILLUSTRATIVE records for developing and demonstrating the engine.

!!! None of the dependencies or conditions below is an official Qatar
!!! government requirement. They are labeled ``verification_status="synthetic"``
!!! and cite ``src.synthetic.illustrative``. They exist only so the engine can be
!!! exercised until the official dataset is connected.

Service metadata and links for the four existing curated services
(``moi_national_address``, ``kahramaa_moving``, ``phcc_health_card``,
``phcc_change_center``) come from ``data/services.json`` via
``legacy_knowledge_bundle``; only the *task ordering* around them is synthetic.
"""
from __future__ import annotations

from functools import lru_cache

from .adapters import CatalogBundle, InMemoryCatalog, legacy_knowledge_bundle, merge_bundles
from .models import (
    Dependency, DependencyType, DocumentRequirement, FactDefinition, PrerequisiteMode,
    ServiceDefinition, SourceReference, TaskDefinition, VerificationStatus,
)
from .rules import all_of, eq

SYN = VerificationStatus.SYNTHETIC
SYN_SRC = "src.synthetic.illustrative"
SYN_NOTE = "Illustrative development rule. Not an official requirement; replace with verified dataset records."


def _service(id, title, provider, category, intents, required_facts=()) -> ServiceDefinition:
    return ServiceDefinition(id=id, title=title, provider=provider, category=category, intents=list(intents),
                             required_facts=list(required_facts), description=f"{title} ({SYN_NOTE})",
                             source_ids=[SYN_SRC], verification_status=SYN)


def _task(id, title, service_id, intents=(), applicability=None, documents=(), description="") -> TaskDefinition:
    return TaskDefinition(id=id, title=title, service_id=service_id, intents=list(intents),
                          applicability=applicability, required_documents=list(documents),
                          description=description or f"Illustrative step: {title}.",
                          source_ids=[SYN_SRC], verification_status=SYN)


def _after(id, target, prereqs, explanation, mode=PrerequisiteMode.ALL_OF, condition=None,
           status=SYN) -> Dependency:
    return Dependency(id=id, target_task_id=target, type=DependencyType.TASK, prerequisite_task_ids=list(prereqs),
                      mode=mode, condition=condition, source_ids=[SYN_SRC], verification_status=status,
                      explanation=explanation)


def _needs_fact(id, target, requirement, explanation, status=SYN) -> Dependency:
    return Dependency(id=id, target_task_id=target, type=DependencyType.FACT, requirement=requirement,
                      source_ids=[SYN_SRC], verification_status=status, explanation=explanation)


NO_QID = eq("residency.has_qid", False)
RENTING = eq("housing.renting", True)
OWNS_HOME = eq("housing.renting", False)
OWNS_VEHICLE = eq("vehicle.owns_vehicle", True)

FACTS = [
    FactDefinition(id="residency.has_qid", value_type="boolean",
                   question="Do you already hold a Qatar ID (QID)? Please do not share the number."),
    FactDefinition(id="residency.basis", value_type="enum", options=["employment", "family", "investment", "other"],
                   question="What is the basis of your residency (employment, family, investment or other)?"),
    FactDefinition(id="housing.renting", value_type="boolean",
                   question="Are you renting your home (rather than owning it)?"),
    FactDefinition(id="family.spouse_joining", value_type="boolean",
                   question="Is your spouse planning to join you in Qatar?"),
    FactDefinition(id="documents.marriage_certificate_attested", value_type="boolean",
                   question="Do you have an attested marriage certificate? (No need to upload it.)"),
    FactDefinition(id="vehicle.owns_vehicle", value_type="boolean",
                   question="Do you own (or are you buying) a vehicle to register?"),
    FactDefinition(id="vehicle.purchase_type", value_type="enum", options=["new", "used"],
                   question="Is the vehicle new or used?"),
    FactDefinition(id="documents.qatar_driving_license", value_type="boolean",
                   question="Do you hold a Qatar driving licence?"),
    FactDefinition(id="health.has_health_card", value_type="boolean",
                   question="Do you already have a valid PHCC health card?"),
]

SERVICES = [
    _service("syn.svc.residence_permit", "Residence permit issuance (illustrative)", "Ministry of Interior (illustrative)",
             "residency", ["residency_setup"], required_facts=["residency.basis"]),
    _service("syn.svc.tenancy_registration", "Tenancy contract registration (illustrative)", "Illustrative agency",
             "housing", ["housing_setup"]),
    _service("syn.svc.family_residence", "Family residence sponsorship (illustrative)", "Ministry of Interior (illustrative)",
             "family", ["family_sponsorship"]),
    _service("syn.svc.vehicle_registration", "Vehicle registration (illustrative)", "Illustrative traffic authority",
             "transport", ["vehicle_registration"]),
]

T = {
    "medical": "syn.residency.medical_exam",
    "biometrics": "syn.residency.biometrics",
    "permit": "syn.residency.permit_issuance",
    "qid": "syn.residency.qid_collection",
    "lease": "syn.housing.lease_registration",
    "title": "syn.housing.ownership_record",
    "utilities": "syn.housing.utilities_connection",
    "address": "syn.housing.national_address",
    "family_visa": "syn.family.visa_application",
    "entry": "syn.family.entry_permit",
    "spouse_rp": "syn.family.spouse_residence",
    "insurance": "syn.vehicle.insurance",
    "inspection": "syn.vehicle.inspection",
    "registration": "syn.vehicle.registration",
    "health_card": "syn.health.health_card_request",
    "change_center": "syn.health.change_center",
}

TASKS = [
    # residency_setup -------------------------------------------------------
    _task(T["medical"], "Complete residency medical examination", "syn.svc.residence_permit", applicability=NO_QID),
    _task(T["biometrics"], "Provide biometrics (fingerprints)", "syn.svc.residence_permit", applicability=NO_QID),
    _task(T["permit"], "Residence permit issued", "syn.svc.residence_permit", applicability=NO_QID),
    _task(T["qid"], "Collect your Qatar ID", "syn.svc.residence_permit", ["residency_setup"], applicability=NO_QID),
    # housing_setup ---------------------------------------------------------
    _task(T["lease"], "Register / authenticate your tenancy contract", "syn.svc.tenancy_registration",
          applicability=RENTING),
    _task(T["title"], "Confirm your property ownership record", "syn.svc.tenancy_registration",
          applicability=OWNS_HOME),
    _task(T["utilities"], "Arrange electricity and water for your home", "kahramaa_moving", ["housing_setup"]),
    _task(T["address"], "Register or update your National Address", "moi_national_address", ["housing_setup"]),
    # family_sponsorship ----------------------------------------------------
    _task(T["family_visa"], "Apply for a family residence visa for your spouse", "syn.svc.family_residence",
          applicability=eq("family.spouse_joining", True),
          documents=[DocumentRequirement(fact="documents.marriage_certificate_attested",
                                         label="Attested marriage certificate", source_ids=[SYN_SRC],
                                         verification_status=SYN)]),
    _task(T["entry"], "Receive your spouse's entry permit", "syn.svc.family_residence",
          applicability=eq("family.spouse_joining", True)),
    _task(T["spouse_rp"], "Complete your spouse's residence permit after arrival", "syn.svc.family_residence",
          ["family_sponsorship"], applicability=eq("family.spouse_joining", True)),
    # vehicle_registration --------------------------------------------------
    _task(T["insurance"], "Buy vehicle insurance", "syn.svc.vehicle_registration", applicability=OWNS_VEHICLE),
    _task(T["inspection"], "Pass vehicle technical inspection", "syn.svc.vehicle_registration",
          applicability=all_of(OWNS_VEHICLE, eq("vehicle.purchase_type", "used"))),
    _task(T["registration"], "Register the vehicle in your name", "syn.svc.vehicle_registration",
          ["vehicle_registration"], applicability=OWNS_VEHICLE),
    # health ----------------------------------------------------------------
    _task(T["health_card"], "Request a PHCC health card", "phcc_health_card", ["health_card"],
          applicability=eq("health.has_health_card", False)),
    _task(T["change_center"], "Request a change of PHCC health center", "phcc_change_center",
          ["health_center_change"]),
]

DEPENDENCIES = [
    _after("syn.dep.permit_after_checks", T["permit"], [T["medical"], T["biometrics"]],
           "Illustrative: the permit follows the medical exam and biometrics."),
    _after("syn.dep.qid_after_permit", T["qid"], [T["permit"]], "Illustrative: the ID card follows permit issuance."),
    _after("syn.dep.lease_needs_qid", T["lease"], [T["qid"]], "Illustrative: tenancy registration uses your QID."),
    _after("syn.dep.utilities_need_qid", T["utilities"], [T["qid"]], "Illustrative: a utility account uses your QID."),
    _after("syn.dep.utilities_need_lease_if_renting", T["utilities"], [T["lease"]],
           "Illustrative: renters register their tenancy before opening a utility account.", condition=RENTING),
    _after("syn.dep.address_after_utilities", T["address"], [T["utilities"]],
           "Illustrative: the National Address form references your electricity number."),
    _after("syn.dep.family_needs_qid", T["family_visa"], [T["qid"]], "Illustrative: the sponsor needs their own QID."),
    _after("syn.dep.family_needs_housing_proof", T["family_visa"], [T["lease"], T["title"]],
           "Illustrative: proof of housing — EITHER a registered tenancy OR an ownership record.",
           mode=PrerequisiteMode.ANY_OF),
    _after("syn.dep.entry_after_visa", T["entry"], [T["family_visa"]], "Illustrative: entry permit follows approval."),
    _after("syn.dep.spouse_rp_after_entry", T["spouse_rp"], [T["entry"]], "Illustrative: residence after entry."),
    _after("syn.dep.registration_needs_checks", T["registration"], [T["insurance"], T["inspection"]],
           "Illustrative: insurance and (for used cars) inspection come first."),
    _after("syn.dep.registration_needs_qid", T["registration"], [T["qid"]], "Illustrative: registration uses your QID."),
    _needs_fact("syn.dep.registration_driving_licence", T["registration"], eq("documents.qatar_driving_license", True),
                "Possibly a Qatar driving licence is needed (UNVERIFIED example — never blocks).",
                status=VerificationStatus.UNVERIFIED),
    _after("syn.dep.health_card_needs_qid", T["health_card"], [T["qid"]], "Illustrative: the health card uses your QID."),
    _after("syn.dep.change_center_after_address", T["change_center"], [T["address"]],
           "Illustrative: centers are assigned by your registered address."),
    _needs_fact("syn.dep.change_center_needs_card", T["change_center"], eq("health.has_health_card", True),
                "Illustrative: changing center requires an existing health card."),
]

SOURCES = [SourceReference(id=SYN_SRC, title="Synthetic illustrative rule set", publisher="QatarOne development team",
                           verification_status=SYN, note=SYN_NOTE)]


def synthetic_bundle() -> CatalogBundle:
    return CatalogBundle(services=SERVICES, tasks=TASKS, dependencies=DEPENDENCIES, facts=FACTS, sources=SOURCES)


@lru_cache(maxsize=1)
def fixture_catalog() -> InMemoryCatalog:
    """Synthetic records + the existing curated service records."""
    return InMemoryCatalog(merge_bundles(legacy_knowledge_bundle(), synthetic_bundle()))


#: Illustrative multi-intent journeys used by the demo and tests.
ILLUSTRATIVE_JOURNEYS = {
    "new_employee_full_setup": {
        "description": "Just arrived for work, renting in Lusail, spouse joining next month, wants a car.",
        "intents": ["residency_setup", "housing_setup", "family_sponsorship", "vehicle_registration"],
        "facts": {"residency.has_qid": False, "housing.renting": True, "family.spouse_joining": True},
    },
    "resident_moving_home": {
        "description": "Existing resident moving to a rented flat who wants to switch health center.",
        "intents": ["housing_setup", "health_center_change"],
        "facts": {"residency.has_qid": True, "housing.renting": True, "health.has_health_card": True},
    },
    "homeowner_family_arrival": {
        "description": "Resident homeowner bringing a spouse and requesting a first health card.",
        "intents": ["family_sponsorship", "health_card"],
        "facts": {"residency.has_qid": True, "housing.renting": False, "family.spouse_joining": True,
                  "health.has_health_card": False},
    },
    "used_car_purchase": {
        "description": "Resident buying a used car.",
        "intents": ["vehicle_registration"],
        "facts": {"residency.has_qid": True, "vehicle.owns_vehicle": True, "vehicle.purchase_type": "used"},
    },
}
