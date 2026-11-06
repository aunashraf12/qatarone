"""Strict data models for the QatarOne government-services knowledge base.

Design rules (enforced by validators and `scripts/validate_dataset.py`):

* Unknown is not the same as "not required". Every optional fact is wrapped in a
  ``Known*`` structure that carries a ``status`` (``known`` / ``unknown`` /
  ``not_applicable`` / ``conflicting``) plus evidence IDs. A bare ``None`` never
  means "no requirement".
* Every substantive claim (fee, document, eligibility rule, mandatory
  prerequisite) must reference at least one ``EvidenceChunk`` id.
* Structured fields are kept separate from raw text so downstream agents never
  need to parse prose to find requirements.

Models are Pydantic v2 and serialise to JSONL with ``model_dump(mode="json")``.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class Lang(str, Enum):
    en = "en"
    ar = "ar"


class FactStatus(str, Enum):
    """State of a single fact. ``unknown`` != ``not_applicable``."""

    known = "known"                    # stated explicitly in an official source
    unknown = "unknown"                # not found in any accessible source
    not_applicable = "not_applicable"  # source explicitly says none / not required
    conflicting = "conflicting"        # sources disagree -> see Conflict records


class VerificationStatus(str, Enum):
    catalog_only = "catalog_only"            # only the open-data directory row
    source_extracted = "source_extracted"    # official page fetched + parsed automatically
    reviewed = "reviewed"                    # extracted fields checked by a reviewer against the source text
    stale = "stale"                          # source no longer reachable / not in current portal
    unverified = "unverified"


class LicenseClass(str, Enum):
    open_data_cc_by = "open_data_cc_by"      # downloaded under an open licence (CC BY 4.0)
    official_web_page = "official_web_page"  # official government page; facts + short passages kept with attribution
    curated = "curated"                      # project-authored curation referencing official evidence


class ServiceMode(str, Enum):
    online = "online"
    offline = "offline"
    hybrid = "hybrid"
    unknown = "unknown"


class ApplicantType(str, Enum):
    citizen = "citizen"
    resident = "resident"
    visitor = "visitor"
    gcc_national = "gcc_national"
    business = "business"
    government_entity = "government_entity"
    sponsor = "sponsor"
    unknown = "unknown"


class RequirementKind(str, Enum):
    eligibility = "eligibility"
    document = "document"
    precondition_state = "precondition_state"   # e.g. holds a valid QID
    account = "account"                         # e.g. Metrash account / NAS login
    other = "other"


class Necessity(str, Enum):
    mandatory = "mandatory"
    conditional = "conditional"
    optional = "optional"
    unknown = "unknown"


class NodeType(str, Enum):
    service = "service"
    state = "state"          # a user state, e.g. has_valid_qid
    document = "document"    # a document the user must hold


class DependencyType(str, Enum):
    required_prerequisite = "required_prerequisite"
    conditional_prerequisite = "conditional_prerequisite"
    documentary_requirement = "documentary_requirement"
    recommended_sequence = "recommended_sequence"
    related_independent = "related_independent"
    unverified_possible = "unverified_possible"


BLOCKING_TYPES = {DependencyType.required_prerequisite, DependencyType.conditional_prerequisite,
                  DependencyType.documentary_requirement}


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
class Source(_Strict):
    source_id: str
    url: str
    title: Optional[str] = None
    publisher: Optional[str] = None
    language: Optional[Lang] = None
    source_type: Literal["open_dataset", "service_page", "sitemap", "external_portal", "curation"]
    license_class: LicenseClass
    license: Optional[str] = None
    license_url: Optional[str] = None
    attribution: Optional[str] = None
    retrieved_at: Optional[datetime] = None
    published_at: Optional[datetime] = None
    source_updated_at: Optional[datetime] = None
    content_sha256: Optional[str] = None
    http_status: Optional[int] = None
    retrieval_status: Literal["ok", "failed", "not_attempted", "blocked", "redirected"] = "ok"
    retrieval_method: Optional[str] = None
    notes: Optional[str] = None


class EvidenceChunk(_Strict):
    chunk_id: str
    source_id: str
    service_id: Optional[str] = None
    language: Lang
    section: str                    # normalised section key, e.g. "fees", "steps"
    section_title: Optional[str] = None   # original heading text
    text: str
    char_len: int = 0
    sha256: str
    retrieved_at: Optional[datetime] = None

    @model_validator(mode="after")
    def _len(self):
        self.char_len = len(self.text)
        if not self.text.strip():
            raise ValueError("evidence chunk text is empty")
        return self


class EvidenceRef(_Strict):
    """Pointer from a structured claim to the passage that supports it."""

    chunk_id: str
    quote: Optional[str] = None     # exact substring of the chunk text (checked by the validator)


# ---------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------
class KnownText(_Strict):
    status: FactStatus = FactStatus.unknown
    value_en: Optional[str] = None
    value_ar: Optional[str] = None
    evidence: List[EvidenceRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ev(self):
        if self.status in (FactStatus.known, FactStatus.not_applicable) and not self.evidence:
            raise ValueError("known/not_applicable facts require evidence")
        return self


class FeeItem(_Strict):
    amount_qar: Optional[float] = None
    description: str
    applies_to: Optional[str] = None
    evidence: List[EvidenceRef]


class Fees(_Strict):
    status: FactStatus = FactStatus.unknown
    is_free: Optional[bool] = None           # True only if source explicitly says no fees
    is_paid: Optional[bool] = None
    variable: Optional[bool] = None
    items: List[FeeItem] = Field(default_factory=list)
    raw_en: Optional[str] = None
    raw_ar: Optional[str] = None
    evidence: List[EvidenceRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ev(self):
        if self.status != FactStatus.unknown and not self.evidence:
            raise ValueError("fee status other than unknown requires evidence")
        if self.is_free and self.items and any((i.amount_qar or 0) > 0 for i in self.items):
            raise ValueError("fees marked free but positive fee items present")
        return self


class Step(_Strict):
    order: int
    phase: Optional[str] = None      # e.g. "Applying Online" / "Applying Offline" when the source groups steps
    text_en: Optional[str] = None
    text_ar: Optional[str] = None
    evidence: List[EvidenceRef] = Field(default_factory=list)


class Channel(_Strict):
    channel: Literal["metrash", "moi_eservices_portal", "hukoomi", "agency_portal", "service_center",
                     "mobile_app", "phone", "email", "other"]
    name: Optional[str] = None
    url: Optional[str] = None
    explicitly_documented: bool = True
    evidence: List[EvidenceRef] = Field(default_factory=list)


class Requirement(_Strict):
    requirement_id: str
    service_id: str
    kind: RequirementKind
    necessity: Necessity = Necessity.unknown
    text_en: Optional[str] = None
    text_ar: Optional[str] = None
    applicant_category: Optional[str] = None       # e.g. "residents", "companies"
    condition: Optional[str] = None                # human-readable condition (if conditional)
    document_name: Optional[str] = None
    original_required: Optional[bool] = None       # None = not stated
    copy_accepted: Optional[bool] = None
    attestation_required: Optional[bool] = None
    readiness_checkable: bool = False              # can a future document-readiness module check it?
    readiness_fields: List[str] = Field(default_factory=list)   # e.g. ["expiry_date"]
    state_node: Optional[str] = None               # links to a user-state node in the graph
    extraction_method: Literal["section_parse", "pattern", "curated"] = "section_parse"
    verification_status: VerificationStatus = VerificationStatus.source_extracted
    evidence: List[EvidenceRef]

    @field_validator("evidence")
    @classmethod
    def _need_ev(cls, v):
        if not v:
            raise ValueError("requirements must cite evidence")
        return v


class Lifecycle(_Strict):
    catalog_created_at: Optional[datetime] = None
    catalog_updated_at: Optional[datetime] = None
    page_last_updated: Optional[datetime] = None
    in_current_portal: Optional[bool] = None       # present in the current Hukoomi sitemap
    flags: List[str] = Field(default_factory=list)  # e.g. legacy_metrash2_reference, external_url_missing


class UsageStats(_Strict):
    users_by_year: Optional[int] = None
    page_views: Optional[int] = None
    as_of: Optional[datetime] = None


class Service(_Strict):
    schema_version: str = SCHEMA_VERSION
    service_id: str
    slug: Optional[str] = None                     # current Hukoomi slug (may differ from the catalog slug)
    aliases: List[str] = Field(default_factory=list)  # other IDs / legacy slugs resolving to this service
    title_en: Optional[str] = None
    title_ar: Optional[str] = None
    alt_names: List[str] = Field(default_factory=list)
    search_terms: List[str] = Field(default_factory=list)
    provider_en: Optional[str] = None
    provider_ar: Optional[str] = None
    provider_code: Optional[str] = None
    is_moi: bool = False
    is_health: bool = False
    tier: Literal[1, 2, 3] = 3
    category_en: Optional[str] = None
    category_ar: Optional[str] = None
    subcategories_en: List[str] = Field(default_factory=list)
    subcategories_ar: List[str] = Field(default_factory=list)
    service_type: Optional[str] = None
    service_mode: ServiceMode = ServiceMode.unknown
    description_en: KnownText = Field(default_factory=KnownText)
    description_ar: KnownText = Field(default_factory=KnownText)
    applicant_types: List[ApplicantType] = Field(default_factory=list)
    applicant_types_evidence: List[EvidenceRef] = Field(default_factory=list)
    metrash: Literal["explicitly_supported", "not_stated"] = "not_stated"
    metrash_evidence: List[EvidenceRef] = Field(default_factory=list)
    channels: List[Channel] = Field(default_factory=list)
    official_urls: Dict[str, str] = Field(default_factory=dict)   # page_en, page_ar, apply_en, apply_ar
    application_steps: List[Step] = Field(default_factory=list)
    steps_status: FactStatus = FactStatus.unknown
    fees: Fees = Field(default_factory=Fees)
    processing_time: KnownText = Field(default_factory=KnownText)
    validity: KnownText = Field(default_factory=KnownText)
    additional_info_en: Optional[str] = None
    additional_info_ar: Optional[str] = None
    requirement_ids: List[str] = Field(default_factory=list)
    eligibility_status: FactStatus = FactStatus.unknown
    documents_status: FactStatus = FactStatus.unknown
    dependency_ids: List[str] = Field(default_factory=list)
    related_service_ids: List[str] = Field(default_factory=list)
    source_ids: List[str] = Field(default_factory=list)
    catalog_record_ids: List[str] = Field(default_factory=list)
    usage: Optional[UsageStats] = None
    lifecycle: Lifecycle = Field(default_factory=Lifecycle)
    verification_status: VerificationStatus = VerificationStatus.catalog_only
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    last_verified_at: Optional[datetime] = None
    review_notes: Optional[str] = None

    @model_validator(mode="after")
    def _metrash(self):
        if self.metrash == "explicitly_supported" and not self.metrash_evidence:
            raise ValueError("Metrash support must cite evidence")
        return self


class StateNode(_Strict):
    """A user state that services may require, e.g. ``state:has_valid_qid``."""

    node_id: str
    label_en: str
    label_ar: Optional[str] = None
    description: Optional[str] = None
    satisfied_by_service_ids: List[str] = Field(default_factory=list)  # services that can produce the state


class Dependency(_Strict):
    dependency_id: str
    source_node: str           # prerequisite (service_id, state:..., doc:...)
    source_type: NodeType
    target_node: str           # dependent (usually a service_id)
    target_type: NodeType
    relationship: DependencyType
    condition: Optional[str] = None
    explanation: str
    evidence: List[EvidenceRef] = Field(default_factory=list)
    verification_status: VerificationStatus
    blocking: bool = False
    extraction_method: Literal["pattern", "curated", "hukoomi_related"]
    last_verified_at: Optional[datetime] = None

    @model_validator(mode="after")
    def _rules(self):
        if self.relationship in BLOCKING_TYPES:
            if not self.evidence or not all(e.quote for e in self.evidence):
                raise ValueError(f"{self.dependency_id}: blocking relationship needs quoted evidence")
        if self.relationship == DependencyType.unverified_possible and self.blocking:
            raise ValueError("unverified dependencies must never block")
        if self.verification_status in (VerificationStatus.unverified, VerificationStatus.catalog_only) and self.blocking:
            raise ValueError("unverified dependencies must never block")
        if self.blocking and self.verification_status != VerificationStatus.reviewed:
            raise ValueError(f"{self.dependency_id}: only reviewed dependencies may block")
        if self.relationship == DependencyType.conditional_prerequisite and not self.condition:
            raise ValueError("conditional prerequisite needs a condition")
        return self


class Conflict(_Strict):
    conflict_id: str
    service_id: Optional[str] = None
    field: str
    description: str
    claims: List[Dict[str, Any]]       # [{value, chunk_id|source_id, date}]
    resolution: Literal["unresolved", "prefer_newer", "prefer_primary", "manual"] = "unresolved"
    requires_review: bool = True
    detected_at: Optional[datetime] = None


class CatalogRecord(_Strict):
    """Normalised row of the official open-data directory (original kept in data/raw)."""

    record_id: str
    row_index: int
    service_id: str
    provider_en: Optional[str]
    provider_ar: Optional[str]
    title_en: Optional[str]
    title_ar: Optional[str]
    service_mode: ServiceMode
    service_mode_raw: Optional[str]
    page_url_en: Optional[str]
    page_url_ar: Optional[str]
    external_url_en: Optional[str]
    external_url_ar: Optional[str]
    users_by_year: Optional[int]
    page_views: Optional[int]
    created_date: Optional[datetime]
    recent_updation_date: Optional[datetime]
    flags: List[str] = Field(default_factory=list)
    source_id: str
    raw_sha256: str


ALL_MODELS = {
    "Service": Service, "Source": Source, "EvidenceChunk": EvidenceChunk, "Requirement": Requirement,
    "Dependency": Dependency, "Conflict": Conflict, "StateNode": StateNode, "CatalogRecord": CatalogRecord,
}
