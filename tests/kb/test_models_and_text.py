import pytest
from pydantic import ValidationError

from knowledge_base.models import (Dependency, DependencyType, EvidenceChunk, EvidenceRef, FactStatus, Fees, KnownText,
                                   Lang, NodeType, Requirement, RequirementKind, Service, VerificationStatus)
from knowledge_base.textutil import (canonical_url, fix_mojibake, clean_catalog_text, fold_arabic, hukoomi_slug,
                                     service_id_from_slug, tokenize)


# --- schema -------------------------------------------------------------------
def test_unknown_is_default_and_distinct_from_not_applicable():
    s = Service(service_id="svc.x", title_en="X")
    assert s.fees.status == FactStatus.unknown
    assert s.documents_status == FactStatus.unknown
    assert s.fees.is_free is None          # unknown is never "free"
    with pytest.raises(ValidationError):   # "not required" must be evidenced
        Fees(status=FactStatus.not_applicable, is_free=True)


def test_known_fact_requires_evidence():
    with pytest.raises(ValidationError):
        KnownText(status=FactStatus.known, value_en="something")
    KnownText(status=FactStatus.known, value_en="x", evidence=[EvidenceRef(chunk_id="ev.1")])


def test_requirement_requires_evidence():
    with pytest.raises(ValidationError):
        Requirement(requirement_id="r", service_id="svc.x", kind=RequirementKind.document, evidence=[])


def test_metrash_claim_requires_evidence():
    with pytest.raises(ValidationError):
        Service(service_id="svc.x", metrash="explicitly_supported")


def _dep(**kw):
    base = dict(dependency_id="d", source_node="state:a", source_type=NodeType.state, target_node="svc.x",
                target_type=NodeType.service, relationship=DependencyType.unverified_possible, explanation="e",
                verification_status=VerificationStatus.unverified, extraction_method="pattern")
    base.update(kw)
    return Dependency(**base)


def test_unverified_dependency_can_never_block():
    with pytest.raises(ValidationError):
        _dep(blocking=True)
    assert _dep().blocking is False


def test_blocking_dependency_needs_review_and_quote():
    with pytest.raises(ValidationError):   # mandatory without quote
        _dep(relationship=DependencyType.required_prerequisite, evidence=[EvidenceRef(chunk_id="c")],
             verification_status=VerificationStatus.source_extracted)
    with pytest.raises(ValidationError):   # blocking but only machine-extracted
        _dep(relationship=DependencyType.required_prerequisite, evidence=[EvidenceRef(chunk_id="c", quote="q")],
             verification_status=VerificationStatus.source_extracted, blocking=True)
    ok = _dep(relationship=DependencyType.required_prerequisite, evidence=[EvidenceRef(chunk_id="c", quote="q")],
              verification_status=VerificationStatus.reviewed, blocking=True, extraction_method="curated")
    assert ok.blocking


def test_conditional_dependency_needs_condition():
    with pytest.raises(ValidationError):
        _dep(relationship=DependencyType.conditional_prerequisite, evidence=[EvidenceRef(chunk_id="c", quote="q")],
             verification_status=VerificationStatus.source_extracted)


def test_evidence_chunk_rejects_empty_text():
    with pytest.raises(ValidationError):
        EvidenceChunk(chunk_id="c", source_id="s", language=Lang.en, section="x", text="  ", sha256="0")


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        Service(service_id="svc.x", unexpected_field=1)


# --- text / Arabic --------------------------------------------------------------
def test_arabic_folding_and_tokens():
    assert fold_arabic("الإقامة") == fold_arabic("الاقامه")
    assert tokenize("تجديد الإقامة") == tokenize("تجديد الاقامه")
    assert "اقامه" in tokenize("الإقامة")          # article stripped, letters unified
    assert tokenize("Renewing Licenses") == ["renew", "license"]


def test_arabic_text_preserved_verbatim_in_storage():
    from knowledge_base.textutil import nfc
    s = "طلب تجديد رخصة القيادة"
    assert nfc(s) == s


def test_mojibake_and_escape_repair():
    assert fix_mojibake("Passport â€“ QID") == "Passport – QID"
    assert clean_catalog_text("Imam\\, Preacher") == "Imam, Preacher"
    assert fix_mojibake("طلب") == "طلب"


def test_url_and_slug_helpers():
    assert hukoomi_slug("https://hukoomi.gov.qa/en/service/renew-x") == "renew-x"
    assert hukoomi_slug("https://hukoomi.gov.qa/ar/services/renew-x/") == "renew-x"
    assert canonical_url("HTTPS://www.Hukoomi.gov.qa/en/services/a/#top") == "https://hukoomi.gov.qa/en/services/a"
    assert service_id_from_slug("Renew X") == "svc.renew-x"


def test_arabic_plural_possessive_and_no_overstemming():
    assert tokenize("ترخيص المركبات") == tokenize("ترخيص المركبة")          # sound feminine plural
    assert tokenize("بطاقتي") == tokenize("البطاقة")                         # possessive on ta-marbuta
    assert tokenize("بطاقة") != tokenize("طاقة") and tokenize("وزارة") == ["وزاره"]   # no single-letter proclitic stripping
    assert tokenize("أبي أجدد") == ["اجدد"]                                   # Gulf "I want" is a stopword


def test_colloquial_context_reweights_ambiguous_terms():
    from knowledge_base.search import query_tokens
    w = dict(query_tokens("أبي أجدد استمارة السيارة"))
    assert w["استماره"] <= 0.2 and w["مركبه"] >= 0.9 and w["ترخيص"] >= 0.9   # استمارة = vehicle registration here
    w2 = dict(query_tokens("تعبئة استمارة الطلب"))
    assert w2["استماره"] == 1.0                                              # unchanged outside a vehicle context
