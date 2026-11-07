"""extraction.py: deterministic fields with evidence from OCR-like input. Offline; the model is faked in one test."""
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

import extraction
import llm
from extraction import CANONICAL_FIELDS, DOC_TYPES, ExtractionResult, extract_fields, field_rows, mask

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
TODAY = date(2026, 11, 6)


@dataclass
class FakeLine:
    text: str
    confidence: float = 1.0
    page: int = 1
    bbox: tuple = (0, 0, 100, 10)


@dataclass
class FakeOcr:
    text: str
    lines: list
    confidence: float = 1.0


def ocr(text: str, confidence: float = 1.0, lines: list = None) -> FakeOcr:
    lines = lines if lines is not None else [FakeLine(t, confidence, 1, (0, 10 * n, 100, 10 * n + 10))
                                             for n, t in enumerate(text.splitlines()) if t.strip()]
    return FakeOcr(text, lines, confidence)


def run(text, **kw):
    kw.setdefault("use_model", False)
    kw.setdefault("today", TODAY)
    return extract_fields(ocr(text) if isinstance(text, str) else text, **kw)


def values(result: ExtractionResult) -> dict:
    return {f.field: f.value for f in result.fields}


# --------------------------------------------------------------------------- contract
def test_contract_constants_match_the_pipeline_doc():
    assert DOC_TYPES[-1] == "unknown" and "utility_bill" in DOC_TYPES and len(DOC_TYPES) == 9
    assert set(CANONICAL_FIELDS) >= {"full_name", "qid_number", "expiry_date", "building_number", "zone", "street",
                                     "electricity_number", "mobile", "email", "po_box", "property_address"}
    assert set(extraction.LABELS) == set(CANONICAL_FIELDS)        # every canonical field has EN/AR label synonyms


def test_qid_card_english_sample():
    result = run((SAMPLES / "sample_qid_card.txt").read_text(encoding="utf-8"))
    assert result.doc_type == "qid_card" and result.type_confidence >= 0.6
    got = values(result)
    assert got["qid_number"] == "29860812345" and got["expiry_date"] == "2027-09-30"
    assert got["date_of_birth"] == "1990-03-14" and got["full_name"] == "Maria Santos Demo" and got["nationality"] == "Philippines"
    qid = result.get("qid_number")
    assert qid.status == "extracted" and qid.rule == "label" and qid.page == 1 and qid.bbox is not None
    assert "29860812345" in qid.snippet and len(qid.snippet) <= 80
    assert result.notes == []


def test_qid_card_arabic_sample():
    result = run((SAMPLES / "sample_qid_card_ar.txt").read_text(encoding="utf-8"))
    assert result.doc_type == "qid_card"
    got = values(result)
    assert got["qid_number"] == "29860812345" and got["expiry_date"] == "2027-09-30" and got["date_of_birth"] == "1990-03-14"
    assert got["full_name"] == "ماريا سانتوس تجريبي" and got["nationality"] == "الفلبين"
    assert all(f.status == "extracted" for f in result.fields)


def test_ocr_text_with_dropped_spaces_and_two_pairs_on_one_line():
    result = run("IDNo:28412345678 Expiry30/09/2027")
    got = values(result)
    assert got == {"qid_number": "28412345678", "expiry_date": "2027-09-30"}
    assert {f.status for f in result.fields} == {"extracted"}


def test_utility_bill_with_electricity_number_and_address_parts():
    text = ("KAHRAMAA - Electricity and Water Bill\nCustomer Name: Ahmed Demo\nElectricity No: 1234567\n"
            "Zone 55 Street 850 Building 23\nMobile: +974 5512 3456\nEmail: Ahmed@Example.com\nConsumption: 450 kWh")
    result = run(text)
    assert result.doc_type == "utility_bill" and result.type_confidence > 0.6
    got = values(result)
    assert got["electricity_number"] == "1234567" and got["zone"] == "55" and got["street"] == "850" and got["building_number"] == "23"
    assert got["mobile"] == "55123456" and got["email"] == "ahmed@example.com" and got["full_name"] == "Ahmed Demo"
    assert "450" not in got.values()                                   # consumption is not a field
    assert result.get("zone").snippet.startswith("Zone 55")


def test_electricity_number_only_near_its_label():
    result = run("Reference 123456789\nAmount 12345678\nTotal: 1234567")
    assert "electricity_number" not in values(result) and "mobile" not in values(result)


def test_lease_contract_sample_has_property_address_and_end_date():
    result = run((SAMPLES / "sample_lease_contract.txt").read_text(encoding="utf-8"))
    assert result.doc_type == "lease_contract"
    got = values(result)
    assert got["property_address"] == "Zone 69, Street 303, Building 12, Unit 4, Lusail"
    assert got["zone"] == "69" and got["street"] == "303" and got["building_number"] == "12" and got["unit_number"] == "4"
    assert got["full_name"] == "Maria Santos Demo" and got["expiry_date"] == "2027-10-31"


def test_low_confidence_line_is_uncertain_with_lower_confidence():
    text = "Name: Maria Santos Demo\nID No: 29860812345"
    lines = [FakeLine("Name: Maria Santos Demo", 0.97), FakeLine("ID No: 29860812345", 0.62)]
    result = run(FakeOcr(text, lines, 0.8))
    assert result.get("full_name").status == "extracted"
    qid = result.get("qid_number")
    assert qid.status == "uncertain" and qid.value == "29860812345" and qid.confidence == pytest.approx(0.62)
    assert any("check" in n for n in result.notes)


def test_mixed_up_order_and_header_noise():
    text = "Occupation: Accountant\nExpiry Date: 30/09/2027\nSTATE OF QATAR - RESIDENCY PERMIT (QID)\nNationality: Philippines\nID No: 29860812345\nName: Maria Santos Demo"
    result = run(text)
    got = values(result)
    assert got["qid_number"] == "29860812345" and got["expiry_date"] == "2027-09-30" and got["full_name"] == "Maria Santos Demo"
    assert [f.field for f in result.fields] == [f for f in CANONICAL_FIELDS if f in got]   # canonical order


def test_nothing_matches_gives_empty_fields_without_exception():
    result = run("hello world\nnothing useful here")
    assert result.fields == [] and result.doc_type == "unknown" and result.type_confidence == 0.0
    assert run("").fields == [] and run(FakeOcr("", [], 0.0)).fields == []
    blurred = run((SAMPLES / "sample_scan_without_fields.txt").read_text(encoding="utf-8"))
    assert "qid_number" not in values(blurred) and "expiry_date" not in values(blurred)   # "2986 08" and "smudged" are not invented


@pytest.mark.parametrize("raw, iso", [("30/09/2027", "2027-09-30"), ("30-09-2027", "2027-09-30"), ("2027-09-30", "2027-09-30"),
                                      ("30 Sep 2027", "2027-09-30"), ("30 September 2027", "2027-09-30"), ("٣٠/٠٩/٢٠٢٧", "2027-09-30")])
def test_date_normalisation_variants(raw, iso):
    result = run(f"Expiry Date: {raw}")
    assert values(result) == {"expiry_date": iso} and result.get("expiry_date").status == "extracted"


def test_expired_date_is_extracted_with_a_note_and_bad_date_is_uncertain():
    result = run("Valid Until: 15/08/2020")
    assert result.get("expiry_date").value == "2020-08-15" and result.get("expiry_date").status == "extracted"
    assert any("past" in n for n in result.notes)
    bad = run("Expiry Date: 31/02/2027")
    assert bad.get("expiry_date").status == "uncertain" and any("date" in n for n in bad.notes)


def test_mobile_with_country_code_and_landline_separation():
    result = run("Mobile: +974 5512 3456\nTel: 44123456\nرقم الجوال: 33445566")
    assert result.get("mobile").value == "55123456" and result.get("mobile").status == "extracted"
    assert result.get("landline").value == "44123456"
    unlabelled = run("Call +974-66778899 for help")
    assert unlabelled.get("mobile").value == "66778899" and unlabelled.get("mobile").rule == "regex"
    assert "mobile" not in values(run("Order 55123456"))                 # a bare 8-digit number is not a mobile


def test_unlabelled_qid_is_uncertain_and_labelled_wins():
    result = run("Residency permit\n29860812345")
    qid = result.get("qid_number")
    assert qid.value == "29860812345" and qid.status == "uncertain" and qid.rule == "regex"
    assert any("without a label" in n for n in result.notes)
    assert "qid_number" not in values(run("Ref 19860812345"))              # 11 digits not starting 2/3


def test_doc_type_hint_is_used_when_the_text_is_silent():
    result = run("Name: Maria Santos Demo", doc_type_hint="passport")
    assert result.doc_type == "passport" and result.type_confidence == 0.6
    assert run("Name: Maria", doc_type_hint="bogus").doc_type == "unknown"


def test_wanted_filters_output():
    result = run((SAMPLES / "sample_qid_card.txt").read_text(encoding="utf-8"), wanted=["qid_number", "mobile"])
    assert [f.field for f in result.fields] == ["qid_number"]


def test_field_rows_and_mask():
    result = run("ID No: 29860812345\nMobile: 55123456")
    rows = field_rows(result)
    assert rows[0][:4] == ["QID number", "29860812345", 100, "extracted"] and len(rows[0]) == 5
    assert mask("29860812345", "qid") == "XXXXXXX2345" and mask("55123456", "phone") == "XXXX3456"
    assert mask("Maria", "text") == "Maria" and mask("123", "qid") == "123" and mask(None, "qid") == ""


def test_redaction_masks_qids_and_phones_fully():
    red = extraction.redact_for_model("ID 29860812345, mobile +974 5512 3456, tel 44123456, building 23, zone 55")
    assert "2986" not in red and "3456" not in red and "[QID]" in red and red.count("[PHONE]") == 2
    assert "building 23" in red and "zone 55" in red


# --------------------------------------------------------------------------- model step
def fake_model(monkeypatch, answer: dict):
    client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests", max_retries=0), sleep=lambda s: None)
    calls = []

    def fake(messages, max_tokens, json_mode):
        calls.append({"messages": messages, "json_mode": json_mode})
        return json.dumps(answer)
    monkeypatch.setattr(client, "_complete", fake)
    llm.set_client(client)
    return calls


def test_model_values_are_kept_only_when_present_in_the_text(monkeypatch):
    text = "Kahramaa bill\nAccount holder: Ahmed Demo\nBuilding 23, Zone 55\nThe premises: Villa 7, Al Waab\nID 29860812345"
    calls = fake_model(monkeypatch, {"employer_name": "Qatar Petroleum", "property_address": "Villa 7, Al Waab",
                                     "unit_number": "9", "qid_number": "29860812345", "full_name": "Someone Else"})
    try:
        result = extract_fields(ocr(text), use_model=True, today=TODAY)
    finally:
        llm.set_client(None)
    got = {f.field: f for f in result.fields}
    assert "employer_name" not in got                                     # hallucinated: not in the text
    assert got["property_address"].value == "Villa 7, Al Waab" and got["property_address"].rule == "model"
    assert got["property_address"].status == "uncertain" and got["property_address"].confidence <= 0.75
    assert got["property_address"].page == 1 and "Villa 7" in got["property_address"].snippet
    assert got["unit_number"].value == "7" and got["unit_number"].rule == "label"      # "Villa 7" read deterministically
    assert got["full_name"].value == "Ahmed Demo" and got["full_name"].rule == "label"   # deterministic wins
    assert got["building_number"].value == "23" and got["zone"].value == "55"
    assert got["qid_number"].rule == "regex"                              # model never overrides a deterministic value
    sent = calls[0]["messages"][1]["content"]
    assert calls[0]["json_mode"] and "29860812345" not in sent and "[QID]" in sent
    assert "employer_name" in sent and "full_name" not in json.loads(sent)["FIELDS"]      # only fields still missing are asked


def test_model_step_is_skipped_when_not_configured_or_failing(monkeypatch):
    llm.set_client(None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    result = extract_fields(ocr("Name: Maria Santos Demo"), use_model=True, today=TODAY)
    assert values(result) == {"full_name": "Maria Santos Demo"}
    client = llm.QwenClient(llm.LLMConfig(token="fake-token-for-tests", max_retries=0), sleep=lambda s: None)
    monkeypatch.setattr(client, "_complete", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out")))
    llm.set_client(client)
    try:
        result = extract_fields(ocr("Name: Maria Santos Demo\nflat 12"), use_model=True, today=TODAY)
    finally:
        llm.set_client(None)
    assert values(result)["full_name"] == "Maria Santos Demo"
