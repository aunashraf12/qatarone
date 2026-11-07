"""pdf_forms: filling the official MOI National Address AcroForm with PyMuPDF."""
import os
from pathlib import Path

import pymupdf
import pytest

import pdf_forms
from pdf_forms import FormValidationError, TEMPLATES, fill, read_back, template_for_service, validate, values_from_pdf

TEMPLATE_ID = "moi.national_address_individuals"
SERVICE_ID = "svc.request-to-add-or-update-national-address-for-individuals"
PAGE_SIZE = (595.28, 841.89)

COMPLETE = {
    "request_type": "change",
    "category": "resident",
    "full_name": "TEST APPLICANT",
    "qid_number": "28412345678",
    "building_number": "12",
    "zone": "55",
    "street": "310",
    "unit_number": "4",
    "electricity_number": "1234567",
    "mobile": "55123456",
    "email": "test.applicant@example.com",
    "work_status": "working",
    "employer_name": "Example Trading WLL",
    "establishment_number": "12345678",
    "date_signed": "2026-11-07",
}


@pytest.fixture(scope="module")
def template():
    return TEMPLATES[TEMPLATE_ID]


@pytest.fixture(scope="module")
def filled(tmp_path_factory):
    return fill(TEMPLATE_ID, COMPLETE, out_dir=tmp_path_factory.mktemp("filled"))


def _widget_rect(pdf_path, name):
    with pymupdf.open(pdf_path) as doc:
        for w in doc[0].widgets():
            if w.field_name == name:
                return pymupdf.Rect(w.rect)
    raise AssertionError(f"widget {name} not found")


def _region_pixels(pdf_path, rect, dpi=110):
    with pymupdf.open(pdf_path) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, clip=rect)
        return bytes(pix.samples)


# ----------------------------------------------------------------------------- template registry

def test_template_loaded_from_schema(template):
    assert template.id == TEMPLATE_ID
    assert template.pdf_path.exists()
    assert "signature" in template.leave_empty
    ids = [f.id for f in template.fields]
    for fid in ["request_type", "category", "full_name", "qid_number", "building_number", "zone", "street",
                "mobile", "work_status", "employer_name", "establishment_number", "undertaking_name", "date_signed"]:
        assert fid in ids
    assert all(f.question for f in template.fields)
    assert template.field_by_id("zone").profile_key == "zone"
    assert template.field_by_id("qid_number").widgets == [str(i) for i in range(2, 13)]


def test_template_for_service(template):
    assert template_for_service(SERVICE_ID) is template
    assert template_for_service("svc.nothing") is None


# ----------------------------------------------------------------------------- filling

def test_complete_fill_writes_every_widget(filled):
    assert os.path.exists(filled.pdf_path)
    assert Path(filled.pdf_path).name == f"national_address_individuals_{pdf_forms.date.today():%Y%m%d}.pdf"
    assert filled.warnings == []
    rb = read_back(filled.pdf_path)
    assert rb["1"] == "TEST APPLICANT"
    for i, digit in enumerate("28412345678", start=2):
        assert rb[str(i)] == digit
    assert rb["13"] == "1234567"
    assert rb["14"] == "test.applicant@example.com"
    assert rb["16"] == "55123456"
    assert rb["18"] == "12"
    assert rb["19"] == "55"
    assert rb["20"] == "310"
    assert rb["21"] == "4"
    for i, digit in enumerate("12345678", start=22):
        assert rb[str(i)] == digit
    assert rb["30"] == "Example Trading WLL"
    assert rb["38"] == "TEST APPLICANT"          # undertaking name defaults to full_name
    assert (rb["39"], rb["40"], rb["41"]) == ("07", "11", "2026")
    # radios: chosen on-state set, siblings off
    assert rb["Group1"] == "2" and rb["Group1#1"] == "Off" and rb["Group1#2"] == "2"
    assert rb["Group2"] == "2" and rb["Group2#1"] == "Off"
    assert rb["Group3"] == "21-1"
    for other in ("21-2", "21-3", "21-4"):
        assert rb[f"Group3#{other}"] == "Off"
    # optional, unfilled widgets stay empty
    for name in ("15", "17", "31", "32", "33", "34", "35", "36", "37"):
        assert rb[name] == ""


def test_values_round_trip(filled, template):
    values = values_from_pdf(template, filled.pdf_path)
    expected = dict(COMPLETE, undertaking_name="TEST APPLICANT")
    assert values == expected
    assert filled.values_used == expected


def test_page_geometry_unchanged(filled):
    with pymupdf.open(filled.pdf_path) as doc:
        assert len(doc) == 1
        assert (round(doc[0].rect.width, 2), round(doc[0].rect.height, 2)) == PAGE_SIZE
        assert doc.is_form_pdf                      # still fillable, not flattened


def test_preview_png(filled):
    assert len(filled.preview_paths) == 1
    png = filled.preview_paths[0]
    assert os.path.exists(png)
    pix = pymupdf.Pixmap(png)
    assert pix.width > 500


def test_zone_box_renders_and_signature_untouched(filled, template):
    blank = template.pdf_path
    zone = _widget_rect(filled.pdf_path, "19")
    blank_px = _region_pixels(blank, zone)
    filled_px = _region_pixels(filled.pdf_path, zone)
    assert len(blank_px) == len(filled_px)
    assert sum(filled_px) / len(filled_px) < sum(blank_px) / len(blank_px) - 1, "zone widget did not render"
    sig = pymupdf.Rect(*template.non_widget_areas["signature_line"]["bbox"])
    assert _region_pixels(blank, sig) == _region_pixels(filled.pdf_path, sig)


def test_regeneration_overwrites_cleanly(filled):
    corrected = dict(COMPLETE, zone="56", full_name="TEST APPLICANT CORRECTED")
    again = fill(TEMPLATE_ID, corrected)
    try:
        assert again.pdf_path != filled.pdf_path
        assert Path(again.pdf_path).parent != Path(filled.pdf_path).parent
        assert Path(again.pdf_path).parent.parent.name == "tayseer_forms"
        rb = read_back(again.pdf_path)
        assert rb["19"] == "56" and rb["1"] == "TEST APPLICANT CORRECTED"
        assert read_back(filled.pdf_path)["19"] == "55"
    finally:
        for p in [again.pdf_path, *again.preview_paths]:
            os.remove(p)
        os.rmdir(Path(again.pdf_path).parent)


def test_long_name_warns_instead_of_crashing(tmp_path):
    long_name = "TEST " + "APPLICANT WITH A VERY LONG NAME " * 4
    result = fill(TEMPLATE_ID, dict(COMPLETE, full_name=long_name, undertaking_name="TEST APPLICANT"), out_dir=tmp_path)
    assert any(w.startswith("Full name does not fit the box") for w in result.warnings)
    assert read_back(result.pdf_path)["1"] == long_name.strip()


def test_arabic_value_is_written_with_warning(tmp_path):
    result = fill(TEMPLATE_ID, dict(COMPLETE, employer_name="شركة المثال"), out_dir=tmp_path)
    assert read_back(result.pdf_path)["30"] == "شركة المثال"
    assert any("Arabic" in w for w in result.warnings)


def test_fill_rejects_invalid_values(tmp_path):
    with pytest.raises(FormValidationError) as exc:
        fill(TEMPLATE_ID, dict(COMPLETE, qid_number="123"), out_dir=tmp_path)
    assert "qid_number" in exc.value.problems


def test_flatten_option(tmp_path):
    result = fill(TEMPLATE_ID, COMPLETE, out_dir=tmp_path, flatten=True)
    with pymupdf.open(result.pdf_path) as doc:
        if any("flatten skipped" in w for w in result.warnings):
            pytest.skip("Document.bake unavailable")
        assert not list(doc[0].widgets())
        assert "TEST APPLICANT" in doc[0].get_text()


# ----------------------------------------------------------------------------- validation

def test_validate_missing_required(template):
    problems = validate(template, {})
    for fid in ["request_type", "category", "full_name", "qid_number", "building_number", "zone", "street",
                "mobile", "work_status"]:
        assert fid in problems
    assert "employer_name" not in problems and "establishment_number" not in problems
    assert "email" not in problems


def test_validate_working_requires_employer(template):
    problems = validate(template, dict(COMPLETE, employer_name="", establishment_number=""))
    assert set(problems) == {"employer_name", "establishment_number"}
    assert validate(template, dict(COMPLETE, work_status="student", employer_name="", establishment_number="")) == {}


@pytest.mark.parametrize("field_id,bad", [
    ("qid_number", "2841234567"),
    ("qid_number", "28412345678a"),
    ("mobile", "5512345"),
    ("mobile", "+97455123456789"),
    ("zone", "1234"),
    ("building_number", "12345"),
    ("street", "ab"),
    ("street", "12345"),
    ("email", "not-an-email"),
    ("date_signed", "07/11/2026"),
    ("date_signed", "2026-13-40"),
    ("request_type", "maybe"),
    ("work_status", "retired-ish"),
    ("establishment_number", "123456789"),
    ("unit_number", "1234567"),
])
def test_validate_rejects(template, field_id, bad):
    problems = validate(template, dict(COMPLETE, **{field_id: bad}))
    assert list(problems) == [field_id]


def test_validate_normalises_phone_and_labels(template):
    clean, problems = pdf_forms.normalise(template, dict(COMPLETE, mobile="+974 5512 3456", landline="0097444123456",
                                                         request_type="Change of address"))
    assert problems == {}
    assert clean["mobile"] == "55123456" and clean["landline"] == "44123456"
    assert clean["request_type"] == "change"
    assert validate(template, COMPLETE) == {}


def test_date_signed_is_left_blank_unless_given(template, tmp_path):
    """The applicant dates the form when signing: no default date is written."""
    assert template.field_by_id("date_signed").default is None
    assert template.field_by_id("date_signed").note == "Leave blank to date it when you sign"
    values = {k: v for k, v in COMPLETE.items() if k != "date_signed"}
    assert validate(template, values) == {}
    filled = fill(TEMPLATE_ID, values, out_dir=tmp_path)
    rb = read_back(filled.pdf_path)
    assert (rb["39"], rb["40"], rb["41"]) == ("", "", "")
    assert "date_signed" not in filled.values_used and "date_signed" not in values_from_pdf(template, filled.pdf_path)


def test_missing_fields_in_form_order(template):
    missing = template.missing_fields({"full_name": "X", "work_status": "working"})
    assert [f.id for f in missing][:3] == ["request_type", "category", "qid_number"]
    assert "establishment_number" in [f.id for f in missing]
