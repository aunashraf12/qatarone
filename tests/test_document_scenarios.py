"""Document scenarios with the REAL local OCR engine (RapidOCR): synthetic assets built in tmp_path.

Covers text/scanned PDFs, photos (JPG/WebP), a Kahramaa-style bill, rotations (pixel and EXIF), unreadable input,
Arabic, the OCR-off switch, generate/regenerate through the app callbacks, and the layout of the filled official PDF.
Only invented names and numbers are used. Skipped entirely when ``rapidocr_onnxruntime`` is not installed.
"""
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import documents
import ocr
import pdf_forms

pytest.importorskip("rapidocr_onnxruntime")
slow = pytest.mark.slow

NA = "svc.request-to-add-or-update-national-address-for-individuals"
QID = "28412345678"
QID_LINES = ["STATE OF QATAR", "Residency Permit", "Name: Layla Demo Hassan", f"ID No: {QID}", "Nationality: Jordan", "Expiry: 30/09/2027"]
BILL_LINES = ["KAHRAMAA Electricity and Water Bill", "Customer name: Omar Demo Khalil", "Electricity No: 1234567",
              "Building No 12", "Zone 55", "Street 310", "Unit 4"]
ARABIC_LINES = [("دولة قطر", ""), ("رخصة الإقامة", ""), ("الاسم", "ليلى حسن تجريبي"), ("رقم البطاقة الشخصية", QID),
                ("الجنسية", "الأردن"), ("تاريخ الانتهاء", "30/09/2027")]
WANTED = ["full_name", "qid_number", "electricity_number", "building_number", "zone", "street", "unit_number"]


def _font(size, name="arial.ttf"):
    for candidate in (Path("C:/Windows/Fonts") / name, Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def card_image(lines, size=(1000, 640)):
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = _font(36)
    y = 60
    for line in lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 70
    draw.rectangle([20, 20, size[0] - 20, size[1] - 20], outline="#444", width=3)
    return img


def text_pdf(path, lines):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for i, line in enumerate(lines):
        page.insert_text((60, 80 + 32 * i), line, fontsize=16, fontname="helv")
    doc.save(str(path))
    doc.close()


def scanned_pdf(path, image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(30, 60, 565, 60 + 535 * image.height / image.width), stream=buf.getvalue())
    doc.save(str(path))
    doc.close()


def photo(image):
    """Light grey background with mild pixel noise, as a phone photo of a card on a desk."""
    rng = np.random.default_rng(7)
    bg = Image.new("RGB", (image.width + 120, image.height + 120), (205, 205, 205))
    bg.paste(image, (60, 60))
    arr = np.asarray(bg).astype(np.int16)
    noise = rng.integers(-25, 26, size=arr.shape[:2])[..., None] * (rng.random(arr.shape[:2]) < 0.01)[..., None]
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    out = tmp_path_factory.mktemp("docs")
    text_pdf(out / "qid_text.pdf", QID_LINES)
    qid = card_image(QID_LINES)
    scanned_pdf(out / "qid_scanned.pdf", qid)
    shot = photo(qid)
    shot.save(out / "qid_photo.jpg", "JPEG", quality=80)
    shot.save(out / "qid_photo.webp", "WEBP", quality=85)
    card_image(BILL_LINES, size=(1000, 700)).save(out / "kahramaa_bill.png")
    shot.rotate(90, expand=True).save(out / "rot90.jpg", "JPEG", quality=85)
    shot.rotate(180, expand=True).save(out / "rot180.jpg", "JPEG", quality=85)
    exif = Image.Exif()
    exif[0x0112] = 6                                      # viewer must rotate 90 CW: store the upright image rotated 90 CCW
    shot.rotate(90, expand=True).save(out / "exif6.jpg", "JPEG", quality=85, exif=exif.tobytes())
    shot.filter(ImageFilter.GaussianBlur(6)).save(out / "blur.jpg", "JPEG", quality=85)
    Image.new("RGB", (800, 600), (250, 250, 250)).save(out / "blank.png")
    return out


@pytest.fixture(autouse=True)
def real_provider():
    ocr.set_provider(None)
    yield
    ocr.set_provider(None)


def ingest(path, wanted=None):
    return documents.ingest(path, wanted=wanted)


def by_field(doc):
    return {f["field"]: f for f in doc["fields"]}


def assert_qid_card(doc, read_by):
    assert doc["status"] == "needs_review" and doc["type"] == "qid_card" and doc["read_by"] == read_by, doc["problem"]
    f = by_field(doc)
    assert f["qid_number"]["value"] == QID and f["qid_number"]["flag"] is None
    assert f["qid_expiry"]["value"] == "2027-09-30" and f["full_name"]["value"] == "Layla Demo Hassan"
    assert f["nationality"]["value"] == "Jordan" and f["date_of_birth"]["value"] == ""     # never invented


# 1 / 7: text-layer PDF (English)
def test_text_pdf_reads_the_text_layer_without_ocr(assets):
    doc = ingest(assets / "qid_text.pdf")
    assert_qid_card(doc, "text_layer")
    assert doc["confidence"] == 1.0 and not any(f["flag"] for f in doc["fields"] if f["value"])


# 2: scanned PDF (image only, no text layer)
@slow
def test_scanned_pdf_is_rasterised_and_ocrd(assets):
    doc = ingest(assets / "qid_scanned.pdf")
    assert_qid_card(doc, "rapidocr")
    assert doc["confidence"] >= 0.9
    assert by_field(doc)["qid_number"]["page"] == 1 and by_field(doc)["qid_number"]["snippet"]


# 3: JPG photo and WebP
@slow
@pytest.mark.parametrize("name", ["qid_photo.jpg", "qid_photo.webp"])
def test_photo_formats_are_read(assets, name):
    doc = ingest(assets / name)
    assert_qid_card(doc, "rapidocr")
    assert doc["confidence"] >= 0.9


# 4: Kahramaa-style bill screenshot
@slow
def test_bill_png_yields_address_fields(assets):
    doc = ingest(assets / "kahramaa_bill.png", wanted=WANTED)
    assert doc["type"] == "utility_bill" and doc["status"] == "needs_review" and doc["read_by"] == "rapidocr"
    f = by_field(doc)
    assert {k: f[k]["value"] for k in ("electricity_number", "building_number", "zone", "street", "unit_number")} == \
           {"electricity_number": "1234567", "building_number": "12", "zone": "55", "street": "310", "unit_number": "4"}
    assert f["full_name"]["value"] == "Omar Demo Khalil"


# 5: rotations by pixels and by EXIF tag
@slow
@pytest.mark.parametrize("name", ["rot90.jpg", "rot180.jpg", "exif6.jpg"])
def test_rotated_photos_are_recovered(assets, name):
    doc = ingest(assets / name)
    assert_qid_card(doc, "rapidocr")


# 6: blurry and blank images fail politely
@slow
def test_unreadable_images_give_a_friendly_problem_not_a_crash(assets):
    blank = ingest(assets / "blank.png")
    assert blank["status"] == "unreadable" and blank["problem"] == ocr.PROBLEM_NO_TEXT and blank["fields"] == []
    blur = ingest(assets / "blur.jpg")
    assert blur["status"] in ("unreadable", "unrecognised") and blur["problem"] and blur["fields"] == []
    assert QID not in (blur["problem"] or "")                            # a problem never carries document content


# 8: Arabic document
@slow
def test_arabic_document_keeps_digits(assets):
    reshaper = pytest.importorskip("arabic_reshaper")
    bidi = pytest.importorskip("bidi.algorithm")
    font = _font(36, "tahoma.ttf")
    img = Image.new("RGB", (1000, 680), "white")
    draw = ImageDraw.Draw(img)
    for i, (label, value) in enumerate(ARABIC_LINES):
        shaped = bidi.get_display(reshaper.reshape(label if not value else f"{label}: {value}"))
        draw.text((940 - draw.textlength(shaped, font=font), 50 + 90 * i), shaped, fill="black", font=font)
    path = assets / "arabic.png"
    img.save(path)
    result = ocr.read_document(path)
    assert result.problem is None and result.provider == "rapidocr"
    assert QID in result.text.replace(" ", ""), "digits survive even though Arabic words do not"
    doc = ingest(path)
    assert doc["status"] in ("unrecognised", "needs_review")              # never a crash, never invented fields


@slow
def test_arabic_document_carries_the_limitation_note(assets):
    result = ocr.read_document(assets / "arabic.png")
    assert any("Arabic" in n for n in result.notes)


# 12: OCR switched off
def test_ocr_off_images_fail_politely_text_pdf_still_works(assets, monkeypatch):
    monkeypatch.setenv("QATARONE_OCR", "off")
    assert ocr.get_provider() is None
    doc = ingest(assets / "kahramaa_bill.png")
    assert doc["status"] == "unreadable" and doc["problem"] == ocr.PROBLEM_OFF
    assert doc["type"] == "utility_bill" and all(f["value"] == "" for f in doc["fields"])   # manual entry offered
    scan = ingest(assets / "qid_scanned.pdf")
    assert scan["status"] == "unreadable" and scan["problem"] == ocr.PROBLEM_OFF
    assert_qid_card(ingest(assets / "qid_text.pdf"), "text_layer")


# 13 / 14: generate after confirmation, regenerate after a correction (real OCR on the bill)
def _temp_copy(src):
    folder = Path(tempfile.mkdtemp(prefix="tayseer-upload-"))
    target = folder / src.name
    shutil.copy(src, target)
    return str(target)


def _say(app, state, text):
    return app.respond(text, state)[0]


@slow
def test_generate_after_confirmation_then_regenerate_after_correction(offline_app, assets):
    app = offline_app
    state = _say(app, None, "I moved to Lusail and want to update my National Address.")
    out = app.on_upload([_temp_copy(assets / "kahramaa_bill.png"), _temp_copy(assets / "qid_text.pdf")], state)
    state = out[0]
    assert [d["type"] for d in state["documents"]] == ["utility_bill", "qid_card"]
    for _ in range(2):                                                  # confirm the bill, then the QID card
        out = app.confirm_document(out[app.OUTPUTS.index(app.review_table)], state)
        state = out[0]
    assert all(d["status"] == "confirmed" for d in state["documents"])
    assert state["profile"]["qid_number"]["value"] == QID and state["profile"]["zone"]["value"] == "55"
    for answer in ("change", "resident", "55123456", "Student"):
        state = _say(app, state, answer)
    assert state["pending"]["kind"] == "checkpoint"
    state = app.generate_form(NA, state)[0]
    generated = state["forms"][NA]["generated"]
    assert generated and Path(generated["pdf"]).exists() and not generated["warnings"]
    template = pdf_forms.template_for_service(NA)
    back = pdf_forms.values_from_pdf(template, generated["pdf"])
    assert back["qid_number"] == QID and back["full_name"] == "Layla Demo Hassan"
    assert {back[k] for k in ("building_number", "zone", "street")} == {"12", "55", "310"} and back["electricity_number"] == "1234567"
    assert back["request_type"] == "change" and back["category"] == "resident" and back["work_status"] == "student"
    raw = pdf_forms.read_back(generated["pdf"])
    assert all(not v for k, v in raw.items() if "sign" in k.lower())
    # 14: a correction in chat replaces the file; old value gone
    old = generated["pdf"]
    state = _say(app, state, "my street number is 320")
    if state["forms"][NA]["values"]["street"]["value"] != "320":        # free-text correction not understood offline: use the Form tab
        rows = [[r[0], "320" if r[0].startswith("Street") else r[1], r[2]] for r in app.forms.rows(state["forms"][NA])]
        state = app.save_form(rows, NA, state)[0]
        if state["pending"] and state["pending"].get("field_id") == "street":
            state = _say(app, state, "320")                          # settle the conflict the edit raised
    assert state["forms"][NA]["generated"] is None and not Path(old).exists()
    state = app.generate_form(NA, state)[0]
    again = state["forms"][NA]["generated"]
    assert again and again["pdf"] != old
    assert pdf_forms.values_from_pdf(template, again["pdf"])["street"] == "320"
    assert pdf_forms.read_back(again["pdf"])["20"] == "320"


def test_qid_card_name_wins_over_a_bill_in_another_name(offline_app, assets):
    app = offline_app
    state = _say(app, None, "update my national address")
    out = app.on_upload([_temp_copy(assets / "qid_text.pdf"), _temp_copy(assets / "kahramaa_bill.png")], state)
    state = out[0]
    for _ in range(2):
        out = app.confirm_document(out[app.OUTPUTS.index(app.review_table)], state)
        state = out[0]
    assert state["forms"][NA]["values"]["full_name"]["value"] == "Layla Demo Hassan"


def test_form_tab_correction_of_a_document_value_is_final(offline_app, assets):
    app = offline_app
    state = _say(app, None, "update my national address")
    out = app.on_upload([_temp_copy(assets / "kahramaa_bill.png")], state)
    state = app.confirm_document(out[app.OUTPUTS.index(app.review_table)], out[0])[0]
    rows = [[r[0], "7" if r[0].startswith("Building") else r[1], r[2]] for r in app.forms.rows(state["forms"][NA])]
    state = app.save_form(rows, NA, state)[0]
    assert state["forms"][NA]["values"]["building_number"]["status"] == "confirmed"


# 15: the filled PDF opens in PyMuPDF and pypdf, and only widget areas differ from the blank template
VALUES = {"request_type": "change", "category": "resident", "full_name": "Layla Demo Hassan", "qid_number": QID, "mobile": "55123456",
          "building_number": "12", "zone": "55", "street": "310", "unit_number": "4", "electricity_number": "1234567",
          "work_status": "student", "email": "layla.demo@example.com"}
DPI = 150


def _render(pdf):
    with pymupdf.open(pdf) as doc:
        assert doc.page_count == 1
        pix = doc[0].get_pixmap(dpi=DPI)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].astype(int).mean(axis=2)


def _widget_rects(pdf, names=None):
    scale = DPI / 72
    with pymupdf.open(pdf) as doc:
        return [(w.rect.x0 * scale, w.rect.y0 * scale, w.rect.x1 * scale, w.rect.y1 * scale)
                for w in doc[0].widgets() if names is None or w.field_name in names]


def _outside(a, b, rects, tol=3):
    ys, xs = np.nonzero(np.abs(a - b) > 40)
    return sum(1 for x, y in zip(xs, ys) if not any(x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol for x0, y0, x1, y1 in rects))


def test_filled_pdf_keeps_the_template_layout(tmp_path):
    template = pdf_forms.TEMPLATES["moi.national_address_individuals"]
    filled = pdf_forms.fill(template.id, VALUES, tmp_path / "fill")
    assert filled.warnings == []
    pypdf = pytest.importorskip("pypdf")
    reader = pypdf.PdfReader(filled.pdf_path)
    fields = reader.get_fields()
    assert len(reader.pages) == 1 and fields["1"]["/V"] == "Layla Demo Hassan" and fields["Group1"]["/V"] == "/2"
    assert "".join(str(fields[str(i)]["/V"]) for i in range(2, 13)) == QID
    blank, done = _render(template.pdf_path), _render(filled.pdf_path)
    assert blank.shape == done.shape and (np.abs(blank - done) > 40).sum() > 1000      # the values are really drawn
    assert _outside(blank, done, _widget_rects(template.pdf_path)) == 0            # and nothing outside the widget boxes


def test_long_name_is_shrunk_to_fit_the_name_box(tmp_path):
    template = pdf_forms.TEMPLATES["moi.national_address_individuals"]
    long_name = "Alexandrina Konstantinopoulou Demo Fitzgerald"
    assert len(long_name) == 45
    short = pdf_forms.fill(template.id, VALUES, tmp_path / "short")
    long = pdf_forms.fill(template.id, dict(VALUES, full_name=long_name), tmp_path / "long")
    assert long.warnings == []
    with pymupdf.open(long.pdf_path) as doc:
        sizes = {w.field_name: w.text_fontsize for w in doc[0].widgets() if w.field_name in ("1", "38")}
    # the applicant box (305 pt) takes 45 characters at 12 pt; the narrower undertaking box ("38") is shrunk
    assert all(pdf_forms.MIN_FONT_SIZE <= s <= pdf_forms.DEFAULT_FONT_SIZE for s in sizes.values()), sizes
    assert sizes["38"] < pdf_forms.DEFAULT_FONT_SIZE, sizes
    a, b = _render(short.pdf_path), _render(long.pdf_path)
    name_boxes = _widget_rects(template.pdf_path, {"1", "38"})
    assert _outside(a, b, name_boxes) == 0                        # only the two name widgets differ
    x0, y0, x1, y1 = [int(v) for v in name_boxes[0]]
    ink = np.abs(_render(template.pdf_path)[y0:y1, x0:x1] - b[y0:y1, x0:x1]) > 40
    assert ink.sum() > 500 and ink[:, -4:].sum() == 0              # text present, nothing touching the right edge
