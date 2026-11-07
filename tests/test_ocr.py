"""ocr.read_document: PDFs (text layer, scanned, mixed), images (EXIF, rotation retry), text files, failures.

Everything is synthetic and offline. Most tests inject a fake provider through ``ocr.set_provider``; one test
runs the real RapidOCR engine on a PIL-generated card and is skipped when the engine is not importable.
"""
from __future__ import annotations

import io
import time

import pytest
from PIL import Image, ImageDraw, ImageFont

import ocr

pymupdf = pytest.importorskip("pymupdf")

try:
    import rapidocr_onnxruntime  # noqa: F401
    HAVE_RAPID = True
except Exception:
    HAVE_RAPID = False


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------

class FakeProvider:
    """Returns whatever ``reader(image, page)`` says and records every call."""

    remote = False

    def __init__(self, reader, name="fake", remote=False):
        self.reader, self.name, self.remote, self.calls = reader, name, remote, []

    def available(self):
        return True

    def read_image(self, image, page):
        self.calls.append((image.size, page))
        return self.reader(image, page)


def box_line(text, conf, page, y, x=10.0, h=20.0, w=200.0):
    return ocr.OcrLine(text, conf, page, (x, y, x + w, y + h))


def three_lines(page, prefix="Line"):
    return [box_line(f"{prefix} one", 0.95, page, 10), box_line(f"{prefix} two", 0.93, page, 50),
            box_line(f"{prefix} three", 0.97, page, 90)]


def font(size=40):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        try:
            return ImageFont.load_default(size=size)
        except Exception:
            return ImageFont.load_default()


def card_png(lines, size=(1000, 620)) -> bytes:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    y = 60
    for text in lines:
        draw.text((60, y), text, fill="black", font=font())
        y += 90
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def write_text_pdf(path, pages):
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for text in lines:
            page.insert_text((72, y), text, fontsize=12)
            y += 20
    doc.save(str(path))
    doc.close()


def write_scanned_pdf(path, image_pages, text_pages_before=()):
    doc = pymupdf.open()
    for lines in text_pages_before:
        page = doc.new_page()
        y = 72
        for text in lines:
            page.insert_text((72, y), text, fontsize=12)
            y += 20
    for png in image_pages:
        page = doc.new_page()
        page.insert_image(page.rect, stream=png)
    doc.save(str(path))
    doc.close()


@pytest.fixture(autouse=True)
def clean_provider(monkeypatch):
    monkeypatch.delenv("QATARONE_OCR", raising=False)
    ocr.set_provider(None)
    yield
    ocr.set_provider(None)


# --------------------------------------------------------------------------------------------------
# PDFs
# --------------------------------------------------------------------------------------------------

def test_text_pdf_uses_text_layer_without_any_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("QATARONE_OCR", "off")              # proves the text layer never needs OCR
    pdf = tmp_path / "letter.pdf"
    write_text_pdf(pdf, [["Full name: Maria Santos", "QID 28812345678", "Expiry 12/03/2027"]])
    result = ocr.read_document(pdf)
    assert result.problem is None
    assert result.provider == "text_layer" and result.method == "text_layer"
    assert result.pages == 1 and result.confidence == 1.0
    assert "28812345678" in result.text and "Maria Santos" in result.text
    assert all(line.confidence == 1.0 and line.page == 1 and line.bbox is not None for line in result.lines)
    assert result.language_hint == "en" and result.notes == []


def test_scanned_pdf_is_rasterised_and_ocrd(tmp_path):
    fake = FakeProvider(lambda image, page: three_lines(page, "Scan"))
    ocr.set_provider(fake)
    pdf = tmp_path / "scan.pdf"
    write_scanned_pdf(pdf, [card_png(["Scan one", "Scan two", "Scan three"])])
    result = ocr.read_document(pdf)
    assert result.problem is None
    assert result.method == "ocr" and result.provider == "fake"
    assert result.pages == 1 and len(result.lines) == 3
    assert [line.page for line in result.lines] == [1, 1, 1]
    assert fake.calls and fake.calls[0][1] == 1
    width, height = fake.calls[0][0]
    assert max(width, height) <= ocr.MAX_SIDE               # 200 dpi raster downscaled to the OCR limit
    assert result.confidence == pytest.approx(0.95, abs=0.01)


def test_mixed_pdf_combines_text_layer_and_ocr(tmp_path):
    fake = FakeProvider(lambda image, page: three_lines(page, "Scanned"))
    ocr.set_provider(fake)
    pdf = tmp_path / "mixed.pdf"
    write_scanned_pdf(pdf, [card_png(["Scanned one", "Scanned two", "Scanned three"])],
                      text_pages_before=[["Digital page with enough characters to count"]])
    result = ocr.read_document(pdf)
    assert result.problem is None
    assert result.method == "mixed" and result.provider == "fake" and result.pages == 2
    assert {line.page for line in result.lines} == {1, 2}
    assert result.text.count("\f") == 1
    digital, scanned = result.text.split("\f")
    assert "Digital page" in digital and "Scanned one" in scanned
    assert [c[1] for c in fake.calls] == [2]                 # only the scanned page went through OCR
    assert [line.confidence for line in result.lines if line.page == 1] == [1.0]


def test_max_pages_truncates_with_note(tmp_path):
    pdf = tmp_path / "long.pdf"
    write_text_pdf(pdf, [[f"Page number {i} has plenty of characters"] for i in range(1, 5)])
    result = ocr.read_document(pdf, max_pages=2)
    assert result.pages == 2 and result.text.count("\f") == 1
    assert any("first 2 pages" in note for note in result.notes)


def test_corrupted_pdf_bytes_never_raise(tmp_path):
    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\nthis is not really a pdf\n" + b"\x00" * 300)
    result = ocr.read_document(pdf)
    assert result.problem and result.provider == "none" and result.method == "none"
    assert result.text == "" and result.lines == [] and result.confidence == 0.0


def test_encrypted_pdf_reports_problem(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret text layer here", fontsize=12)
    pdf = tmp_path / "locked.pdf"
    doc.save(str(pdf), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    doc.close()
    result = ocr.read_document(pdf)
    assert result.problem == ocr.PROBLEM_ENCRYPTED_PDF and result.text == ""


def test_scanned_pdf_without_engine_reports_problem(tmp_path, monkeypatch):
    monkeypatch.setenv("QATARONE_OCR", "off")
    pdf = tmp_path / "scan.pdf"
    write_scanned_pdf(pdf, [card_png(["Only an image"])])
    result = ocr.read_document(pdf)
    assert result.problem == ocr.PROBLEM_OFF and result.provider == "none" and result.lines == []


# --------------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------------

def test_image_exif_orientation_is_applied(tmp_path):
    seen = {}

    def reader(image, page):
        seen["size"] = image.size
        return three_lines(page)

    ocr.set_provider(FakeProvider(reader))
    image = Image.new("RGB", (800, 400), "white")            # stored landscape, EXIF says rotate 90
    exif = image.getexif()
    exif[0x0112] = 6
    path = tmp_path / "photo.jpg"
    image.save(path, format="JPEG", exif=exif.tobytes())
    result = ocr.read_document(path)
    assert result.problem is None and result.method == "ocr"
    assert seen["size"] == (400, 800)                        # transposed to the real portrait orientation


def test_large_image_is_downscaled_to_max_side(tmp_path):
    seen = {}

    def reader(image, page):
        seen["size"] = image.size
        return three_lines(page)

    ocr.set_provider(FakeProvider(reader))
    path = tmp_path / "big.png"
    Image.new("RGB", (4400, 2200), "white").save(path)
    ocr.read_document(path)
    assert seen["size"] == (2200, 1100)


def test_rotated_image_is_retried_until_text_appears(tmp_path):
    def reader(image, page):                                 # text only "readable" when landscape
        return three_lines(page, "Card") if image.width > image.height else []

    fake = FakeProvider(reader)
    ocr.set_provider(fake)
    path = tmp_path / "sideways.png"
    Image.new("RGB", (600, 1000), "white").save(path)          # portrait: a card photographed sideways
    result = ocr.read_document(path)
    assert result.problem is None and len(result.lines) == 3
    assert len(fake.calls) == 2                               # original failed, first 90-degree retry succeeded
    assert fake.calls[0][0] == (600, 1000) and fake.calls[1][0] == (1000, 600)


def test_good_first_pass_skips_rotation_retry(tmp_path):
    fake = FakeProvider(lambda image, page: three_lines(page))
    ocr.set_provider(fake)
    path = tmp_path / "upright.png"
    Image.new("RGB", (600, 400), "white").save(path)
    ocr.read_document(path)
    assert len(fake.calls) == 1


def test_weak_result_keeps_best_rotation(tmp_path):
    def reader(image, page):
        if image.width > image.height:                        # original: weak
            return [box_line("x", 0.4, page, 10)]
        return [box_line("a", 0.5, page, 10), box_line("b", 0.5, page, 40)]   # 90/270: better but still weak

    fake = FakeProvider(reader)
    ocr.set_provider(fake)
    path = tmp_path / "weak.png"
    Image.new("RGB", (600, 400), "white").save(path)
    result = ocr.read_document(path)
    assert len(fake.calls) == 4                               # all three rotations tried
    assert [line.text for line in result.lines] == ["a", "b"]


def test_unreadable_image_gives_problem_and_zero_confidence(tmp_path):
    ocr.set_provider(FakeProvider(lambda image, page: []))
    path = tmp_path / "blurry.png"
    Image.new("RGB", (300, 300), "grey").save(path)
    result = ocr.read_document(path)
    assert result.problem == ocr.PROBLEM_NO_TEXT
    assert result.confidence == 0.0 and result.lines == [] and result.text == ""
    assert result.provider == "fake" and result.method == "ocr" and result.language_hint == "unknown"


def test_bad_image_bytes_report_problem(tmp_path):
    ocr.set_provider(FakeProvider(lambda image, page: three_lines(page)))
    path = tmp_path / "not-an-image.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"junk" * 50)
    result = ocr.read_document(path)
    assert result.problem == ocr.PROBLEM_BAD_IMAGE and result.lines == []


def test_webp_is_accepted(tmp_path):
    fake = FakeProvider(lambda image, page: three_lines(page))
    ocr.set_provider(fake)
    path = tmp_path / "shot.webp"
    Image.new("RGB", (300, 200), "white").save(path, format="WEBP")
    assert ocr.read_document(path).problem is None and fake.calls


# --------------------------------------------------------------------------------------------------
# Reading order and language
# --------------------------------------------------------------------------------------------------

def test_merge_lines_joins_same_baseline_and_orders_top_to_bottom():
    fragments = [
        ocr.OcrLine("Santos", 0.9, 1, (300, 100, 420, 130)),
        ocr.OcrLine("Expiry", 0.8, 1, (10, 200, 100, 230)),
        ocr.OcrLine("Full name", 0.9, 1, (10, 102, 150, 128)),
        ocr.OcrLine("Maria", 0.9, 1, (160, 100, 280, 130)),
        ocr.OcrLine("12/03/2027", 0.7, 1, (120, 203, 260, 229)),
        ocr.OcrLine("Below", 0.6, 1, (10, 232, 100, 260)),    # touches but does not overlap > 50%
    ]
    merged = ocr.merge_lines(fragments)
    assert [line.text for line in merged] == ["Full name Maria Santos", "Expiry 12/03/2027", "Below"]
    assert merged[0].bbox == (10, 100, 420, 130)
    assert merged[1].confidence == pytest.approx(0.75)


def test_language_hint():
    assert ocr.language_hint("Full name 28812345678") == "en"
    assert ocr.language_hint("الاسم الكامل") == "ar"
    assert ocr.language_hint("الاسم Full name") == "mixed"
    assert ocr.language_hint("28812345678 12/03/2027") == "unknown"
    assert ocr.language_hint("") == "unknown"


def test_arabic_hint_adds_note_for_local_rapidocr(tmp_path):
    arabic = [box_line("الاسم الكامل", 0.6, 1, 10), box_line("الرقم الشخصي", 0.6, 1, 50),
              box_line("28812345678", 0.95, 1, 90)]
    ocr.set_provider(FakeProvider(lambda image, page: arabic, name="rapidocr"))
    path = tmp_path / "qid.png"
    Image.new("RGB", (600, 400), "white").save(path)
    result = ocr.read_document(path)
    assert result.problem is None and result.language_hint == "ar"
    assert ocr.NOTE_ARABIC in result.notes
    assert "28812345678" in result.text                      # digits are kept


def test_arabic_hint_without_note_for_other_providers(tmp_path):
    arabic = [box_line("الاسم الكامل", 0.9, 1, 10), box_line("الرقم", 0.9, 1, 50), box_line("x", 0.9, 1, 90)]
    ocr.set_provider(FakeProvider(lambda image, page: arabic, name="docai", remote=True))
    path = tmp_path / "qid.png"
    Image.new("RGB", (600, 400), "white").save(path)
    result = ocr.read_document(path, consent_remote=True)
    assert result.language_hint == "ar" and ocr.NOTE_ARABIC not in result.notes and result.provider == "docai"


# --------------------------------------------------------------------------------------------------
# Provider selection, consent, switches
# --------------------------------------------------------------------------------------------------

def test_remote_provider_not_used_without_consent(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr.RapidOcrProvider, "available", lambda self: False)
    monkeypatch.setattr(ocr.TesseractProvider, "available", lambda self: False)
    remote = FakeProvider(lambda image, page: three_lines(page), name="docai", remote=True)
    ocr.set_provider(remote)
    path = tmp_path / "card.png"
    Image.new("RGB", (600, 400), "white").save(path)

    result = ocr.read_document(path)                          # no consent: nothing leaves the machine
    assert remote.calls == []
    assert result.provider == "none" and result.problem == ocr.PROBLEM_NO_ENGINE
    assert ocr.NOTE_REMOTE_NEEDS_CONSENT in result.notes

    result = ocr.read_document(path, consent_remote=True)
    assert len(remote.calls) == 1 and result.provider == "docai" and result.problem is None


def test_docai_mode_without_configuration_falls_back_locally(tmp_path, monkeypatch):
    monkeypatch.setenv("QATARONE_OCR", "docai")
    for key in ("DOCAI_PROJECT", "DOCAI_LOCATION", "DOCAI_PROCESSOR", "GOOGLE_APPLICATION_CREDENTIALS",
                "GOOGLE_APPLICATION_CREDENTIALS_JSON"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(ocr.RapidOcrProvider, "available", lambda self: False)
    monkeypatch.setattr(ocr.TesseractProvider, "available", lambda self: False)
    assert ocr.DocumentAIProvider().available() is False
    provider, notes, problem = ocr._resolve(consent_remote=True)
    assert provider is None and ocr.NOTE_REMOTE_UNAVAILABLE in notes and problem == ocr.PROBLEM_NO_ENGINE


def test_docai_available_requires_env_and_package(monkeypatch):
    monkeypatch.setenv("DOCAI_PROJECT", "p")
    monkeypatch.setenv("DOCAI_LOCATION", "eu")
    monkeypatch.setenv("DOCAI_PROCESSOR", "x")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS_JSON", "{}")
    provider = ocr.DocumentAIProvider()
    assert provider.configured() is True
    try:
        import google.cloud.documentai  # noqa: F401
        assert provider.available() is True
    except Exception:
        assert provider.available() is False


def test_docai_document_mapping_uses_lines_and_confidence():
    class Obj:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    text = "Full name\nMaria Santos\n"
    page = Obj(dimension=Obj(width=200, height=100), lines=[
        Obj(layout=Obj(confidence=0.97, text_anchor=Obj(text_segments=[Obj(start_index=0, end_index=9)]),
                       bounding_poly=Obj(normalized_vertices=[Obj(x=0.1, y=0.1), Obj(x=0.5, y=0.1),
                                                              Obj(x=0.5, y=0.2), Obj(x=0.1, y=0.2)]))),
        Obj(layout=Obj(confidence=0.9, text_anchor=Obj(text_segments=[Obj(start_index=10, end_index=22)]),
                       bounding_poly=Obj(normalized_vertices=[Obj(x=0.1, y=0.3), Obj(x=0.6, y=0.4)]))),
    ], tokens=[])
    lines = ocr.DocumentAIProvider.lines_from_document(Obj(text=text, pages=[page]), 3)
    assert [(l.text, l.page) for l in lines] == [("Full name", 3), ("Maria Santos", 3)]
    assert lines[0].confidence == pytest.approx(0.97)
    assert lines[0].bbox == pytest.approx((20, 10, 100, 20))


def test_ocr_off_gives_provider_none_with_problem(tmp_path, monkeypatch):
    monkeypatch.setenv("QATARONE_OCR", "off")
    path = tmp_path / "card.png"
    Image.new("RGB", (600, 400), "white").save(path)
    result = ocr.read_document(path)
    assert result.provider == "none" and result.method == "none"
    assert result.problem == ocr.PROBLEM_OFF and result.confidence == 0.0
    assert ocr.get_provider() is None


def test_providers_status_shape():
    status = ocr.providers_status()
    names = [s["name"] for s in status]
    assert names[:3] == ["rapidocr", "docai", "tesseract"]
    for entry in status:
        assert set(entry) == {"name", "available", "remote", "note"}
        assert isinstance(entry["available"], bool) and isinstance(entry["remote"], bool)
    assert next(s for s in status if s["name"] == "docai")["remote"] is True


def test_set_provider_and_get_provider_roundtrip():
    fake = FakeProvider(lambda image, page: [])
    ocr.set_provider(fake)
    assert ocr.get_provider() is fake
    ocr.set_provider(None)
    assert ocr.get_provider() is not fake


# --------------------------------------------------------------------------------------------------
# Plain text, unsupported, oversize
# --------------------------------------------------------------------------------------------------

def test_text_files_are_read_as_text_layer(tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("Full name: Maria Santos\n\nMobile: 55512345\n", encoding="utf-8")
    result = ocr.read_document(txt)
    assert result.problem is None and result.provider == "text_layer" and result.method == "text_layer"
    assert [l.text for l in result.lines] == ["Full name: Maria Santos", "Mobile: 55512345"]
    assert result.confidence == 1.0 and result.pages == 1 and result.lines[0].bbox is None

    data = tmp_path / "data.json"
    data.write_text('{"qid": "28812345678"}', encoding="utf-8")
    assert "28812345678" in ocr.read_document(data).text

    empty = tmp_path / "empty.md"
    empty.write_text("   \n", encoding="utf-8")
    assert ocr.read_document(empty).problem == ocr.PROBLEM_EMPTY_TEXT


def test_unsupported_type(tmp_path):
    path = tmp_path / "sheet.xlsx"
    path.write_bytes(b"PK\x03\x04")
    result = ocr.read_document(path)
    assert result.problem.startswith("Unsupported file type") and result.provider == "none"


def test_missing_file(tmp_path):
    result = ocr.read_document(tmp_path / "ghost.pdf")
    assert result.problem == ocr.PROBLEM_MISSING


def test_oversize_file_is_refused_before_reading(tmp_path):
    fake = FakeProvider(lambda image, page: three_lines(page))
    ocr.set_provider(fake)
    path = tmp_path / "huge.png"
    with path.open("wb") as fh:
        fh.seek(ocr.MAX_BYTES)
        fh.write(b"\0")
    result = ocr.read_document(path)
    assert result.problem == ocr.PROBLEM_TOO_LARGE and fake.calls == []


# --------------------------------------------------------------------------------------------------
# Real engine
# --------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not HAVE_RAPID, reason="rapidocr_onnxruntime not installed")
def test_real_rapidocr_reads_synthetic_card(tmp_path):
    path = tmp_path / "card.png"
    path.write_bytes(card_png(["ID CARD", "Name: MARIA SANTOS", "Number: 28812345678", "Expiry: 12/03/2027"]))
    started = time.perf_counter()
    result = ocr.read_document(path)
    elapsed = time.perf_counter() - started
    assert result.problem is None, result.problem
    assert result.provider == "rapidocr" and result.method == "ocr" and result.pages == 1
    compact = result.text.replace(" ", "")
    assert "28812345678" in compact
    assert "12/03/2027" in compact
    assert "SANTOS" in result.text.upper()
    assert result.confidence >= 0.8
    assert result.language_hint == "en"
    assert all(line.bbox is not None and line.page == 1 for line in result.lines)
    print(f"\nrapidocr confidence={result.confidence:.3f} lines={len(result.lines)} seconds={elapsed:.2f}")
