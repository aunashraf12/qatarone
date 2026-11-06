"""Document extraction and explicit review/send boundary; no inference calls."""
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from document_upload import (
    DocumentError, MAX_FILE_BYTES, MAX_PDF_PAGES, MAX_TEXT_CHARS,
    extract_document, reviewed_message,
)


def write_docx(path, text=None, xml=None):
    if xml is None:
        xml = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               f'<w:body><w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p></w:body></w:document>').encode()
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
    return path


def write_pdf(path, text="I am moving to a rented apartment in Lusail.", pages=1, encrypted=False):
    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    for _ in range(pages):
        page = writer.add_blank_page(width=612, height=792)
        if text:
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = stream
    if encrypted:
        writer.encrypt("test-password")
    writer.write(path)
    return path


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_text_encodings_and_arabic(tmp_path, encoding):
    path = tmp_path / "notes.txt"
    path.write_text("I am renting. بطاقة صحية", encoding=encoding)
    result = extract_document(path)
    assert result.text == "I am renting. بطاقة صحية"
    assert not result.truncated


def test_redacts_before_preview(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("QID 12345678901; phone 55123456; sample@example.com; OTP: 123456", encoding="utf-8")
    result = extract_document(path)
    assert result.redacted
    for secret in ("12345678901", "55123456", "sample@example.com", "123456"):
        assert secret not in result.text


def test_pdf_extracts_actual_text(tmp_path):
    result = extract_document(write_pdf(tmp_path / "notes.pdf"))
    assert "rented apartment in Lusail" in result.text
    assert result.skipped_pages == 0


def test_docx_extracts_actual_text(tmp_path):
    result = extract_document(write_docx(tmp_path / "notes.docx", "I need a health card. بطاقة صحية"))
    assert result.text == "I need a health card. بطاقة صحية"


def test_docx_table_and_paragraph_boundaries(tmp_path):
    xml = b'''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
    <w:p><w:r><w:t>Moving home</w:t></w:r></w:p><w:tbl><w:tr>
    <w:tc><w:p><w:r><w:t>Lease</w:t><w:tab/><w:t>not authenticated</w:t></w:r></w:p></w:tc>
    </w:tr></w:tbl></w:body></w:document>'''
    assert extract_document(write_docx(tmp_path / "notes.docx", xml=xml)).text == "Moving home\nLease\tnot authenticated"


@pytest.mark.parametrize("filename,data,match", [
    ("notes.png", b"PNG", "Supported files"),
    ("empty.txt", b"", "empty"),
    ("blank.txt", b" \n\t", "No readable text"),
    ("bad.pdf", b"not pdf", "not a readable PDF"),
    ("bad.docx", b"not zip", "could not be read"),
    ("bad.txt", b"\xff\x80", "encoding"),
    ("binary.txt", b"hi\x00there", "plain text"),
])
def test_bad_uploads_have_actionable_errors(tmp_path, filename, data, match):
    path = tmp_path / filename
    path.write_bytes(data)
    with pytest.raises(DocumentError, match=match):
        extract_document(path)


def test_file_limit(tmp_path):
    path = tmp_path / "large.txt"
    path.write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    with pytest.raises(DocumentError, match="5 MB"):
        extract_document(path)


def test_truncation_is_reported(tmp_path):
    path = tmp_path / "long.txt"
    path.write_text("a" * (MAX_TEXT_CHARS + 10))
    result = extract_document(path)
    assert result.truncated
    assert len(result.text) == MAX_TEXT_CHARS


def test_encrypted_pdf(tmp_path):
    with pytest.raises(DocumentError, match="Password-protected"):
        extract_document(write_pdf(tmp_path / "locked.pdf", encrypted=True))


def test_pdf_page_limit(tmp_path):
    with pytest.raises(DocumentError, match="20 pages"):
        extract_document(write_pdf(tmp_path / "long.pdf", pages=MAX_PDF_PAGES + 1))


def test_image_only_or_blank_pdf_reports_ocr_requirement(tmp_path):
    with pytest.raises(DocumentError, match="OCR"):
        extract_document(write_pdf(tmp_path / "blank.pdf", text=""))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_docx_entities_are_rejected(tmp_path, encoding):
    xml = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY sample "secret">]><x>&sample;</x>'
    with pytest.raises(DocumentError, match="unsupported XML"):
        extract_document(write_docx(tmp_path / "entities.docx", xml=xml.encode(encoding)))


def test_expanded_docx_limit(tmp_path, monkeypatch):
    import document_upload
    monkeypatch.setattr(document_upload, "MAX_EXPANDED_BYTES", 100)
    with pytest.raises(DocumentError, match="too large when expanded"):
        extract_document(write_docx(tmp_path / "large.docx", "x" * 101))


def test_review_preserves_question_and_redacts_edits():
    message = reviewed_message("I am renting. QID 12345678901", "What should I do?")
    assert message.startswith("What should I do?")
    assert "12345678901" not in message
    assert "I am renting" in message
    assert reviewed_message("I am renting. QID 12345678901", message) == message


@pytest.mark.parametrize("text", ["", " ", "x" * (MAX_TEXT_CHARS + 1)])
def test_invalid_review_cannot_be_copied(text):
    with pytest.raises(DocumentError):
        reviewed_message(text, "Keep my question")


def test_preview_and_copy_never_invoke_ai(tmp_path, monkeypatch):
    import legacy_app as app
    monkeypatch.setattr(app, "process_message", lambda *_: pytest.fail("Upload must not invoke inference"))
    path = tmp_path / "notes.txt"
    path.write_text("I am moving to a rented apartment in Lusail.")
    preview, status, button = app.preview_document(path)
    assert preview["visible"] and button["interactive"]
    message, status = app.use_document(preview["value"], "What should I update?")
    assert "rented apartment" in message
    assert "Copied" in status


def test_invalid_replacement_clears_previous_preview(tmp_path):
    import legacy_app as app
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"bad")
    preview, status, button = app.preview_document(path)
    assert preview["value"] == ""
    assert not preview["visible"] and not button["interactive"]
    assert "not a readable PDF" in status
    assert app.reset_upload()[0] is None
    assert not app.reset_upload()[3]["interactive"]


def test_reviewed_document_drives_existing_journey(tmp_path, monkeypatch):
    import legacy_app as app
    from workflows import new_state
    monkeypatch.delenv("HF_TOKEN", raising=False)
    path = tmp_path / "notes.txt"
    path.write_text("I am moving to a rented apartment in Lusail. My lease is not authenticated.")
    message = reviewed_message(extract_document(path).text, "What should I update?")
    _, state, plan, _, _, _ = app.respond(message, [], new_state(), [])
    assert state["intent"] == "move_home"
    assert state["facts"]["lease_authenticated"] is False
    assert "source" in plan
