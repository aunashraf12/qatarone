"""Feature 5: document readiness and form assistance. All documents are synthetic."""
import json
import logging
import socket
from datetime import date
from io import BytesIO

import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from agent import process_message
from docintel import forms, pipeline, readiness
from docintel import ui as docs_ui
from docintel.extract import analyze, parse_date
from docintel.parse import Line, ParsedDocument, parse_document
from docintel.storage import DocumentStore, UploadRejected, safe_display_name
from docintel.vision import OcrLine, OcrResult, UnavailableProvider, VisionProvider
from journey_engine.knowledge_provider import service_intent
from planning.session import PlanningSession
from workflows import new_state

TODAY = date(2026, 11, 6)
FAKE_QID_NUMBER = "28400000001"     # synthetic
HEALTH_CARD = "svc.request-to-renew-health-card"
ESTABLISHMENT = "svc.request-registration-of-record-data-for-new-establishment"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr("docintel.storage._STORE", DocumentStore(tmp_path / "store"))


def write_pdf(path, lines):
    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page = writer.add_blank_page(width=612, height=792)
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    stream.set_data(("BT /F1 12 Tf 50 700 Td 14 TL " + " ".join(f"({l}) Tj T*" for l in lines) + " ET").encode())
    page[NameObject("/Contents")] = stream
    writer.write(path)
    return path


def qid_pdf(tmp_path, expiry="31/12/2027", extra=()):
    return write_pdf(tmp_path / "my qid.pdf", ["STATE OF QATAR - RESIDENCE PERMIT / QATAR ID", "Name: Sample Person",
                                              f"ID No: {FAKE_QID_NUMBER}", f"Expiry date: {expiry}", *extra])


def png_bytes(size=(800, 500)):
    buffer = BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return buffer.getvalue()


class FakeOCR:
    """A local test double standing in for Tesseract."""
    name, remote = "fake-local-ocr", False

    def __init__(self, lines):
        self.lines, self.calls = lines, 0

    def available(self):
        return True

    def ocr(self, image):
        self.calls += 1
        return OcrResult([OcrLine(text, conf) for text, conf in self.lines])


# ---------------------------------------------------------------------- storage & validation
def test_storage_uses_random_ids_and_safe_names(tmp_path):
    store = DocumentStore(tmp_path / "s")
    stored = store.save(b"%PDF-1.4 minimal", "../../etc/passwd.pdf")
    assert stored.path.parent == (tmp_path / "s").resolve()
    assert len(stored.doc_id) == 32 and stored.display_name == "passwd.pdf"
    assert safe_display_name("..\\..\\evil<script>.pdf") == "evil_script_.pdf"
    with pytest.raises(UploadRejected):
        store.read("../../secret", "pdf")


@pytest.mark.parametrize("data, name", [
    (b"", "empty.pdf"),
    (png_bytes(), "photo.pdf"),          # contents do not match extension
    (b"%PDF-1.4", "doc.png"),
    (b"MZ\x90\x00binary", "tool.exe"),
    (b"x" * (5 * 1024 * 1024 + 1), "big.txt"),
])
def test_rejects_invalid_uploads(tmp_path, data, name):
    with pytest.raises(UploadRejected):
        DocumentStore(tmp_path / "s").save(data, name)


def test_delete_and_stale_cleanup(tmp_path):
    store = DocumentStore(tmp_path / "s")
    stored = store.save(b"Name: A", "a.txt")
    assert store.delete(stored.doc_id) and not stored.path.exists()
    stored = store.save(b"Name: B", "b.txt")
    assert store.cleanup_stale(now=stored.path.stat().st_mtime + 3601) == 1
    assert not stored.path.exists()


@pytest.mark.parametrize("data, name", [(b"%PDF-1.4 not really a pdf", "broken.pdf"),
                                        (png_bytes()[:60], "truncated.png")])
def test_malformed_files_fail_safely(tmp_path, data, name):
    path = tmp_path / name
    path.write_bytes(data)
    with pytest.raises(Exception) as error:
        pipeline.ingest(str(path))
    assert "Traceback" not in str(error.value) and str(tmp_path) not in str(error.value)
    assert list((tmp_path / "store").glob("*.*")) == []      # nothing left behind


# ---------------------------------------------------------------------- parsing & extraction
def test_digital_pdf_extraction_with_provenance_and_hidden_numbers(tmp_path):
    record = pipeline.ingest(str(qid_pdf(tmp_path)), today=TODAY)
    assert record["doc_type"] == "qid" and record["method"] == "pdf_text" and not record["confirmed"]
    fields = record["fields"]
    assert fields["holder_name"]["value"] == "Sample Person"
    assert (fields["holder_name"]["page"], fields["holder_name"]["line"]) == (1, 2)
    assert fields["expiry_date"]["value"] == "2027-12-31" and fields["expiry_date"]["confidence"] >= 0.8
    assert fields["qid_number"]["status"] == "hidden_present" and fields["qid_number"]["value"] is None
    assert FAKE_QID_NUMBER not in json.dumps(record)            # the number is never stored


def test_images_without_ocr_need_review(tmp_path):
    path = tmp_path / "scan.png"
    path.write_bytes(png_bytes())
    record = pipeline.ingest(str(path), provider=UnavailableProvider())
    assert record["method"] == "none" and not record["readable"]
    assert any("No OCR engine" in w for w in record["warnings"])
    assert all(f["value"] is None for f in record["fields"].values())


def test_local_ocr_provider_and_low_confidence(tmp_path):
    path = tmp_path / "passport.jpg"
    buffer = BytesIO()
    Image.new("RGB", (900, 600), "white").save(buffer, format="JPEG")
    path.write_bytes(buffer.getvalue())
    ocr = FakeOCR([("PASSPORT", 0.95), ("Passport No: X1234567", 0.9), ("Name: Sample Person", 0.95),
                   ("Date of expiry: 03/04/2030", 0.55)])
    assert isinstance(ocr, VisionProvider)
    record = pipeline.ingest(str(path), provider=ocr, today=TODAY)
    assert ocr.calls == 1 and record["doc_type"] == "passport" and record["method"] == "ocr"
    expiry = record["fields"]["expiry_date"]
    assert expiry["status"] == "uncertain"                     # ambiguous day/month and weak OCR
    assert "X1234567" not in json.dumps(record)


def test_remote_vision_provider_needs_consent(tmp_path):
    class Remote(FakeOCR):
        name, remote = "remote-model", True
    remote = Remote([("Name: X", 1.0)])
    stored = DocumentStore(tmp_path / "s").save(png_bytes(), "x.png")
    parsed = parse_document(stored, png_bytes(), remote, consent_remote=False)
    assert remote.calls == 0 and any("consent" in w for w in parsed.warnings)
    parse_document(stored, png_bytes(), remote, consent_remote=True)
    assert remote.calls == 1


def test_never_guesses_unlabelled_values_or_attestation():
    parsed = ParsedDocument("txt", [Line(1, 1, "MARRIAGE CERTIFICATE"), Line(1, 2, "12/05/2020"),
                                    Line(1, 3, "ATTESTED — official stamp")], 1)
    extraction = analyze(parsed, TODAY)
    assert extraction.doc_type == "marriage_certificate"
    assert extraction.fields["issue_date"].status == "missing"        # unlabelled date not used
    assert extraction.fields["attested"].status == "self_reported"    # stamp text is not proof
    assert extraction.fields["attested"].value is None


def test_date_parsing():
    assert parse_date("31/12/2027") == ("2027-12-31", False)
    assert parse_date("03/04/2030") == ("2030-04-03", True)
    assert parse_date("5 March 2028") == ("2028-03-05", False)
    assert parse_date("32/13/2020") == (None, False)


# ---------------------------------------------------------------------- confirmation & readiness
def journey(intents):
    planning = PlanningSession()
    session = {"goals": [], "facts": {}, "completed": [], "skipped": [], "history": [], "pending": None, "notices": []}
    for i, sid in enumerate(intents, 1):
        session["goals"].append({"key": f"g{i}", "clause": sid, "status": "resolved", "service_id": sid,
                                 "intent_id": service_intent(sid), "title": sid, "options": []})
    return planning, session


def test_readiness_lifecycle_missing_review_present(tmp_path):
    planning, session = journey([HEALTH_CARD])
    graph = planning.graph(session)
    from knowledge import get_knowledge_base
    required = readiness.required_documents(graph, get_knowledge_base())
    qid_reqs = [r for r in required if r.doc_type == "qid"]
    assert len(qid_reqs) == 1 and len(qid_reqs[0].published_names) >= 3   # duplicates grouped
    assert qid_reqs[0].verification_status == "source_extracted"
    assert readiness.evaluate(required, [], graph, TODAY)[0].status == "missing"

    record = pipeline.ingest(str(qid_pdf(tmp_path)), today=TODAY)
    assert readiness.evaluate(required, [record], graph, TODAY)[0].status == "needs_review"
    confirmed = pipeline.confirm(record, {})
    item = readiness.evaluate(required, [confirmed], graph, TODAY)[0]
    assert item.status == "present" and "authenticity" in item.reason

    expired = pipeline.confirm(pipeline.ingest(str(qid_pdf(tmp_path, "01/01/2025")), today=TODAY), {})
    assert readiness.evaluate(required, [expired], graph, TODAY)[0].status == "needs_review"


def test_unreadable_document_is_never_present(tmp_path):
    planning, session = journey([HEALTH_CARD])
    graph = planning.graph(session)
    from knowledge import get_knowledge_base
    required = readiness.required_documents(graph, get_knowledge_base())
    path = tmp_path / "scan.png"
    path.write_bytes(png_bytes())
    record = pipeline.confirm(pipeline.ingest(str(path), provider=UnavailableProvider()), {}, doc_type="qid")
    assert readiness.evaluate(required, [record], graph, TODAY)[0].status == "needs_review"
    assert readiness.implied_facts([record], TODAY) == {}                 # no expiry -> validity never assumed


def test_completed_task_makes_requirement_not_applicable():
    planning, session = journey([HEALTH_CARD])
    session["completed"] = [HEALTH_CARD]
    graph = planning.graph(session)
    from knowledge import get_knowledge_base
    items = readiness.evaluate(readiness.required_documents(graph, get_knowledge_base()), [], graph, TODAY)
    assert {i.status for i in items} == {"not_applicable"}


def test_corrections_are_validated(tmp_path):
    record = pipeline.ingest(str(qid_pdf(tmp_path)), today=TODAY)
    with pytest.raises(pipeline.ReviewError):
        pipeline.confirm(record, {"expiry_date": "next year"})
    corrected = pipeline.confirm(record, {"expiry_date": "30/06/2028", "holder_name": "Sample Q. Person"})
    assert corrected["fields"]["expiry_date"]["value"] == "2028-06-30"
    assert corrected["fields"]["expiry_date"]["status"] == "user_entered"
    retyped = pipeline.confirm(record, {}, doc_type="passport")
    assert retyped["doc_type"] == "passport" and "passport_number" in retyped["fields"]
    with pytest.raises(pipeline.ReviewError):
        pipeline.confirm(pipeline.change_type(record, "other"), {})


def test_only_confirmed_documents_update_context_and_recalculate_graph(tmp_path):
    planning, session = journey([ESTABLISHMENT])
    graph = planning.graph(session)
    assert "kb.has_valid_qid" in [m.fact_id for m in graph.missing_facts if m.blocking]

    record = pipeline.ingest(str(qid_pdf(tmp_path)), today=TODAY)
    provider = planning.planner.provider
    assert readiness.sync_document_facts(session, [record], provider, TODAY) == []    # unconfirmed: no effect
    confirmed = pipeline.confirm(record, {})
    notes = readiness.sync_document_facts(session, [confirmed], provider, TODAY)
    assert session["facts"]["kb.has_valid_qid"] is True and notes
    graph = planning.graph(session)
    assert "kb.has_valid_qid" not in [m.fact_id for m in graph.missing_facts]

    expired = pipeline.confirm(pipeline.ingest(str(qid_pdf(tmp_path, "01/01/2025")), today=TODAY), {})
    readiness.sync_document_facts(session, [expired], provider, TODAY)
    assert planning.graph(session).nodes[0].status.value == "blocked"         # verified prerequisite now unmet

    readiness.sync_document_facts(session, [], provider, TODAY)                # document deleted
    assert "kb.has_valid_qid" not in session["facts"]


# ---------------------------------------------------------------------- forms
def test_form_prefill_uses_confirmed_values_only(tmp_path):
    planning, session = journey([HEALTH_CARD])
    graph = planning.graph(session)
    from knowledge import get_knowledge_base
    required = readiness.required_documents(graph, get_knowledge_base())
    record = pipeline.ingest(str(qid_pdf(tmp_path)), today=TODAY)

    items = readiness.evaluate(required, [record], graph, TODAY)
    schema = forms.schema_for_service(HEALTH_CARD, "Request to Renew Health Card", items)
    assert schema.official is False
    unconfirmed = {f.key: f for f in forms.prefill(schema, [record], items).fields}
    assert unconfirmed["applicant_name"].state == "needs_confirmation" and unconfirmed["applicant_name"].value is None

    confirmed = pipeline.confirm(record, {})
    items = readiness.evaluate(required, [confirmed], graph, TODAY)
    preview = forms.prefill(schema, [confirmed], items, "https://hukoomi.gov.qa/en/services/request-to-renew-health-card")
    fields = {f.key: f for f in preview.fields}
    assert fields["applicant_name"].value == "Sample Person"
    assert fields["qid.expiry_date"].value == "2027-12-31"
    assert fields["qid.qid_number"].state == "enter_on_portal" and fields["qid.qid_number"].value is None

    with pytest.raises(ValueError):
        forms.export_html(preview, reviewed=False)
    html = forms.export_html(preview, reviewed=True)
    assert "NOT AN OFFICIAL GOVERNMENT FORM" in html and FAKE_QID_NUMBER not in html


def test_no_document_content_is_logged(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    record = pipeline.ingest(str(qid_pdf(tmp_path)), today=TODAY)
    pipeline.confirm(record, {})
    assert "Sample Person" not in caplog.text and FAKE_QID_NUMBER not in caplog.text


# ---------------------------------------------------------------------- acceptance through the app
def test_acceptance_document_workflow_through_app_callbacks(tmp_path):
    import legacy_app as app
    # 1. Start a document-dependent multi-service workflow.
    _, state, _, _, _, _ = app.respond("I need to renew my QID and health card", [], new_state(), [])
    assert state["intent"] == "journey"
    html = docs_ui.readiness_html(state)
    assert "Missing" in html and "Please upload it" in html and "Qatar ID" in html

    # 2-3. Upload a synthetic document; fields are extracted for review.
    state, rows, _, _, selected, summary, readiness_html, note = docs_ui.on_upload(str(qid_pdf(tmp_path)), state)
    assert selected and "Not confirmed" in summary and "Needs review" in readiness_html
    assert ["QID number", "(hidden)"] == rows[1][:2]

    # 4. The user corrects a value and confirms.
    rows[2][1] = "31/12/2027"
    state, rows, _, summary, readiness_html, note, facts = docs_ui.on_confirm(state, selected, "qid", rows)
    assert "Confirmed by you" in summary and "Present" in readiness_html
    assert state["journey"]["facts"]["kb.has_valid_qid"] is True and facts

    # 5. The next question no longer asks for something the document established.
    _, _, _, state, _ = process_message("1", state)
    assert state["journey"]["pending"] is None or state["journey"]["pending"]["key"] != "kb.has_valid_qid"

    # 6. A supported mock preparation sheet is prefilled.
    preview = docs_ui.on_form_preview(state, HEALTH_CARD)
    assert "Sample Person" in preview and "NOT AN OFFICIAL GOVERNMENT FORM" in preview
    path, message = docs_ui.on_form_download(state, HEALTH_CARD, reviewed=True)
    assert path and path.endswith(".html")

    # Deleting the document removes the file and withdraws the fact.
    state, *_ = docs_ui.on_delete(state, selected)
    assert "kb.has_valid_qid" not in state["journey"]["facts"]
    assert not list((tmp_path / "store").glob(f"{selected}.*"))
