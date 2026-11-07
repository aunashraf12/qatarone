"""Integration: chat -> official form questions -> uploads (text + OCR'd image) -> review -> official PDF.

Drives the real Gradio callbacks in ``app.py`` with the language model off and a fake OCR provider injected
through ``ocr.set_provider``. Nothing here touches the network, a real OCR engine or a real document.
"""
import shutil
import tempfile
from pathlib import Path

import pytest
from PIL import Image

import ocr
import pdf_forms
import storage

SAMPLES = Path(__file__).parent.parent / "data" / "samples"
NA = "svc.request-to-add-or-update-national-address-for-individuals"
BILL_LINES = ["KAHRAMAA  Electricity and Water Bill", "Customer name: Maria Santos Demo", "Electricity number: 123456789",
              "Building: 12", "Zone: 70", "Street: 303", "Unit: 4", "Consumption this month: 412 kWh"]


class FakeProvider:
    """Stands in for RapidOCR: returns fixed lines for any image."""
    remote = False

    def __init__(self, lines, confidence=0.96, name="fake"):
        self.lines, self.confidence, self.name, self.calls = lines, confidence, name, 0

    def available(self):
        return True

    def read_image(self, image, page):
        self.calls += 1
        return [ocr.OcrLine(text, self.confidence, page, (0, 20 * i, 400, 20 * i + 16)) for i, text in enumerate(self.lines)]


@pytest.fixture
def fake_ocr():
    provider = FakeProvider(BILL_LINES)
    ocr.set_provider(provider)
    yield provider
    ocr.set_provider(None)


def say(app, state, text):
    return app.respond(text, state)[0]


def tap(app, state, label):
    labels = [b["label"] for b in state["ui"]["buttons"]]
    assert label in labels, f"button {label!r} not offered; got {labels}"
    return app.press(labels.index(label), state)[0]


def reply(state):
    return state["history"][-1]["content"]


def temp_copy(sample, name=None):
    """Uploads are Gradio temp copies: give the app a copy it may delete."""
    folder = Path(tempfile.mkdtemp(prefix="tayseer-upload-"))
    target = folder / (name or sample.name)
    shutil.copy(sample, target)
    return target


def bill_image(tmp_path):
    path = tmp_path / "kahramaa_bill.png"
    Image.new("RGB", (640, 480), "white").save(path)
    return path


def review_rows(app, out):
    return out[app.OUTPUTS.index(app.review_table)]


def test_national_address_end_to_end(offline_app, fake_ocr, tmp_path):
    app = offline_app
    # 1. the sentence resolves to the national-address service and the official form is prepared
    state = say(app, None, "I moved to Lusail and want to update my National Address.")
    assert [v["id"] for v in app.journey.task_views(state)] == [NA]
    assert state["forms"][NA]["template_id"] == "moi.national_address_individuals"
    assert state["pending"]["kind"] == "form_field" and state["pending"]["field_id"] == "request_type"
    assert "new address registration or a change" in reply(state)
    assert [b["label"] for b in state["ui"]["buttons"]] == ["Registration of new address", "Change of address"]
    state = tap(app, state, "Change of address")
    assert state["forms"][NA]["values"]["request_type"] == {"value": "change", "source": "you said", "status": "confirmed"}
    state = say(app, state, "resident")
    assert state["pending"]["field_id"] == "full_name"
    # 2. the QID card (text) answers name + QID: those are never asked again
    out = app.on_upload([str(temp_copy(SAMPLES / "sample_qid_card.txt"))], state)
    state = app.confirm_document(review_rows(app, out), out[0])[0]
    values = state["forms"][NA]["values"]
    assert values["full_name"]["status"] == "confirmed" and values["qid_number"]["value"] == "29860812345"
    assert state["pending"]["field_id"] == "mobile" and "mobile" in reply(state).lower()
    # 3. a wrong answer is re-asked with the reason, a right one is stored
    state = say(app, state, "abc")
    assert "doesn't look right" in reply(state) and "8-digit" in reply(state) and state["pending"]["field_id"] == "mobile"
    state = say(app, state, "55123456")
    assert values_of(state)["mobile"] == "55123456" and state["pending"]["field_id"] == "building_number"
    state = say(app, state, "12")
    state = say(app, state, "69")                                     # the user's zone, wrong as it turns out
    state = say(app, state, "303")
    assert state["pending"]["field_id"] == "work_status"
    # 4. the Kahramaa bill is a PNG read by the (fake) OCR provider; it disagrees on the zone
    out = app.on_upload([str(temp_copy(bill_image(tmp_path)))], state)
    doc = out[0]["documents"][-1]
    assert fake_ocr.calls >= 1 and doc["type"] == "utility_bill" and doc["read_by"] == "fake" and doc["status"] == "needs_review"
    by_field = {f["field"]: f for f in doc["fields"]}
    assert by_field["zone"]["value"] == "70" and by_field["building_number"]["value"] == "12" and by_field["street"]["value"] == "303"
    assert by_field["electricity_number"]["value"] == "123456789" and by_field["zone"]["page"] == 1 and by_field["zone"]["snippet"]
    assert "using OCR" in reply(out[0])
    rows = review_rows(app, out)
    assert [r[0] for r in rows][:3] == ["Full name", "Electricity number", "Building number"]
    state = app.confirm_document(rows, out[0])[0]
    zone = state["forms"][NA]["values"]["zone"]
    assert zone["status"] == "conflicting" and zone["value"] == "69" and zone["alt"]["value"] == "70"
    assert state["pending"]["field_id"] == "zone" and "you said 69" in reply(state) and "70" in reply(state)
    state = say(app, state, "70")
    assert state["forms"][NA]["values"]["zone"] == {"value": "70", "source": "you said", "status": "confirmed", "seen": ["70", "69"]}
    assert state["pending"]["field_id"] == "work_status"
    state = say(app, state, "Student")
    assert state["pending"]["kind"] == "checkpoint" and "Generate official PDF" in reply(state)
    # 5. Form tab: statuses per field, then the official PDF
    rows = app.forms.rows(state["forms"][NA])
    by_label = {r[0]: r for r in rows}
    assert by_label["Zone *"][1] == "70" and by_label["Zone *"][2].startswith("Confirmed")
    assert by_label["Electricity number"][2].startswith("Confirmed · Kahramaa bill")
    assert by_label["Email"][2].startswith("Optional")
    assert by_label["Date"][2] == "Optional · Leave blank to date it when you sign"   # the applicant dates it when signing
    out = app.generate_form(NA, state)
    state = out[0]
    generated = state["forms"][NA]["generated"]
    assert generated and Path(generated["pdf"]).exists() and generated["pdf"].endswith(".pdf")
    assert generated["previews"] and Path(generated["previews"][0]).exists() and generated["previews"][0].endswith(".png")
    download = out[app.OUTPUTS.index(app.form_download)]
    assert download["value"] == generated["pdf"] and download["visible"] is True
    gallery = out[app.OUTPUTS.index(app.form_gallery)]
    assert gallery["visible"] is True and gallery["value"] == generated["previews"]
    template = pdf_forms.template_for_service(NA)
    back = pdf_forms.values_from_pdf(template, generated["pdf"])
    assert back["zone"] == "70" and back["building_number"] == "12" and back["street"] == "303"
    assert back["qid_number"] == "29860812345" and back["full_name"] == "Maria Santos Demo" and back["mobile"] == "55123456"
    assert back["request_type"] == "change" and back["category"] == "resident" and back["work_status"] == "student"
    raw = pdf_forms.read_back(generated["pdf"])
    assert "Maria Santos Demo" in raw.values() and "signature" not in {k.lower() for k, v in raw.items() if v}
    assert "date_signed" not in back and (raw["39"], raw["40"], raw["41"]) == ("", "", "")   # dated by the applicant when signing
    text = reply(state)
    assert "official form is ready" in text and "sign and date it yourself" in text
    assert text.lower().count("ready") == 1 and text.count("Form tab") == 1                   # said once, not twice
    # generating never completes the task
    assert app.journey.task_views(state)[0]["status"] != "done" and state["execution"][NA]["status"] != "done"
    assert any(s["id"] == "review" and s["evidence"].startswith("Official form ready") for s in state["execution"][NA]["steps"])
    # 6. storage masks identifiers on confirmed documents; the profile keeps the full value for the session
    stored = storage.for_storage(state)
    qid_fields = [f for d in stored["documents"] for f in d["fields"] if f["field"] == "qid_number"]
    assert qid_fields and qid_fields[0]["value"] == "XXXXXXX2345"
    assert state["profile"]["qid_number"]["value"] == "29860812345"
    assert storage.load_journey(state["journey_key"])["documents"][0]["fields"][1]["value"] == "XXXXXXX2345"
    # 7. a later edit replaces the file on regeneration
    rows = app.forms.rows(state["forms"][NA])
    rows = [[r[0], "name@example.com" if r[0] == "Email" else r[1], r[2]] for r in rows]
    state = app.save_form(rows, NA, state)[0]
    assert state["forms"][NA]["generated"] is None and not Path(generated["pdf"]).exists()
    out = app.generate_form(NA, state)
    again = out[0]["forms"][NA]["generated"]
    assert again["pdf"] != generated["pdf"] and pdf_forms.values_from_pdf(template, again["pdf"])["email"] == "name@example.com"


def values_of(state):
    return {k: v["value"] for k, v in state["forms"][NA]["values"].items() if v.get("value")}


def test_composer_image_goes_through_ingestion_and_shows_in_history(offline_app, fake_ocr, tmp_path):
    app = offline_app
    state = say(app, None, "update my national address")
    upload = temp_copy(bill_image(tmp_path))
    out = app.respond({"text": "here is my bill", "files": [str(upload)]}, state)
    state = out[0]
    assert not upload.exists(), "the Gradio temp copy is deleted after reading"
    doc = state["documents"][-1]
    assert doc["type"] == "utility_bill" and doc["status"] == "needs_review"
    user_turns = [t for t in state["history"] if t["role"] == "user"]
    attached = user_turns[-2]["content"]                                  # the attachment turn precedes the text turn
    assert isinstance(attached, list) and attached[0]["path"].endswith(".jpg") and Path(attached[0]["path"]).exists()
    assert attached[0]["alt_text"] == "Attached image: kahramaa_bill.png"
    assert user_turns[-1]["content"] == "here is my bill"
    assert "I read your Kahramaa bill using OCR" in state["history"][-3]["content"]
    assert out[app.OUTPUTS.index(app.review_box)]["visible"] is True


def test_unsupported_and_oversized_files_are_refused_politely(offline_app, fake_ocr, tmp_path):
    app = offline_app
    state = say(app, None, "update my national address")
    exe = tmp_path / "setup.exe"
    exe.write_bytes(b"MZ")
    big = tmp_path / "huge.pdf"
    with big.open("wb") as fh:
        fh.truncate(15 * 1024 * 1024 + 1)
    state = app.on_upload([str(exe), str(big)], state)[0]
    assert state["documents"] == []
    text = reply(state)
    assert "not supported" in text and "larger than 15 MB" in text and "setup.exe" in text and "huge.pdf" in text
    # only Gradio's temporary copies are removed after reading; a file the user keeps elsewhere never is
    assert not app._is_temp_upload(SAMPLES / "sample_qid_card.txt") and app._is_temp_upload(exe)
    state = app.on_upload([str(SAMPLES / "sample_qid_card.txt")], state)[0]
    assert (SAMPLES / "sample_qid_card.txt").exists() and state["documents"][-1]["type"] == "qid_card"


def test_two_documents_queue_for_review_one_at_a_time(offline_app, fake_ocr, tmp_path):
    app = offline_app
    state = say(app, None, "update my national address")
    out = app.on_upload([str(temp_copy(SAMPLES / "sample_qid_card.txt")), str(temp_copy(bill_image(tmp_path)))], state)
    state = out[0]
    assert [d["type"] for d in state["documents"]] == ["qid_card", "utility_bill"]
    assert "QID card" in out[app.OUTPUTS.index(app.review_title)] and state["ui"]["review_doc"] == state["documents"][0]["id"]
    out = app.confirm_document(review_rows(app, out), state)
    state = out[0]
    assert state["documents"][0]["status"] == "confirmed"
    assert "Kahramaa bill" in out[app.OUTPUTS.index(app.review_title)] and state["ui"]["review_doc"] == state["documents"][1]["id"]
    out = app.discard_document(state)
    assert out[app.OUTPUTS.index(app.review_box)]["visible"] is False and len(out[0]["documents"]) == 1


def test_confirmed_fields_are_never_re_asked(offline_app, fake_ocr):
    app = offline_app
    state = say(app, None, "update my national address")
    state = say(app, state, "new")
    state = say(app, state, "citizen")
    assert state["pending"]["field_id"] == "full_name"
    out = app.on_upload([str(temp_copy(SAMPLES / "sample_qid_card.txt"))], state)
    state = app.confirm_document(review_rows(app, out), out[0])[0]
    asked = []
    for answer in ("55123456", "12", "69", "303", "working", "12345678", "Demo Trading W.L.L"):
        asked.append(state["pending"]["field_id"])
        state = say(app, state, answer)
    assert "full_name" not in asked and "qid_number" not in asked and "request_type" not in asked
    assert asked == ["mobile", "building_number", "zone", "street", "work_status", "establishment_number", "employer_name"]
    assert state["pending"]["kind"] == "checkpoint"
    # skipping an optional-looking answer is honoured and not re-asked
    state2 = say(app, None, "update my national address")
    state2 = say(app, state2, "skip")
    assert state2["forms"][NA]["values"]["request_type"].get("skipped") and state2["pending"]["field_id"] == "category"


def test_invalid_answers_are_not_asked_forever(offline_app):
    app = offline_app
    state = say(app, None, "update my national address")
    state = say(app, state, "new")
    state = say(app, state, "citizen")
    state = say(app, state, "Maria Santos Demo")
    assert state["pending"]["field_id"] == "qid_number"
    for attempt in range(app.conversation.MAX_FORM_ATTEMPTS - 1):
        state = say(app, state, "1234")                                   # not an 11-digit QID
        assert state["pending"]["field_id"] == "qid_number" and "Could you give it again" in reply(state)
        assert "1234" not in reply(state)                                 # the rejected value is never echoed
    state = say(app, state, "1234")
    assert state["forms"][NA]["values"]["qid_number"].get("skipped") and state["pending"]["field_id"] != "qid_number"
    assert "leave it blank" in reply(state) and "Form tab" in reply(state)
    assert "Could you give it again" not in reply(state)


def test_conflicting_identifiers_are_masked_in_chat_text(offline_app):
    forms = offline_app.forms
    instance = {"template_id": "moi.national_address_individuals", "service_id": NA, "status": "draft", "generated": None,
                "values": {"qid_number": {"value": "29860812345", "source": "you said", "status": "conflicting",
                                          "alt": {"value": "28412345678", "source": "QID card (qid.txt)"}}}}
    question = forms.question_for(instance, "qid_number")
    issues = " ".join(forms.problems(instance))
    for text in (question, issues):
        assert "•••••••2345" in text and "•••••••5678" in text
        assert "29860812345" not in text and "28412345678" not in text
    rows = forms.rows(instance)                       # the editable Form tab keeps full values: the user corrects them there
    assert next(r for r in rows if r[0].startswith("QID"))[1] == "29860812345"


def test_practice_forms_unchanged_for_other_services(offline_app):
    app = offline_app
    state = say(app, None, "I need to renew my QID")
    out = app.on_upload([str(temp_copy(SAMPLES / "sample_qid_card.txt"))], state)
    state = app.confirm_document(review_rows(app, out), out[0])[0]
    instance = state["forms"]["svc.renew-residence-permit-for-expatriates"]
    assert "template_id" not in instance and instance["values"]["full_name"] == {"value": "Maria Santos Demo", "source": "QID card (sample_qid_card.txt)"}
    assert state["pending"]["kind"] == "checkpoint"                        # no form_field questions for practice forms
    rendered = app.render(state)
    assert rendered[app.OUTPUTS.index(app.export)]["visible"] is True and rendered[app.OUTPUTS.index(app.generate_btn)]["visible"] is False


def test_consent_is_stored_and_passed_to_the_reader(offline_app, monkeypatch, tmp_path):
    app = offline_app
    seen = {}
    real = app.documents.ingest

    def spy(path, *args, **kwargs):
        seen.update(kwargs)
        return real(path, *args, **kwargs)
    monkeypatch.setattr(app.documents, "ingest", spy)
    state = app.set_consent(True, None)
    assert state["ui"]["consent_remote"] is True
    state = app.on_upload([str(temp_copy(SAMPLES / "sample_qid_card.txt"))], state)[0]
    assert seen["consent_remote"] is True
    assert app.render(state)[app.OUTPUTS.index(app.consent)]["value"] is True
