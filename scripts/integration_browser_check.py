"""Browser integration check: voice dictation + document intelligence in ONE Chromium session.

    python scripts/integration_browser_check.py --out DIR            # mock speech provider, real local OCR (rapidocr)
    Options: --port 7863  --channel chrome|msedge|chromium  --viewport 1280x900  --headed

Journey (National Address): dictate -> edit -> send -> quick reply -> typed answers -> attach a SYNTHETIC scanned
QID PDF through the composer (fallback: #doc-upload) -> review -> confirm -> Kahramaa bill via #doc-upload ->
confirm -> resolve zone conflict -> checkpoint -> Generate official PDF -> gallery preview -> download -> validate
the PDF with pypdf / pymupdf. Then: second dictation appends; dictation keeps a composer attachment; typed message.

Reuses Server/launch/Page/Check from scripts/voice_browser_check.py. Everything (WAV, PDFs, screenshots, logs)
is written under --out; nothing in the repo is touched. Exit status 0 only when every step passed.
"""
from __future__ import annotations

import argparse
import io
import math
import struct
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from voice_browser_check import BOX, CHAT, SEND, Check, Page, Server, free_port, launch  # noqa: E402

TRANSCRIPT = "I moved to Lusail and want to update my National Address"   # "just moved ... need to" also matches the settle-in scenario
NA = "svc.request-to-add-or-update-national-address-for-individuals"
QID_LINES = ["STATE OF QATAR - RESIDENCY PERMIT (QID)", "Name: Test Person", "ID No: 28912345678",
             "Nationality: Testland", "Date of Birth: 01/01/1990", "Expiry Date: 30/09/2027", "Occupation: Engineer"]
BILL_LINES = ["KAHRAMAA Electricity and Water Bill", "Customer name: Test Person", "Electricity number: 123456789",
              "Building: 12", "Zone: 70", "Street: 303", "Unit: 4", "Consumption this month: 412 kWh"]
EXPECT = {"full_name": "Test Person", "qid_number": "28912345678", "mobile": "55123456", "building_number": "12",
          "zone": "70", "street": "303", "request_type": "change", "category": "resident", "work_status": "student"}


# ------------------------------------------------------------------------------------------- synthetic inputs
def make_tone_wav(path: Path, seconds=3.0, rate=16000, freq=440.0, amp=0.3):
    frames = b"".join(struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / rate))) for i in range(int(seconds * rate)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)


def card_png(lines, size=(1000, 760)) -> bytes:
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except Exception:
        font = ImageFont.load_default()
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    y = 60
    for text in lines:
        draw.text((60, y), text, fill="black", font=font)
        y += 90
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def write_scanned_pdf(path: Path, lines):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=card_png(lines))      # image only: no text layer, so OCR must run
    doc.save(str(path))
    doc.close()
    import pypdf
    assert not (pypdf.PdfReader(str(path)).pages[0].extract_text() or "").strip(), "scanned PDF must have no text layer"


# ------------------------------------------------------------------------------------------- browser helpers
class Flow:
    def __init__(self, p: Page, server: Server, check: Check, out: Path):
        self.p, self.server, self.check, self.out = p, server, check, out
        self.page = p.page

    def bot_count(self):
        """Snapshot of the assistant side: (rows, last row text). Gradio groups consecutive assistant turns in
        one ``.message-row``, so a reply that follows another assistant turn changes the text, not the count."""
        bots = self.p.messages()["bot"]
        return (len(bots), bots[-1] if bots else "")

    def wait_bot(self, before, timeout=60) -> str:
        deadline = time.time() + timeout
        while time.time() < deadline:
            now = self.bot_count()
            if now != before and now[1].strip():
                time.sleep(0.5)                               # let the rendered row settle
                return self.bot_count()[1]
            time.sleep(0.25)
        return ""

    def say(self, text: str, label: str, expect: str) -> str:
        before = self.bot_count()
        box = self.page.locator(BOX)
        box.fill(text)
        self.page.locator(SEND).click()
        reply = self.wait_bot(before)
        self.check.step(f"{label}: assistant asks/says {expect!r}", expect.lower() in reply.lower(), f"reply={reply[:120]!r}")
        return reply

    def quick_replies(self) -> list[str]:
        btns = self.page.locator(".quick-reply:visible")
        return [btns.nth(i).inner_text().strip() for i in range(btns.count())]

    def tap(self, label: str, step: str, expect: str) -> str:
        before = self.bot_count()
        labels = self.quick_replies()
        self.check.step(f"{step}: quick reply {label!r} offered", label in labels, f"buttons={labels}")
        if label not in labels:
            return ""
        self.page.locator(".quick-reply:visible", has_text=label).first.click()
        reply = self.wait_bot(before)
        self.check.step(f"{step}: assistant asks {expect!r} after tap", expect.lower() in reply.lower(), f"reply={reply[:120]!r}")
        return reply

    def open_tab(self, name: str):
        self.page.locator("#side-tabs button[role=tab]", has_text=name).first.click()
        time.sleep(0.5)

    def composer_thumbs(self) -> int:
        return self.page.locator("#message-input .thumbnails .thumbnail-item, #message-input .thumbnail-item, #message-input .file-preview").count()

    def attach_to_composer(self, pdf: Path, label: str) -> bool:
        """Click the composer's upload button and answer the file chooser, as a user would. (Setting the hidden
        ``input[type=file]`` directly works once, but after a send the input still holds the old FileList and
        re-setting the SAME file fires no change event, so no thumbnail appears: a harness artefact, not an app bug.)"""
        inp = self.page.locator("#message-input input[type=file]")
        if inp.count() == 0:
            self.check.step(f"{label}: composer has a file input", False, "no input[type=file] under #message-input")
            return False
        with self.page.expect_file_chooser(timeout=10000) as chooser:
            self.page.locator("#message-input button[data-testid=upload-button]").click()
        chooser.value.set_files(str(pdf))
        deadline = time.time() + 30
        while time.time() < deadline and self.composer_thumbs() == 0:
            time.sleep(0.2)
        n = self.composer_thumbs()
        if n == 0:
            (self.out / f"debug_{label.replace('+', '_').split()[0]}_composer.html").write_text(self.page.locator("#message-input").inner_html(), encoding="utf-8")
        self.check.step(f"{label}: attachment thumbnail shown in composer", n > 0,
                        f"thumbnails={n} file_inputs={inp.count()}")
        return n > 0

    def review(self):
        """Gradio renders the Group's elem_id on two nodes; the visible one is the real box."""
        return self.page.locator("#review-box:visible").first

    def review_rows(self) -> list[list[str]]:
        """Gradio 6's dataframe is virtualised: rows are ``[role=row]`` divs of ``[role=gridcell]`` cells."""
        rows = self.review().locator("#review-table .virtual-body [role=row]")
        out = []
        for i in range(rows.count()):
            cells = rows.nth(i).locator("[role=gridcell]")
            out.append([cells.nth(j).inner_text().strip() for j in range(cells.count())])
        return [r for r in out if any(r)]

    def wait_review(self, label: str, timeout=120) -> list[list[str]]:
        self.open_tab("Documents")
        deadline = time.time() + timeout
        while time.time() < deadline and self.page.locator("#review-box:visible").count() == 0:
            time.sleep(0.3)
        if self.page.locator("#review-box:visible").count() == 0:
            self.check.step(f"{label}: review box appears", False, "timeout waiting for a visible #review-box")
            (self.out / f"debug_{label.split()[0]}_docs_tab.html").write_text(self.page.locator("#plan-panel").inner_html(), encoding="utf-8")
            return []
        rows = []
        deadline = time.time() + 20
        while time.time() < deadline:
            rows = self.review_rows()
            if rows and all(len(r) >= 2 for r in rows):
                break
            time.sleep(0.3)
        title = self.review().inner_text().strip().splitlines()[0] if rows else ""
        if not rows:
            (self.out / f"debug_{label.split()[0]}_review.html").write_text(self.review().inner_html(), encoding="utf-8")
        self.check.step(f"{label}: review box appears with extracted values", bool(rows), f"title={title[:60]!r} rows={[(r[0], r[1]) for r in rows]}")
        return rows

    def confirm(self, label: str, expect: str) -> str:
        before = self.bot_count()
        self.page.locator("#review-box button", has_text="Confirm these details").click()
        reply = self.wait_bot(before)
        hidden = not self.review().is_visible()
        self.check.step(f"{label}: confirmed -> assistant continues with {expect!r}", expect.lower() in reply.lower(), f"reply={reply[:140]!r} review_hidden={hidden}")
        return reply


# ------------------------------------------------------------------------------------------- the journey
def run(ns, out: Path) -> Check:
    from playwright.sync_api import sync_playwright

    check = Check()
    clip = out / "tone_16k.wav"
    make_tone_wav(clip)
    qid_pdf, bill_pdf = out / "synthetic_qid_scan.pdf", out / "synthetic_kahramaa_scan.pdf"
    write_scanned_pdf(qid_pdf, QID_LINES)
    write_scanned_pdf(bill_pdf, BILL_LINES)
    print(f"inputs: {clip} {qid_pdf} {bill_pdf}")

    server = Server(free_port(ns.port), True, out)
    url = server.start()
    print(f"server: {url}")
    try:
        with sync_playwright() as pw:
            browser, context = launch(pw, ns.channel, clip, ns.viewport, ns.headed)
            context.set_default_timeout(30000)
            page = context.new_page()
            page.goto(url, wait_until="load")
            page.locator("#dictation-mic").wait_for(state="attached", timeout=60000)
            p = Page(page, out, "e2e")
            f = Flow(p, server, check, out)
            check.step("page loads with #dictation-mic and #message-input", page.locator("#dictation-mic .record-button").is_visible(timeout=20000)
                       and page.locator(BOX).is_visible())
            time.sleep(2.0)
            check.step("idle status mentions the microphone", "microphone" in p.status_text().lower(), p.status_text()[:80])
            p.shot("loaded")

            # ---- 1. voice: dictate the opening sentence, edit, send ----------------------------------------
            server.set_mock(TRANSCRIPT)
            users_before = len(p.messages()["user"])
            p.record(4.0, check, "voice")
            text, status = p.wait_transcript(check, "voice")
            check.step("voice: composer textarea equals the mock transcript", text.strip() == TRANSCRIPT, f"box={text!r}")
            check.step("voice: status is the green 'Transcribed' line", "Transcribed" in status, status[:80])
            check.step("voice: NOT auto-sent", len(p.messages()["user"]) == users_before)
            check.step("voice: mic cleared (record button back)", p.mic_idle())
            calls = [e for e in server.events() if e["event"] == "call"]
            check.step("voice: provider received 16 kHz mono 16-bit WAV", bool(calls) and calls[-1]["wav"].get("rate") == 16000
                       and calls[-1]["wav"].get("channels") == 1, str(calls[-1] if calls else None)[:160])
            p.shot("transcribed")
            box = page.locator(BOX)
            box.click()
            box.press("End")
            box.type(" please")
            check.step("voice: user edit appended to transcript", p.box_text().endswith("please"), p.box_text()[-50:])
            msgs = p.send(check, "voice", TRANSCRIPT)
            reply = msgs["bot"][-1] if msgs["bot"] else ""
            check.step("voice: reply starts the National Address form (asks new registration or change)",
                       "new address registration or a change" in reply, reply[:140])
            check.step("voice: composer cleared after send", p.box_text().strip() == "", repr(p.box_text()[:40]))

            # ---- 2. document journey ----------------------------------------------------------------------
            f.tap("Change of address", "journey", "citizen")
            f.say("resident", "journey", "full name")
            p.shot("before_upload")
            # QID card: synthetic scanned PDF through the composer attachment (the merged path)
            used_path = "composer"
            attached = f.attach_to_composer(qid_pdf, "qid upload")
            rows = []
            if attached:
                p.shot("qid_attached")
                before = f.bot_count()
                page.locator(SEND).click()
                reply = f.wait_bot(before, timeout=180)
                check.step("qid upload: assistant says it read the attachment", bool(reply), reply[:160])
                rows = f.wait_review("qid upload (composer)")
            if not rows:
                used_path = "#doc-upload (fallback)"
                print("composer attachment path did not produce a review box; falling back to #doc-upload")
                f.open_tab("Documents")
                page.locator("#doc-upload input[type=file]").first.set_input_files(str(qid_pdf))
                rows = f.wait_review("qid upload (#doc-upload fallback)")
            check.step(f"qid upload: used {used_path}", True, used_path)
            by = {r[0]: r for r in rows}
            check.step("qid upload: OCR extracted full name 'Test Person'", by.get("Full name", [""] * 2)[1] == "Test Person", str(by.get("Full name")))
            check.step("qid upload: OCR extracted QID 28912345678", by.get("QID number", [""] * 2)[1] == "28912345678", str(by.get("QID number")))
            check.step("qid upload: review box says the document was read by OCR", "ocr" in f.review().inner_text().lower()
                       or "ocr" in (p.messages()["bot"][-1] if p.messages()["bot"] else "").lower(), (p.messages()["bot"][-1] if p.messages()["bot"] else "")[:160])
            p.shot("qid_review")
            f.confirm("qid confirm", "mobile")
            p.shot("qid_confirmed")
            f.say("abc", "mobile invalid", "doesn't look right")
            f.say("55123456", "mobile", "building")
            f.say("12", "building", "zone")
            f.say("69", "zone", "street")
            f.say("303", "street", "work")
            # Kahramaa bill via the side-tab uploader (second path): the real OCR disagrees on the zone
            f.open_tab("Documents")
            page.locator("#doc-upload input[type=file]").first.set_input_files(str(bill_pdf))
            rows = f.wait_review("bill upload (#doc-upload)")
            by = {r[0]: r for r in rows}
            check.step("bill upload: OCR extracted electricity number, building 12, zone 70, street 303",
                       by.get("Electricity number", [""] * 2)[1] == "123456789" and by.get("Building number", [""] * 2)[1] == "12"
                       and by.get("Zone", [""] * 2)[1] == "70" and by.get("Street", [""] * 2)[1] == "303",
                       str({k: v[1] for k, v in by.items()}))
            p.shot("bill_review")
            reply = f.confirm("bill confirm", "you said 69")
            check.step("bill confirm: conflict message offers the bill's zone 70", "70" in reply, reply[:160])
            f.say("70", "zone resolve", "work")
            reply = f.say("Student", "work status", "Generate official PDF")
            p.shot("checkpoint")

            # ---- generate + download -----------------------------------------------------------------------
            f.open_tab("Form")
            gen = page.locator("#generate-button")
            check.step("form: 'Generate official PDF' button visible", gen.is_visible(timeout=10000))
            before = f.bot_count()
            gen.click()
            reply = f.wait_bot(before, timeout=120)
            check.step("form: assistant says the official form is ready", "official form is ready" in reply, reply[:160])
            preview = page.locator("#form-previews img")
            try:
                preview.first.wait_for(state="visible", timeout=60000)
                ok = True
            except Exception:
                ok = False
            check.step("form: gallery preview image appears in #form-previews", ok, f"images={preview.count()}")
            p.shot("form_generated")
            dl = page.locator("#form-download")
            check.step("form: download button visible", dl.is_visible(timeout=10000))
            pdf_path = out / "downloaded_national_address.pdf"
            try:
                with page.expect_download(timeout=30000) as dl_info:
                    dl.click()
                download = dl_info.value
                download.save_as(str(pdf_path))
                check.step("form: PDF downloaded via #form-download", pdf_path.exists() and pdf_path.stat().st_size > 1000,
                           f"{download.suggested_filename} -> {pdf_path} ({pdf_path.stat().st_size if pdf_path.exists() else 0} bytes)")
            except Exception as exc:
                check.step("form: PDF downloaded via #form-download", False, f"{type(exc).__name__}: {exc}"[:200])
            if pdf_path.exists():
                validate_pdf(pdf_path, out, check)

            # ---- 4. second take appends; attachment survives dictation; typed message ------------------------
            box.fill("Also:")
            server.set_mock(TRANSCRIPT)
            p.record(4.0, check, "take 2")
            text2, _ = p.wait_transcript(check, "take 2")
            check.step("take 2: second dictation APPENDS after existing text", text2 == f"Also: {TRANSCRIPT}", f"box={text2!r}")
            p.shot("second_take")
            box.fill("")
            # attach first, then dictate: the attachment must survive the transcribe callback
            attached = f.attach_to_composer(qid_pdf, "attach+dictate")
            server.set_mock("here is my QID card")
            p.record(4.0, check, "attach+dictate")
            text3, status3 = p.wait_transcript(check, "attach+dictate")
            thumbs = f.composer_thumbs()
            check.step("attach+dictate: transcript landed in the composer", text3.strip() == "here is my QID card", f"box={text3!r}")
            check.step("attach+dictate: attachment thumbnail still present after transcription", attached and thumbs > 0, f"thumbnails={thumbs}")
            p.shot("attach_after_dictation")
            # send it: the attachment and the text both reach the server (file is re-read, text is a chat turn)
            before = f.bot_count()
            users_before = len(p.messages()["user"])
            page.locator(SEND).click()
            f.wait_bot(before, timeout=180)
            msgs = p.messages()
            check.step("attach+dictate: sending delivered text + attachment (user turns added)", len(msgs["user"]) >= users_before + 1
                       and any("here is my QID card" in u for u in msgs["user"]), f"user turns={len(msgs['user'])}")
            if f.review().is_visible():
                page.locator("#review-box button", has_text="Discard this document").click()
                time.sleep(1.0)
            # plain typed message
            box.fill("I need to renew my QID")
            p.send(check, "typed", "I need to renew my QID")
            p.shot("final")
            browser.close()
    finally:
        server.stop()
    return check


def validate_pdf(pdf_path: Path, out: Path, check: Check):
    import pymupdf
    import pypdf
    import pdf_forms

    reader = pypdf.PdfReader(str(pdf_path))
    fields = reader.get_fields() or {}
    check.step("pdf: opens with pypdf and has pages", len(reader.pages) >= 1, f"pages={len(reader.pages)} form_fields={len(fields)}")
    filled = {k: v.get("/V") for k, v in fields.items() if v.get("/V") not in (None, "", "/Off")}
    check.step("pdf: form fields carry values", len(filled) > 5, f"filled={len(filled)}")
    template = pdf_forms.template_for_service(NA)
    back = pdf_forms.values_from_pdf(template, pdf_path)
    mismatch = {k: (back.get(k), v) for k, v in EXPECT.items() if back.get(k) != v}
    check.step("pdf: confirmed values read back from the form fields", not mismatch,
               f"back={ {k: back.get(k) for k in EXPECT} } mismatch={mismatch}")
    raw = pdf_forms.read_back(pdf_path)
    check.step("pdf: date-signed boxes left blank for the applicant", (raw.get("39"), raw.get("40"), raw.get("41")) == ("", "", ""),
               str((raw.get("39"), raw.get("40"), raw.get("41"))))
    check.step("pdf: electricity number 123456789 present in a field", "123456789" in "".join(str(v) for v in raw.values()) or back.get("electricity_number") == "123456789",
               f"electricity_number={back.get('electricity_number')!r}")
    # render page 1 (widgets drawn) for a visual alignment check
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    pix = page.get_pixmap(dpi=110)
    png = out / "downloaded_page1.png"
    pix.save(str(png))
    # geometry: every filled text widget's value must fit inside its rectangle (font size vs box)
    overflow = []
    for w in page.widgets():
        if w.field_type == pymupdf.PDF_WIDGET_TYPE_TEXT and w.field_value:
            width = pymupdf.get_text_length(str(w.field_value), fontname="helv", fontsize=w.text_fontsize or 10)
            if width > w.rect.width + 1 or (w.text_fontsize or 10) > w.rect.height + 1:
                overflow.append((w.field_name, str(w.field_value)[:12], round(w.rect.width, 1), round(width, 1)))
    doc.close()
    check.step("pdf: page 1 rendered to PNG and no filled text widget overflows its box", png.exists() and not overflow,
               f"{png} overflow={overflow[:5]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory for WAV/PDF inputs, screenshots, server log and the downloaded PDF")
    ap.add_argument("--port", type=int, default=7863)
    ap.add_argument("--channel", default="chrome", help="chrome | msedge | chromium (chromium needs `playwright install`)")
    ap.add_argument("--viewport", default="1280x900")
    ap.add_argument("--headed", action="store_true")
    ns = ap.parse_args()
    out = Path(ns.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"out: {out}\nmode: MOCK speech provider (UI/audio plumbing only), REAL local OCR")
    check = run(ns, out)
    print("\n== SUMMARY ==")
    for name, ok, detail in check.results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"{len(check.results) - len(check.failed)}/{len(check.results)} passed; server log: {out / 'server.log'}")
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
