"""End-to-end browser check for voice dictation: a real Chromium records a WAV through a fake microphone.

    # Without an HF_TOKEN: fake provider, proves browser -> upload -> validation -> resample -> request path
    python scripts/voice_browser_check.py --mock --clip clips/english.wav --text "I just moved to Lusail..."

    # Real inference (HF_TOKEN in the environment; the transcript must contain --text, case-insensitive)
    python scripts/voice_browser_check.py --clip clips/english.wav --text "Lusail"

    Options: --port 7862  --channel chrome|msedge|chromium  --viewport 1280x900 (or 390x844)
             --shots DIR  (screenshots; defaults to a temp dir, never the repo)
             --scenarios english,arabic,mixed,typed,short,silent,timeout,cleanup   (mock only beyond english/typed)
             --headed     (watch the browser)

Chromium's ``--use-file-for-fake-audio-capture`` loops a PCM WAV as the microphone, so the clip must be
plain 16-bit PCM WAV. ``--mock`` starts ``scripts/_voice_mock_server.py`` (fake HF token, fake Whisper that
returns scripted text and records what it was sent). A mock run is NOT evidence that real transcription
works; it shows the UI and audio plumbing do. Arabic/mixed scenarios in mock mode only prove the text path:
the audio is still the English clip.

Exit status 0 when every step passed; the summary lists each step as PASS/FAIL.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _stream in (sys.stdout, sys.stderr):                 # Arabic in the summary on a cp1252 Windows console
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
PY = sys.executable
ARABIC = "أنا انتقلت إلى لوسيل وأبي أغير عنواني الوطني."
MIXED = "أبي أجدد الـ QID وأشوف إجراءات الـ driving license."

MIC = "#dictation-mic"
RECORD = f"{MIC} .record-button"
STOP = f"{MIC} .stop-button"
STATUS = "#dictation-status"
BOX = "#message-input textarea"
SEND = "#send-button"
CHAT = "#conversation"


class Check:
    def __init__(self):
        self.results: list[tuple[str, bool, str]] = []

    def step(self, name: str, ok: bool, detail: str = ""):
        self.results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)
        return ok

    @property
    def failed(self):
        return [r for r in self.results if not r[1]]


# ----------------------------------------------------------------------------------------------- server
def free_port(preferred: int) -> int:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


class Server:
    def __init__(self, port: int, mock: bool, work: Path):
        self.port, self.mock, self.work = port, mock, work
        self.control = work / "mock_control.json"
        self.log = work / "mock_calls.jsonl"
        self.temp_dir = work / "gradio_tmp"
        self.temp_dir.mkdir(exist_ok=True)
        self.proc: subprocess.Popen | None = None
        self.stdout = open(work / "server.log", "w", encoding="utf-8")

    def start(self):
        env = dict(os.environ)
        env.update({"QATARONE_ENV_FILE": "off", "QATARONE_SKIP_HEALTH": "1", "QATARONE_WEB_RAG": "0",
                    "GRADIO_TEMP_DIR": str(self.temp_dir), "GRADIO_ANALYTICS_ENABLED": "False",
                    "GRADIO_SERVER_PORT": str(self.port), "GRADIO_SERVER_NAME": "127.0.0.1",
                    "QATARONE_PORT": str(self.port), "QATARONE_DB": str(self.work / "journeys.db"),
                    "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        if self.mock:
            env["VOICE_MOCK_CONTROL"] = str(self.control)
            env["VOICE_MOCK_LOG"] = str(self.log)
            self.set_mock("mock transcript")
            cmd = [PY, str(ROOT / "scripts" / "_voice_mock_server.py")]
        else:
            if not env.get("HF_TOKEN"):
                sys.exit("HF_TOKEN is not set; use --mock or export a token for a real run.")
            cmd = [PY, str(ROOT / "app.py")]
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=self.stdout, stderr=subprocess.STDOUT)
        deadline = time.time() + 120
        url = f"http://127.0.0.1:{self.port}/"
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"server exited early; see {self.work / 'server.log'}")
            try:
                urllib.request.urlopen(url, timeout=2).read(200)
                return url
            except Exception:
                time.sleep(0.5)
        raise SystemExit("server did not start in time")

    def set_mock(self, text: str, fail: str | None = None):
        self.control.write_text(json.dumps({"text": text, "fail": fail}, ensure_ascii=False), encoding="utf-8")

    def events(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()                    # only the PID we started
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.stdout.close()


# ----------------------------------------------------------------------------------------------- browser
def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        if w.getcomptype() != "NONE":
            raise SystemExit(f"{path} is not PCM WAV; Chromium's fake capture needs plain PCM")
        return w.getnframes() / float(w.getframerate())


def make_silent_wav(path: Path, seconds: float = 3.0, rate: int = 44100):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))


def launch(pw, channel: str, fake_audio: Path, viewport: str, headed: bool):
    width, height = (int(x) for x in viewport.lower().split("x"))
    args = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={fake_audio}", "--allow-file-access", "--autoplay-policy=no-user-gesture-required"]
    kwargs = {"headless": not headed, "args": args}
    if channel != "chromium":
        kwargs["channel"] = channel
    browser = pw.chromium.launch(**kwargs)
    context = browser.new_context(permissions=["microphone"], viewport={"width": width, "height": height},
                                  locale="en-US")
    return browser, context


class Page:
    """Thin helpers over a Playwright page for the Tayseer composer."""

    def __init__(self, page, shots: Path, tag: str):
        self.page, self.shots, self.tag, self.n = page, shots, tag, 0

    def shot(self, name: str):
        self.n += 1
        path = self.shots / f"{self.tag}_{self.n:02d}_{name}.png"
        self.page.screenshot(path=str(path), full_page=False)
        return path

    def mic_idle(self) -> bool:
        """Record button back and no visible stop button (Gradio keeps hidden nodes around, so check visibility)."""
        try:
            self.page.locator(RECORD).wait_for(state="visible", timeout=5000)
        except Exception:
            return False
        return not self.page.locator(STOP).is_visible()

    OBSERVE = """() => {
        if (window.__voiceStatusChanges !== undefined) return;
        window.__voiceStatusChanges = 0; window.__voiceSawBusy = false;
        const node = document.querySelector('#dictation-status');
        new MutationObserver(() => {
            window.__voiceStatusChanges++;
            if (/Transcribing/.test(node.innerText) && !/Transcribed/.test(node.innerText)) window.__voiceSawBusy = true;
        }).observe(node, {childList: true, subtree: true, characterData: true});
    }"""

    def observe(self):
        self.page.evaluate(self.OBSERVE)

    def status_changes(self) -> int:
        return int(self.page.evaluate("() => window.__voiceStatusChanges || 0"))

    def status_text(self) -> str:
        return self.page.locator(STATUS).inner_text().strip()

    def box_text(self) -> str:
        return self.page.locator(BOX).input_value()

    def messages(self) -> dict:
        rows = self.page.locator(f"{CHAT} .message-row")
        users, bots = [], []
        for i in range(rows.count()):
            row = rows.nth(i)
            cls = row.get_attribute("class") or ""
            text = row.inner_text().strip()
            (users if "user" in cls else bots).append(text)
        return {"user": users, "bot": bots}

    def record(self, seconds: float, check: Check, label: str):
        rec = self.page.locator(RECORD)
        rec.wait_for(state="visible", timeout=20000)
        self.observe()
        self.page.evaluate("() => { window.__voiceSawBusy = false; }")
        self.changes_before = self.status_changes()
        rec.click()
        stop = self.page.locator(STOP)
        try:
            stop.wait_for(state="visible", timeout=10000)
            indicator = True
        except Exception:
            indicator = False
        check.step(f"{label}: recording indicator (stop button) visible", indicator)
        time.sleep(seconds / 2)
        self.shot("recording")                            # mid-clip so the live waveform has had time to draw
        time.sleep(seconds / 2)
        stop.click()

    def wait_transcript(self, check: Check, label: str, timeout_s: float = 60) -> tuple[str, str]:
        deadline = time.time() + timeout_s
        status = ""
        while time.time() < deadline:                     # a NEW status after this take, not the previous one
            status = self.status_text()
            saw_busy = bool(self.page.evaluate("() => window.__voiceSawBusy"))
            settled = "Transcribed" in status or "Voice input" in status
            # The callback always yields "Transcribing…" first, so only a status that follows it counts;
            # Gradio's transient "queue: n/n" overlay mutates the node without replacing the old text.
            if saw_busy and "Transcribing…" not in status and settled and "queue:" not in status:
                break
            time.sleep(0.1)
        saw_busy = bool(self.page.evaluate("() => window.__voiceSawBusy"))
        check.step(f"{label}: status showed 'Transcribing…' then settled", saw_busy and self.status_changes() > self.changes_before,
                   f"final status: {status[:90]!r}")
        time.sleep(0.4)                                   # let the textbox update land
        return self.box_text(), status

    def send(self, check: Check, label: str, expect_user: str):
        before = len(self.messages()["user"])
        self.page.locator(SEND).click()
        deadline = time.time() + 60
        msgs = self.messages()
        while time.time() < deadline:
            msgs = self.messages()
            if len(msgs["user"]) > before and len(msgs["bot"]) >= len(msgs["user"]):
                break
            time.sleep(0.25)
        user_ok = len(msgs["user"]) > before and expect_user.strip() in msgs["user"][-1]
        bot_ok = len(msgs["bot"]) >= len(msgs["user"]) and bool(msgs["bot"][-1].strip())
        check.step(f"{label}: chat shows the sent user message", user_ok, f"last user: {msgs['user'][-1][:80] if msgs['user'] else None!r}")
        check.step(f"{label}: assistant replied", bot_ok, f"reply chars={len(msgs['bot'][-1]) if msgs['bot'] else 0}")
        self.shot("after_send")
        return msgs


# ----------------------------------------------------------------------------------------------- scenarios
def dictation_flow(p: Page, server: Server, check: Check, label: str, expected: str, clip_seconds: float,
                   mock: bool, append_text: str = " please"):
    """The ten-step checklist: record, transcribe, edit, send, second take, typed message."""
    users_before = len(p.messages()["user"])
    if mock:
        server.set_mock(expected)
    calls_before = len([e for e in server.events() if e["event"] == "call"])
    p.shot("idle")
    p.record(clip_seconds + 1.0, check, label)
    text, status = p.wait_transcript(check, label)
    if mock:
        check.step(f"{label}: textbox equals mock transcript", text.strip() == expected, f"box={text!r}")
    else:
        check.step(f"{label}: textbox contains expected text", expected.lower() in text.lower(), f"box={text!r}")
    check.step(f"{label}: status is the green 'Transcribed' line", "Transcribed" in status, status[:80])
    check.step(f"{label}: NOT auto-submitted", len(p.messages()["user"]) == users_before)
    check.step(f"{label}: mic cleared (record button back, no stop button)", p.mic_idle())
    p.shot("transcribed")
    if mock:
        calls = [e for e in server.events() if e["event"] == "call"][calls_before:]
        uploads = [e for e in server.events() if e["event"] == "upload"]
        up = uploads[-1] if uploads else {}
        ok = len(calls) == 1 and calls[0]["content_type"] == "audio/wav" and calls[0]["wav"].get("rate") == 16000 \
            and calls[0]["wav"].get("channels") == 1 and calls[0]["wav"].get("width") == 2
        check.step(f"{label}: provider received 16 kHz mono 16-bit WAV",
                   ok, f"calls={len(calls)} {calls[0] if calls else ''}")
        check.step(f"{label}: browser uploaded a 16 kHz WAV (RECORD_RATE)", up.get("rate") == 16000 and up.get("format") == "wav",
                   f"upload rate={up.get('rate')} ch={up.get('channels')} sec={up.get('seconds')} size={up.get('size')}")
    # edit then send
    box = p.page.locator(BOX)
    box.click()
    box.press("End")
    box.type(append_text)
    edited = p.box_text()
    check.step(f"{label}: edit appended in textbox", edited.endswith(append_text.strip()), edited[-40:])
    p.send(check, label, expected if mock else "")
    check.step(f"{label}: textbox cleared after send", p.box_text().strip() == "", repr(p.box_text()[:40]))
    # second take appends to what is in the box
    box.fill("Also:")
    if mock:
        server.set_mock(expected)
    p.record(clip_seconds + 1.0, check, f"{label} take 2")
    text2, status2 = p.wait_transcript(check, f"{label} take 2")
    want2 = f"Also: {expected}" if mock else "Also: "
    check.step(f"{label} take 2: second take appended after existing text", text2.startswith(want2) and len(text2) > len("Also: "),
               f"box={text2!r}")
    p.shot("second_take")
    box.fill("")
    return text


def typed_flow(p: Page, check: Check):
    box = p.page.locator(BOX)
    box.fill("I need to renew my QID")
    p.send(check, "typed", "I need to renew my QID")


def short_flow(p: Page, server: Server, check: Check):
    server.set_mock("should not be used")
    before_calls = len([e for e in server.events() if e["event"] == "call"])
    p.page.locator(BOX).fill("keep me")
    p.record(0.2, check, "short")
    text, status = p.wait_transcript(check, "short", timeout_s=30)
    uploads = [e for e in server.events() if e["event"] == "upload"]
    sec = uploads[-1].get("seconds") if uploads else None
    friendly = "too short" in status.lower() or "didn't catch" in status.lower()
    check.step("short: friendly too-short / didn't-catch status", friendly, f"status={status[:100]!r} upload_seconds={sec}")
    check.step("short: textbox unchanged", text == "keep me", repr(text))
    check.step("short: provider not called", len([e for e in server.events() if e["event"] == "call"]) == before_calls)
    check.step("short: mic cleared for retry", p.mic_idle())
    p.shot("short")
    p.page.locator(BOX).fill("")


def silent_flow(p: Page, server: Server, check: Check):
    server.set_mock("should not be used")
    before_calls = len([e for e in server.events() if e["event"] == "call"])
    p.page.locator(BOX).fill("keep me")
    p.record(2.5, check, "silent")
    text, status = p.wait_transcript(check, "silent", timeout_s=30)
    check.step("silent: 'didn't catch anything' status", "didn't catch" in status.lower(), f"status={status[:100]!r}")
    check.step("silent: textbox unchanged", text == "keep me", repr(text))
    check.step("silent: provider NOT called", len([e for e in server.events() if e["event"] == "call"]) == before_calls)
    check.step("silent: mic cleared for retry", p.mic_idle())
    p.shot("silent")
    p.page.locator(BOX).fill("")


def timeout_flow(p: Page, server: Server, check: Check, clip_seconds: float):
    server.set_mock("never shown", fail="timeout")
    before_calls = len([e for e in server.events() if e["event"] == "call"])
    p.page.locator(BOX).fill("keep me")
    p.record(clip_seconds + 1.0, check, "timeout")
    text, status = p.wait_transcript(check, "timeout", timeout_s=60)
    calls = len([e for e in server.events() if e["event"] == "call"]) - before_calls
    check.step("timeout: error status with retry hint", "took too long" in status.lower() and "try again" in status.lower(),
               f"status={status[:120]!r}")
    check.step("timeout: textbox unchanged", text == "keep me", repr(text))
    check.step("timeout: provider retried once (2 calls)", calls == 2, f"calls={calls}")
    check.step("timeout: mic cleared for retry", p.mic_idle())
    p.shot("timeout")
    server.set_mock("mock transcript")
    p.page.locator(BOX).fill("")


def cleanup_check(server: Server, check: Check):
    uploads = [e["path"] for e in server.events() if e["event"] == "upload"]
    remaining = [u for u in uploads if Path(u).exists()]
    check.step("cleanup: every uploaded recording deleted from GRADIO_TEMP_DIR", bool(uploads) and not remaining,
               f"uploads={len(uploads)} remaining={remaining[:3]}")
    leftovers = [str(f) for f in server.temp_dir.rglob("*") if f.is_file() and f.suffix.lower() in (".wav", ".webm", ".ogg")]
    check.step("cleanup: no audio files left anywhere under GRADIO_TEMP_DIR", not leftovers, str(leftovers[:3]))


# ----------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--clip", required=True, help="PCM WAV spoken clip used as the fake microphone")
    ap.add_argument("--text", required=True, help="expected transcript (mock: returned verbatim; real: must be contained)")
    ap.add_argument("--port", type=int, default=7862)
    ap.add_argument("--channel", default="chrome", help="chrome | msedge | chromium")
    ap.add_argument("--viewport", default="1280x900")
    ap.add_argument("--shots", default=None)
    ap.add_argument("--scenarios", default="english,arabic,mixed,typed,short,silent,timeout,cleanup")
    ap.add_argument("--headed", action="store_true")
    ns = ap.parse_args()

    from playwright.sync_api import sync_playwright

    scenarios = [s.strip() for s in ns.scenarios.split(",") if s.strip()]
    work = Path(tempfile.mkdtemp(prefix="voice-browser-"))
    shots = Path(ns.shots) if ns.shots else work / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    clip = Path(ns.clip).resolve()
    clip_seconds = wav_seconds(clip)
    check = Check()
    print(f"work dir: {work}\nshots: {shots}\nclip: {clip} ({clip_seconds:.2f}s)\nmode: {'MOCK provider' if ns.mock else 'REAL inference'}")
    if ns.mock:
        print("NOTE: --mock fakes the speech provider. This run proves UI/audio plumbing, not real transcription.")

    server = Server(free_port(ns.port), ns.mock, work)
    url = server.start()
    print(f"server: {url}")
    try:
        with sync_playwright() as pw:
            browser, context = launch(pw, ns.channel, clip, ns.viewport, ns.headed)
            page = context.new_page()
            page.goto(url, wait_until="load")
            page.locator(MIC).wait_for(state="attached", timeout=60000)
            p = Page(page, shots, f"{ns.viewport}")
            check.step("page loads with #dictation-mic", page.locator(RECORD).is_visible(timeout=20000))
            time.sleep(2.0)                               # let Gradio's load event (state restore) finish first
            check.step("idle status visible", "microphone" in p.status_text().lower(), p.status_text()[:80])
            for scenario in scenarios:
                if scenario == "english":
                    dictation_flow(p, server, check, "english", ns.text, clip_seconds, ns.mock)
                elif scenario == "arabic" and ns.mock:
                    dictation_flow(p, server, check, "arabic", ARABIC, clip_seconds, True, append_text=" الآن")
                elif scenario == "mixed" and ns.mock:
                    dictation_flow(p, server, check, "mixed", MIXED, clip_seconds, True)
                elif scenario == "typed":
                    typed_flow(p, check)
                elif scenario == "short" and ns.mock:
                    short_flow(p, server, check)
                elif scenario == "timeout" and ns.mock:
                    timeout_flow(p, server, check, clip_seconds)
                elif scenario == "silent" and ns.mock:
                    silent = work / "silent.wav"
                    make_silent_wav(silent)
                    browser2, context2 = launch(pw, ns.channel, silent, ns.viewport, ns.headed)
                    page2 = context2.new_page()
                    page2.goto(url, wait_until="load")
                    page2.locator(RECORD).wait_for(state="visible", timeout=60000)
                    time.sleep(2.0)                      # let Gradio's load event (state restore) finish first
                    silent_flow(Page(page2, shots, f"{ns.viewport}_silent"), server, check)
                    browser2.close()
                elif scenario == "cleanup" and ns.mock:
                    time.sleep(1.0)
                    cleanup_check(server, check)
                else:
                    print(f"skipping scenario {scenario!r} (mock-only)")
            browser.close()
    finally:
        server.stop()
    print("\n== SUMMARY ==")
    for name, ok, detail in check.results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"{len(check.results) - len(check.failed)}/{len(check.results)} passed; server log: {work / 'server.log'}; mock log: {server.log}")
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
