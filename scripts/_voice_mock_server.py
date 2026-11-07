"""Launch the Tayseer app with a FAKE speech provider (dev tool for scripts/voice_browser_check.py --mock).

Nothing here is proof of real inference. It exists so the browser recording -> upload -> validation ->
resampling -> provider-request path can be exercised without an HF_TOKEN:

* ``HF_TOKEN`` is set to a dummy value so the microphone is shown (``voice.is_configured()`` is True), while
  the LLM client is built BEFORE that so Qwen stays "not configured" and the chat uses its offline rules
  (no network call with a fake token).
* ``voice.hf_provider_call`` is replaced by a function that records what it received (content type, byte
  length, and whether the bytes parse as 16 kHz mono 16-bit WAV) and returns the text from the control file.
* ``voice.inspect_audio`` is wrapped to record the uploaded file's sample rate / channels / duration / path
  before any normalisation, so the harness can confirm what the browser actually sent.

Environment:

    VOICE_MOCK_CONTROL  JSON file read on every call: {"text": "...", "fail": null | "timeout" | "unavailable"}
    VOICE_MOCK_LOG      JSONL file appended to on every inspect/call event (no audio or text is written)
    QATARONE_PORT       port to serve on (default 7862)

Only metadata is logged. The transcript text is whatever the control file says, never audio content.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QATARONE_ENV_FILE", "off")
os.environ.setdefault("QATARONE_SKIP_HEALTH", "1")
os.environ.setdefault("QATARONE_WEB_RAG", "0")
os.environ.setdefault("QATARONE_AI_REPLIES", "0")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.pop("HF_TOKEN", None)

import llm  # noqa: E402  (built without a token: the chat falls back to its offline rules)

llm.set_client(llm.QwenClient())
assert not llm.get_client().configured

os.environ["HF_TOKEN"] = "hf_fake_token_for_browser_check"
import voice  # noqa: E402

CONTROL = os.environ["VOICE_MOCK_CONTROL"]
LOG = os.environ["VOICE_MOCK_LOG"]


def _record(event: dict) -> None:
    event["t"] = time.time()
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")


def _control() -> dict:
    try:
        return json.loads(Path(CONTROL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"text": "mock transcript", "fail": None}


_real_inspect = voice.inspect_audio


def inspect_audio(path):
    info = _real_inspect(path)
    _record({"event": "upload", "path": str(info.path), "format": info.format, "size": info.size_bytes,
             "rate": info.sample_rate, "channels": info.channels, "width": info.sample_width,
             "seconds": info.seconds})
    return info


def fake_provider_call(client, audio: bytes, content_type: str, model: str) -> dict:
    parsed = {}
    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            parsed = {"rate": wav.getframerate(), "channels": wav.getnchannels(), "width": wav.getsampwidth(),
                      "seconds": wav.getnframes() / float(wav.getframerate())}
    except Exception as exc:  # the harness decides whether this is a failure
        parsed = {"error": type(exc).__name__}
    ctl = _control()
    _record({"event": "call", "content_type": content_type, "bytes": len(audio), "model": model,
             "wav": parsed, "fail": ctl.get("fail")})
    if ctl.get("fail") == "timeout":
        raise TimeoutError("mock: request timed out")
    if ctl.get("fail") == "unavailable":
        raise RuntimeError("mock: service unavailable")
    return {"text": ctl.get("text", ""), "language": None}


voice.inspect_audio = inspect_audio
voice.hf_provider_call = fake_provider_call
assert voice.is_configured()

import gradio as gr  # noqa: E402
import app  # noqa: E402
import documents  # noqa: E402
import voice_ui  # noqa: E402

if __name__ == "__main__":
    app.demo.launch(css=app.CUSTOM_CSS + voice_ui.CSS, theme=app.THEME, footer_links=[], js=app.ENTER_TO_SEND,
                    max_file_size=documents.MAX_BYTES, server_name="127.0.0.1",
                    server_port=int(os.environ.get("QATARONE_PORT", "7862")), show_error=True, inbrowser=False,
                    head="<style>.gradio-container > .main { padding: 0 !important; }</style>")
