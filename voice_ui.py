"""Voice dictation for the Tayseer composer: a microphone beside the message box that fills it with text.

Nothing here sends a message. The recording goes to :func:`voice.transcribe`, the text is appended to
whatever the user already typed, and the user edits and presses Send themselves. ``app.py`` only has to
create the components (:func:`make_components`), wire them (:func:`wire`) and append :data:`CSS`.

The callback is a generator so the status line can say "Transcribing…" while the provider works. It never
raises: every failure becomes a short status message and the temporary recording is always deleted.
"""
from __future__ import annotations

import logging
from html import escape

import gradio as gr

import voice

log = logging.getLogger("qatarone.voice_ui")

MIC_ID = "dictation-mic"
STATUS_ID = "dictation-status"
ROW_ID = "dictation-row"
#: The browser re-encodes the recording at this rate before upload. 16 kHz mono 16-bit is ~32 KB/s, so the
#: 90 s clip limit (~2.9 MB) stays under the app's 5 MB upload cap and the user sees voice.py's friendly
#: "too long" message instead of Gradio's generic upload error. (44.1 kHz would hit 5 MB at ~57 s.)
RECORD_RATE = 16_000

IDLE_TEXT = "Tap the microphone and speak in Arabic or English"
IDLE_TEXT_AR = "اضغط على الميكروفون وتكلّم بالعربية أو الإنجليزية"
BUSY_TEXT = "Transcribing…"
RECORDING_TEXT = "Recording… tap Stop when you are done"
RETRY_TEXT = "Tap the microphone to try again."
UNCONFIGURED_TEXT = "Voice dictation needs an HF_TOKEN · live AI is not configured"
GENERIC_ERROR = "Speech recognition failed unexpectedly. Please try again or type your message."

# Compact, maroon-palette styling. Gradio's recorder exposes plain ``record-button`` / ``stop-button`` classes
# beside its hashed Svelte classes, so the pulse while recording is pure CSS on the stop button.
CSS = """
#dictation-row { gap: 10px; align-items: center; margin: -6px 0 0; flex-wrap: nowrap; }
#dictation-mic { flex: 0 1 auto !important; min-width: 0 !important; border: none !important; background: transparent !important; box-shadow: none !important; padding: 0 !important; }
#dictation-mic .controls { padding: 0 !important; gap: 6px; }
#dictation-mic button { font-size: 11px !important; border-radius: 7px !important; min-height: 32px; }
#dictation-mic .record-button { color: #861b3e !important; border: 1px solid #e1d5ce !important; background: #fcfaf7 !important; }
#dictation-mic .record-button:hover { background: #f5eaed !important; border-color: #861b3e !important; }
#dictation-mic .record-button .dot { background: #861b3e !important; }
#dictation-mic .stop-button, #dictation-mic .stop-button-paused { color: #fff !important; background: #861b3e !important; border: 1px solid #861b3e !important; animation: dictation-pulse 1.3s ease-out infinite; }
@keyframes dictation-pulse { 0% { box-shadow: 0 0 0 0 rgba(134, 27, 62, .45); } 70% { box-shadow: 0 0 0 9px rgba(134, 27, 62, 0); } 100% { box-shadow: 0 0 0 0 rgba(134, 27, 62, 0); } }
#dictation-status { flex: 1 1 auto; min-width: 0; }
.dictation-status { display: flex; flex-direction: column; gap: 2px; font-size: 11px; line-height: 1.5; color: #89747c; }
.dictation-status > span:first-child { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.dictation-status .dictation-dot { width: 6px; height: 6px; border-radius: 50%; background: #b49359; flex: none; }
.dictation-status.busy .dictation-dot { background: #861b3e; animation: dictation-blink 1s ease-in-out infinite; }
.dictation-status.ok .dictation-dot { background: #427e5e; }
.dictation-status.ok strong { color: #427e5e; font-weight: 600; }
.dictation-status.error .dictation-dot { background: #b0463f; }
.dictation-status.error strong { color: #b0463f; font-weight: 600; }
.dictation-status [lang="ar"] { font-size: 12px; color: #9c858b; }
.dictation-caption { font-size: 10px; color: #a8969c; }
@keyframes dictation-blink { 0%, 100% { opacity: 1; } 50% { opacity: .25; } }
@media (max-width: 700px) { #dictation-row { flex-wrap: wrap; } #dictation-status { flex-basis: 100%; } }
"""


# ---------------------------------------------------------------------------------------------- status markup
def _status(kind: str, lead: str, *, strong: str | None = None, arabic: str | None = None, caption: str | None = None) -> str:
    """One status line: a coloured dot, optional bold label, text, optional Arabic line and muted caption."""
    parts = ['<span class="dictation-dot" aria-hidden="true"></span>']
    if strong:
        parts.append(f"<strong>{escape(strong)}</strong>")
    parts.append(f"<span>{escape(lead)}</span>")
    html = [f'<div class="dictation-status {kind}" role="status">', "<span>" + "".join(parts) + "</span>"]
    if arabic:
        html.append(f'<span lang="ar" dir="rtl">{escape(arabic)}</span>')
    if caption:
        html.append(f'<span class="dictation-caption">{escape(caption)}</span>')
    html.append("</div>")
    return "".join(html)


def idle_html() -> str:
    """What the user sees before recording, including the privacy disclosure."""
    return _status("idle", IDLE_TEXT, arabic=IDLE_TEXT_AR, caption=voice.disclosure())


def busy_html() -> str:
    return _status("busy", BUSY_TEXT)


def recording_html() -> str:
    return _status("busy", RECORDING_TEXT)


def ok_html(seconds: float | None) -> str:
    duration = f"Transcribed {max(1, round(seconds))} s" if seconds else "Transcribed"
    return _status("ok", "edit the text, then press Send", strong=duration + " ·", caption=voice.disclosure())


def error_html(message: str, retryable: bool = True) -> str:
    text = message.strip()
    if retryable:
        text = f"{text} {RETRY_TEXT}"
    return _status("error", text, strong="Voice input")


def unconfigured_html() -> str:
    return _status("idle", UNCONFIGURED_TEXT)


def join_text(existing: str | None, new: str) -> str:
    """Append a new take to what is already in the box; several takes build one message."""
    existing = (existing or "").rstrip()
    new = (new or "").strip()
    if not existing:
        return new
    if not new:
        return existing
    return f"{existing} {new}"


def split_message(current) -> tuple[str, list | None]:
    """``(text, files)`` for either composer value: a plain ``str`` (``gr.Textbox``) or the ``{"text", "files"}``
    dict of ``gr.MultimodalTextbox``. ``files`` is ``None`` for the plain-string case."""
    if isinstance(current, dict):
        return (current.get("text") or ""), list(current.get("files") or [])
    return (current or ""), None


def compose_message(text: str, files: list | None):
    """Rebuild the composer value in the same shape it arrived: pasted/attached files are kept alongside the text."""
    if files is None:
        return text
    return {"text": text, "files": files}


# ---------------------------------------------------------------------------------------------- callback
def transcribe(audio_path, current_message, transcriber=voice.transcribe, cleanup=voice.cleanup):
    """Generator bound to ``mic.stop_recording``. Yields ``(message, status_html, mic_value)``.

    Interim: unchanged message, "Transcribing…". Final: text appended to the box and the mic cleared
    (``None``) so the next tap records fresh. Errors keep the message as it was. Never auto-submits.
    ``current_message`` may be a plain string or the multimodal composer's ``{"text", "files"}`` dict; in
    the dict case the files (pasted screenshots, attached PDFs) are returned untouched beside the new text.
    """
    if not audio_path:
        yield gr.update(), gr.update(), gr.update()
        return
    yield gr.update(), busy_html(), gr.update()
    text, files = split_message(current_message)             # multimodal composer: keep attached/pasted files
    try:
        result = transcriber(audio_path)
        yield compose_message(join_text(text, result.text), files), ok_html(result.seconds), None
    except voice.VoiceError as exc:
        log.info("voice_ui status=error category=%s retryable=%s", exc.category, exc.retryable)
        yield compose_message(text, files), error_html(exc.user_message, exc.retryable), None
    except Exception as exc:                                # nothing about the audio or text is logged
        log.warning("voice_ui status=error category=unknown error=%s", type(exc).__name__)
        yield compose_message(text, files), error_html(GENERIC_ERROR, True), None
    finally:
        cleanup(audio_path)


# ---------------------------------------------------------------------------------------------- components
def visibility(configured: bool | None = None) -> tuple[bool, str]:
    """``(mic_visible, status_html)`` for the configured and unconfigured cases (mirrors the offline badge)."""
    if configured is None:
        configured = voice.is_configured()
    return (True, idle_html()) if configured else (False, unconfigured_html())


def make_components(configured: bool | None = None):
    """Create the microphone and status line inside the caller's Blocks context. Returns ``(mic, status)``."""
    mic_visible, status_html = visibility(configured)
    with gr.Row(elem_id=ROW_ID):
        mic = gr.Audio(sources=["microphone"], type="filepath", show_label=False, container=False, editable=False,
                       buttons=[], visible=mic_visible, elem_id=MIC_ID, min_width=160, scale=0,
                       waveform_options=gr.WaveformOptions(show_recording_waveform=True, sample_rate=RECORD_RATE))
        status = gr.HTML(status_html, elem_id=STATUS_ID, min_width=120)
    return mic, status


def _callback(audio_path, current_message):
    yield from transcribe(audio_path, current_message)


def wire(mic, status, message):
    """Bind the recorder: when the final file is uploaded, transcribe it into the message box."""
    mic.start_recording(recording_html, inputs=None, outputs=[status], show_progress="hidden", api_name=False)
    return mic.stop_recording(_callback, inputs=[mic, message], outputs=[message, status, mic],
                              show_progress="hidden", api_name=False)
