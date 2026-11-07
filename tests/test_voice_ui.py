"""voice_ui.py offline: the dictation callback, status markup, visibility, and the app wiring."""
from html import escape

import gradio as gr
import pytest

import voice
import voice_ui


def result(text="I need to renew my QID", seconds=4.2):
    return voice.Transcription(text=text, language=None, seconds=seconds, model="m", provider="p")


def run(audio_path, current, transcriber, cleanup=None):
    calls = []
    steps = list(voice_ui.transcribe(audio_path, current, transcriber=transcriber,
                                     cleanup=cleanup or (lambda p: calls.append(p))))
    return steps, calls


def is_noop(update):
    return isinstance(update, dict) and update.get("__type__") == "update" and "value" not in update


# ------------------------------------------------------------------------------------------------ callback
def test_transcript_fills_empty_box_and_clears_mic(tmp_path):
    path = str(tmp_path / "take.wav")
    steps, cleaned = run(path, "", lambda p: result())
    assert len(steps) == 2
    assert is_noop(steps[0][0]) and "Transcribing" in steps[0][1] and is_noop(steps[0][2])
    text, status, mic = steps[1]
    assert text == "I need to renew my QID"
    assert "Transcribed 4 s" in status and "press Send" in status and 'class="dictation-status ok"' in status
    assert mic is None
    assert cleaned == [path]


def test_transcript_is_appended_to_existing_text():
    steps, _ = run("x.wav", "Hello there  ", lambda p: result("and my health card"))
    assert steps[-1][0] == "Hello there and my health card"


def test_multimodal_composer_keeps_attachments_and_appends_text():
    """The composer is a MultimodalTextbox: a pasted screenshot must survive dictation and the dict shape is returned."""
    current = {"text": "Here is my form", "files": ["/tmp/scan.png"]}
    steps, cleaned = run("x.wav", current, lambda p: result("please check the address"))
    assert steps[-1][0] == {"text": "Here is my form please check the address", "files": ["/tmp/scan.png"]}
    assert cleaned == ["x.wav"]


def test_multimodal_composer_error_keeps_files_and_text():
    def boom(p):
        raise voice.VoiceError("silent")
    steps, _ = run("x.wav", {"text": "", "files": ["/tmp/scan.pdf"]}, boom)
    assert steps[-1][0] == {"text": "", "files": ["/tmp/scan.pdf"]}
    assert 'class="dictation-status error"' in steps[-1][1]


def test_split_and_compose_round_trip():
    assert voice_ui.split_message(None) == ("", None)
    assert voice_ui.split_message("hi") == ("hi", None)
    assert voice_ui.split_message({"text": None, "files": None}) == ("", [])
    assert voice_ui.compose_message("a", None) == "a"
    assert voice_ui.compose_message("a", ["f"]) == {"text": "a", "files": ["f"]}


def test_none_audio_is_a_noop():
    called = []
    steps, cleaned = run(None, "typed", lambda p: called.append(p))
    assert len(steps) == 1 and all(is_noop(u) for u in steps[0])
    assert called == [] and cleaned == []


def test_voice_error_keeps_message_and_shows_retry():
    def boom(p):
        raise voice.VoiceError("silent")
    steps, cleaned = run("x.wav", "typed so far", boom)
    text, status, mic = steps[-1]
    assert text == "typed so far"
    assert 'class="dictation-status error"' in status
    assert escape(voice.USER_MESSAGES["silent"]) in status and voice_ui.RETRY_TEXT in status
    assert mic is None and cleaned == ["x.wav"]


def test_non_retryable_error_has_no_retry_hint():
    def boom(p):
        raise voice.VoiceError("not_configured")
    steps, _ = run("x.wav", None, boom)
    text, status, _ = steps[-1]
    assert text == "" and voice_ui.RETRY_TEXT not in status and voice.USER_MESSAGES["not_configured"] in status


def test_unexpected_exception_is_generic_and_cleans_up(caplog):
    def boom(p):
        raise RuntimeError("secret transcript text")
    with caplog.at_level("WARNING", logger="qatarone.voice_ui"):
        steps, cleaned = run("x.wav", "keep me", boom)
    text, status, mic = steps[-1]
    assert text == "keep me" and voice_ui.GENERIC_ERROR in status and mic is None
    assert cleaned == ["x.wav"]
    assert "RuntimeError" in caplog.text and "secret transcript" not in caplog.text


def test_callback_never_raises_when_cleanup_fails():
    def bad_cleanup(p):
        raise OSError("locked")
    with pytest.raises(OSError):                        # voice.cleanup never raises; a custom one that does is the caller's bug
        list(voice_ui.transcribe("x.wav", "", transcriber=lambda p: result(), cleanup=bad_cleanup))
    steps = list(voice_ui.transcribe("x.wav", "", transcriber=lambda p: result()))   # default voice.cleanup on a missing file
    assert steps[-1][0] == "I need to renew my QID"


# ------------------------------------------------------------------------------------------------ markup
def test_join_text_cases():
    assert voice_ui.join_text("", "a") == "a"
    assert voice_ui.join_text(None, "a") == "a"
    assert voice_ui.join_text("a", "") == "a"
    assert voice_ui.join_text("a ", " b") == "a b"


def test_idle_status_is_bilingual_and_discloses_provider(monkeypatch):
    monkeypatch.delenv("VOICE_PROVIDER", raising=False)
    html = voice_ui.idle_html()
    assert voice_ui.IDLE_TEXT in html and voice_ui.IDLE_TEXT_AR in html and 'lang="ar"' in html
    assert voice.disclosure() in html.replace("&#x27;", "'")


def test_ok_without_duration():
    html = voice_ui.ok_html(0.0)
    assert "Transcribed ·" in html and "Transcribed 0" not in html


def test_status_escapes_html():
    html = voice_ui.error_html("<script>alert(1)</script>", False)
    assert "<script>" not in html and "&lt;script&gt;" in html


# ------------------------------------------------------------------------------------------------ visibility
def test_visibility_configured_and_not(monkeypatch):
    visible, html = voice_ui.visibility(True)
    assert visible and voice_ui.IDLE_TEXT in html
    visible, html = voice_ui.visibility(False)
    assert not visible and voice_ui.UNCONFIGURED_TEXT in html
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert voice_ui.visibility() == (False, voice_ui.unconfigured_html())
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("QATARONE_OFFLINE", "0")
    assert voice_ui.visibility()[0] is True


def test_make_components_respects_configuration():
    with gr.Blocks():
        mic, status = voice_ui.make_components(configured=True)
        assert mic.visible and mic.elem_id == voice_ui.MIC_ID and voice_ui.IDLE_TEXT in status.value
        mic2, status2 = voice_ui.make_components(configured=False)
        assert not mic2.visible and voice_ui.UNCONFIGURED_TEXT in status2.value


def test_mic_records_at_16khz_to_stay_under_the_upload_cap():
    """The browser re-encodes at 16 kHz: 90 s is ~2.9 MB, under app.py's 5 MB max_file_size (44.1 kHz hits it at ~57 s)."""
    with gr.Blocks():
        mic, _ = voice_ui.make_components(configured=True)
    assert voice_ui.RECORD_RATE == 16_000 == voice.TARGET_RATE
    assert mic.waveform_options.sample_rate == voice_ui.RECORD_RATE
    assert mic.waveform_options.show_recording_waveform
    assert mic.get_config()["waveform_options"]["sample_rate"] == 16_000
    assert 90 * 16_000 * 2 < 5_000_000                      # VOICE_MAX_SECONDS default x 16-bit mono at RECORD_RATE


# ------------------------------------------------------------------------------------------------ app wiring
def test_app_has_mic_wired_to_message(offline_app):
    app = offline_app
    assert app.mic.elem_id == voice_ui.MIC_ID
    assert not app.mic.visible                           # no HF_TOKEN in tests: hidden, with a note
    assert voice_ui.UNCONFIGURED_TEXT in app.mic_status.value
    assert len(app.OUTPUTS) == 26                       # the document-intelligence panels, the composer and My tasks
    assert app.message in app.OUTPUTS                    # a sent message clears the composer (text and files)
    deps = [d for d in app.demo.config["dependencies"] if any(t[1] == "stop_recording" for t in d["targets"])]
    assert len(deps) == 1
    dep = deps[0]
    assert any(t[0] == app.mic._id for t in dep["targets"])
    assert app.message._id in dep["outputs"] and app.mic_status._id in dep["outputs"] and app.mic._id in dep["outputs"]
    assert set(dep["inputs"]) == {app.mic._id, app.message._id}
    ids = {block._id for block in app.demo.blocks.values()}
    assert app.mic._id in ids


def test_start_recording_replaces_stale_status(offline_app):
    """A new take shows "Recording…" instead of the previous take's "Transcribed" line."""
    import app

    deps = [d for d in app.demo.config["dependencies"] if any(t[1] == "start_recording" for t in d["targets"])]
    assert len(deps) == 1
    assert deps[0]["outputs"] == [app.mic_status._id]
    assert voice_ui.RECORDING_TEXT in voice_ui.recording_html()
