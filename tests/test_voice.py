"""voice.py without network or token: WAV handling, validation, and a mocked provider call."""
import io
import os
import wave
from types import SimpleNamespace

import numpy as np
import pytest

import voice


# ------------------------------------------------------------------------------------------------ helpers
def write_wav(path, seconds=1.0, rate=16000, channels=1, amplitude=0.5, freq=440.0, width=2):
    n = int(seconds * rate)
    t = np.arange(n) / rate
    mono = amplitude * np.sin(2 * np.pi * freq * t)
    data = np.stack([mono] * channels, axis=1) if channels > 1 else mono
    if width == 2:
        pcm = np.rint(data * 32767).astype("<i2").tobytes()
    elif width == 1:
        pcm = (np.rint(data * 127) + 128).astype(np.uint8).tobytes()
    else:
        pcm = np.rint(data * 2147483647).astype("<i4").tobytes()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(pcm)
    return str(path)


def read_wav_bytes(data):
    with wave.open(io.BytesIO(data), "rb") as wav:
        return wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()


class FakeClient:
    pass


def factory(cfg):
    return FakeClient()


def ok_call(text):
    def call(client, audio, content_type, model):
        call.calls.append({"audio": audio, "content_type": content_type, "model": model, "client": client})
        return {"text": text, "language": None}
    call.calls = []
    return call


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_not_a_real_token")
    monkeypatch.delenv("QATARONE_OFFLINE", raising=False)
    monkeypatch.delenv("VOICE_PROVIDER", raising=False)
    monkeypatch.delenv("VOICE_MODEL", raising=False)


# ------------------------------------------------------------------------------------------------ audio
def test_normalize_stereo_44k_to_16k_mono(tmp_path):
    path = write_wav(tmp_path / "a.wav", seconds=2.0, rate=44100, channels=2)
    data, ctype = voice.normalize_audio(path)
    assert ctype == "audio/wav"
    rate, channels, width, frames = read_wav_bytes(data)
    assert (rate, channels, width) == (16000, 1, 2)
    assert abs(frames - 32000) <= 1
    samples = np.frombuffer(data[44:], dtype="<i2")
    assert 0.4 < np.abs(samples).max() / 32767 <= 0.55     # tone survived with its amplitude


def test_normalize_16k_mono_is_passthrough_shape(tmp_path):
    path = write_wav(tmp_path / "a.wav", seconds=1.0, rate=16000, channels=1)
    data, _ = voice.normalize_audio(path)
    rate, channels, width, frames = read_wav_bytes(data)
    assert (rate, channels, width, frames) == (16000, 1, 2, 16000)


def test_normalize_handles_8bit_and_32bit(tmp_path):
    for width in (1, 4):
        path = write_wav(tmp_path / f"w{width}.wav", seconds=0.5, rate=8000, width=width)
        data, _ = voice.normalize_audio(path)
        rate, channels, _, frames = read_wav_bytes(data)
        assert (rate, channels, frames) == (16000, 1, 8000)


def test_inspect_audio_wav_and_non_wav(tmp_path):
    path = write_wav(tmp_path / "a.wav", seconds=1.5, rate=22050, channels=2)
    info = voice.inspect_audio(path)
    assert info.format == "wav" and info.sample_rate == 22050 and info.channels == 2
    assert abs(info.seconds - 1.5) < 0.01
    webm = tmp_path / "clip.webm"
    webm.write_bytes(b"\x1aE\xdf\xa3" + b"\x00" * 100)
    info = voice.inspect_audio(webm)
    assert info.format == "webm" and info.seconds is None and info.content_type == "audio/webm"
    data, ctype = voice.normalize_audio(webm)
    assert ctype == "audio/webm" and data == webm.read_bytes()


def test_invalid_and_missing_files(tmp_path):
    junk = tmp_path / "junk.wav"
    junk.write_bytes(os.urandom(2048))
    with pytest.raises(voice.VoiceError) as err:
        voice.inspect_audio(junk)
    assert err.value.category == "invalid"
    with pytest.raises(voice.VoiceError) as err:
        voice.inspect_audio(tmp_path / "nope.wav")
    assert err.value.category == "missing"
    truncated = tmp_path / "trunc.wav"
    truncated.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    with pytest.raises(voice.VoiceError) as err:
        voice.inspect_audio(truncated)
    assert err.value.category == "invalid"


def test_is_silent_thresholds():
    assert voice.is_silent(np.zeros(16000, dtype=np.float32))
    assert voice.is_silent(np.random.default_rng(0).normal(0, 0.001, 16000).astype(np.float32))
    assert not voice.is_silent(0.3 * np.sin(np.linspace(0, 100, 16000)).astype(np.float32))
    assert voice.is_silent(np.zeros(100, dtype=np.int16))
    assert not voice.is_silent((np.sin(np.linspace(0, 100, 16000)) * 8000).astype(np.int16))


def test_too_long_in_normalize(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_MAX_SECONDS", "5")
    path = write_wav(tmp_path / "long.wav", seconds=6.0, rate=8000)
    with pytest.raises(voice.VoiceError) as err:
        voice.normalize_audio(path)
    assert err.value.category == "too_long"
    assert "5 seconds" in err.value.user_message


# ------------------------------------------------------------------------------------------------ transcribe validation
def test_not_configured_and_disabled(tmp_path, monkeypatch):
    path = write_wav(tmp_path / "a.wav")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("QATARONE_OFFLINE", raising=False)
    assert not voice.is_configured()
    with pytest.raises(voice.VoiceError) as err:
        voice.transcribe(path, client_factory=factory, provider_call=ok_call("x"))
    assert err.value.category == "not_configured" and not err.value.retryable
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("QATARONE_OFFLINE", "1")
    assert not voice.is_configured()
    with pytest.raises(voice.VoiceError) as err:
        voice.transcribe(path, client_factory=factory, provider_call=ok_call("x"))
    assert err.value.category == "disabled"


def test_is_configured(configured):
    assert voice.is_configured()


@pytest.mark.parametrize("kind,category", [("silent", "silent"), ("short", "too_short"), ("long", "too_long"),
                                           ("big", "too_large"), ("missing", "missing"), ("junk", "invalid")])
def test_validation_errors(tmp_path, configured, monkeypatch, kind, category):
    monkeypatch.setenv("VOICE_MAX_SECONDS", "5")
    monkeypatch.setenv("VOICE_MAX_BYTES", str(64 * 1024))
    if kind == "silent":
        path = write_wav(tmp_path / "s.wav", seconds=1.0, amplitude=0.0)
    elif kind == "short":
        path = write_wav(tmp_path / "s.wav", seconds=0.1)
    elif kind == "long":
        path = write_wav(tmp_path / "s.wav", seconds=6.0, rate=8000, amplitude=0.1, width=1)   # 48 KB, under cap
    elif kind == "big":
        path = write_wav(tmp_path / "s.wav", seconds=3.0, rate=16000)      # 96 KB > 64 KB
    elif kind == "missing":
        path = str(tmp_path / "none.wav")
    else:
        path = tmp_path / "junk.wav"
        path.write_bytes(b"not audio at all" * 10)
    call = ok_call("should not be called")
    with pytest.raises(voice.VoiceError) as err:
        voice.transcribe(path, client_factory=factory, provider_call=call)
    assert err.value.category == category
    assert call.calls == []                               # provider never contacted
    assert err.value.user_message and "hf_" not in err.value.user_message


# ------------------------------------------------------------------------------------------------ provider call
def test_transcribe_request_and_response(tmp_path, configured, monkeypatch):
    monkeypatch.setenv("VOICE_MODEL", "openai/whisper-large-v3-turbo")
    path = write_wav(tmp_path / "a.wav", seconds=1.5, rate=48000, channels=2)
    call = ok_call("  مرحبا،   I need a   visa.  ")
    result = voice.transcribe(path, client_factory=factory, provider_call=call)
    assert result.text == "مرحبا، I need a visa."
    assert result.model == "openai/whisper-large-v3-turbo" and result.provider == "hf-inference"
    assert abs(result.seconds - 1.5) < 0.01 and result.attempts == 1
    [sent] = call.calls
    assert sent["model"] == "openai/whisper-large-v3-turbo" and sent["content_type"] == "audio/wav"
    assert isinstance(sent["client"], FakeClient)
    rate, channels, width, frames = read_wav_bytes(sent["audio"])
    assert (rate, channels, width, frames) == (16000, 1, 2, 24000)


@pytest.mark.parametrize("text", ["", "   ", "...", "Thank you.", "ترجمة نانسي قنقر", "اشتركوا في القناة", None, "♪ music ♪"])
def test_empty_and_hallucinated_transcripts(tmp_path, configured, text):
    path = write_wav(tmp_path / "a.wav")
    with pytest.raises(voice.VoiceError) as err:
        voice.transcribe(path, client_factory=factory, provider_call=ok_call(text))
    assert err.value.category == "empty" and err.value.retryable


def test_real_speech_not_filtered():
    assert voice.clean_transcript("Thank you for your help with the visa") == "Thank you for your help with the visa"
    assert voice.clean_transcript("أريد تجديد الإقامة") == "أريد تجديد الإقامة"


def test_timeout_retries_once_then_raises(tmp_path, configured):
    from huggingface_hub.errors import InferenceTimeoutError
    path = write_wav(tmp_path / "a.wav")
    calls = []

    def failing(client, audio, content_type, model):
        calls.append(1)
        raise InferenceTimeoutError("Inference call timed out")

    slept = []
    with pytest.raises(voice.VoiceError) as err:
        voice.transcribe(path, client_factory=factory, provider_call=failing, sleep=slept.append)
    assert err.value.category == "timeout" and err.value.retryable
    assert len(calls) == 2 and len(slept) == 1


def test_timeout_then_success(tmp_path, configured):
    from huggingface_hub.errors import InferenceTimeoutError
    path = write_wav(tmp_path / "a.wav")
    state = {"n": 0}

    def flaky(client, audio, content_type, model):
        state["n"] += 1
        if state["n"] == 1:
            raise InferenceTimeoutError("slow")
        return {"text": "hello", "language": "en"}

    result = voice.transcribe(path, client_factory=factory, provider_call=flaky, sleep=lambda s: None)
    assert result.text == "hello" and result.attempts == 2 and result.language == "en"


def test_http_503_is_unavailable(tmp_path, configured):
    path = write_wav(tmp_path / "a.wav")

    def down(client, audio, content_type, model):
        exc = RuntimeError("Service Unavailable")
        exc.response = SimpleNamespace(status_code=503)
        raise exc

    with pytest.raises(voice.VoiceError) as err:
        voice.transcribe(path, client_factory=factory, provider_call=down, sleep=lambda s: None)
    assert err.value.category == "unavailable" and err.value.http_status == 503
    assert "not available" in err.value.user_message


def test_http_401_not_retried(tmp_path, configured):
    path = write_wav(tmp_path / "a.wav")
    calls = []

    def rejected(client, audio, content_type, model):
        calls.append(1)
        exc = RuntimeError("Unauthorized")
        exc.response = SimpleNamespace(status_code=401)
        raise exc

    with pytest.raises(voice.VoiceError) as err:
        voice.transcribe(path, client_factory=factory, provider_call=rejected, sleep=lambda s: None)
    assert err.value.category == "auth" and not err.value.retryable and len(calls) == 1


def test_default_provider_call_formats_request(configured):
    seen = {}

    class Client:
        def automatic_speech_recognition(self, audio, *, model=None, extra_body=None):
            seen["audio"], seen["model"], seen["mime"] = bytes(audio), model, getattr(audio, "mime_type", None)
            return SimpleNamespace(text="  hi there ", chunks=None)

    out = voice.hf_provider_call(Client(), b"RIFFxxxx", "audio/wav", "m/x")
    assert out == {"text": "  hi there ", "language": None}
    assert seen == {"audio": b"RIFFxxxx", "model": "m/x", "mime": "audio/wav"}


def test_disclosure_names_model_and_provider(configured, monkeypatch):
    text = voice.disclosure()
    assert "openai/whisper-large-v3-turbo" in text and "hf-inference" in text and "third" not in text
    monkeypatch.setenv("VOICE_PROVIDER", "fal-ai")
    assert "third-party" in voice.disclosure() and "fal-ai" in voice.disclosure()
    monkeypatch.setenv("VOICE_PROVIDER", "auto")
    assert "third party" in voice.disclosure()


def test_cleanup(tmp_path):
    path = tmp_path / "x.wav"
    path.write_bytes(b"x")
    voice.cleanup(path)
    assert not path.exists()
    voice.cleanup(path)          # missing: no error
    voice.cleanup(None)
