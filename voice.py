"""Speech-to-text input for Tayseer: a recorded clip becomes the text of a chat message.

The UI records (or uploads) a short clip, hands the file path to :func:`transcribe` and shows the returned
text to the user for confirmation before it is sent. Whisper detects the language itself, so Arabic,
English and code-switched speech all work without any language forcing, and nothing here translates.

Provider (environment):

    HF_TOKEN            required (never logged); shared with the LLM client
    VOICE_MODEL         default ``openai/whisper-large-v3-turbo``
    VOICE_PROVIDER      Inference Provider name, default ``hf-inference`` (Hugging Face's own servers, so no
                        audio leaves Hugging Face). ``deepinfra`` also serves the default model; ``fal-ai`` and
                        ``replicate`` serve ``openai/whisper-large-v3``. Those are third parties and
                        :func:`disclosure` says so. ``auto`` lets the Hub pick the first provider in the
                        account's provider order.
    VOICE_TIMEOUT       seconds per attempt, default 30
    VOICE_MAX_SECONDS   longest accepted clip, default 90
    VOICE_MAX_BYTES     largest accepted file, default 10 MB
    QATARONE_OFFLINE    ``1`` disables inference entirely (same flag as the LLM)

Audio handling needs only the standard library ``wave`` module and numpy: WAV input (what the Gradio
microphone component produces) is decoded, downmixed to mono, resampled to 16 kHz int16 and checked for
silence before any network call. Other containers (webm/ogg/mp3/m4a/flac from uploads) are passed through
unchanged for the provider to decode.

Logs carry durations, sizes, latency and error classes. They never contain audio, transcripts or the token.
"""
from __future__ import annotations

import io
import logging
import os
import re
import struct
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

import envfile
from llm import classify_error

envfile.load()
log = logging.getLogger("qatarone.voice")

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_PROVIDER = "hf-inference"
TARGET_RATE = 16_000
MIN_SECONDS = 0.4
#: Providers that are not operated by Hugging Face. Audio sent to them leaves Hugging Face's infrastructure.
THIRD_PARTY_PROVIDERS = {"deepinfra", "fal-ai", "replicate", "together", "groq", "novita", "cerebras",
                         "sambanova", "fireworks-ai", "nebius", "nscale", "hyperbolic", "cohere", "baseten",
                         "ovhcloud", "scaleway", "publicai", "wavespeed", "zai-org", "featherless-ai", "openai"}
#: Transient failures worth one more attempt.
RETRYABLE = {"timeout", "rate_limited", "unavailable", "network"}
#: Silence thresholds on float samples in [-1, 1]. Room noise from a laptop microphone sits around RMS
#: 0.001-0.003; quiet speech is an order of magnitude above that.
SILENCE_RMS = 0.0035
SILENCE_PEAK = 0.02
#: Whisper is known to "hallucinate" these on silence or noise. Lower-cased, punctuation stripped. Keep short:
#: every entry here is a phrase a real user could never need transcribed on its own.
HALLUCINATIONS = {
    "thank you", "thanks for watching", "thank you for watching", "subtitles by the amara org community",
    "you", "bye", "the end",
    "ترجمة نانسي قنقر",                 # subtitle credit the Arabic model emits on silence
    "اشتركوا في القناة",                 # "subscribe to the channel"
    "شكرا للمشاهدة", "شكرا لكم",         # "thanks for watching" / "thank you"
    "موسيقى", "music",
}

USER_MESSAGES = {
    "not_configured": "Voice input is not available: live AI is not configured.",
    "disabled": "Voice input is switched off on this deployment.",
    "missing": "The recording could not be read. Please record again.",
    "invalid": "This file is not a recognised audio recording (WAV, WebM, OGG, MP3, M4A or FLAC).",
    "too_short": "The recording is too short. Please hold the button and speak for at least a second.",
    "too_long": "The recording is too long. Please keep each message under {max_seconds} seconds.",
    "too_large": "The audio file is too large (limit {max_mb} MB).",
    "silent": "I didn't catch anything. Please check your microphone and speak clearly.",
    "empty": "I didn't catch any speech in that recording. Please try again.",
    "timeout": "The speech service took too long. Please try again.",
    "rate_limited": "The speech service is busy right now. Please try again in a moment.",
    "unavailable": "The speech model is not available right now. Please try again shortly or type your message.",
    "not_found": "The configured speech model or provider was not found.",
    "auth": "The Hugging Face token was rejected by the speech service.",
    "forbidden": "This token is not allowed to use the configured speech model or provider.",
    "network": "The speech service could not be reached.",
    "bad_request": "The speech service rejected this recording. Please try a shorter WAV recording.",
    "unknown": "Speech recognition failed unexpectedly. Please try again or type your message.",
}
#: Which categories the user may simply retry.
RETRYABLE_CATEGORIES = RETRYABLE | {"silent", "empty", "too_short", "unknown"}

AUDIO_TYPES = {
    "wav": "audio/wav", "webm": "audio/webm", "ogg": "audio/ogg", "mp3": "audio/mpeg",
    "mp4": "audio/mp4", "flac": "audio/flac",
}


class VoiceError(Exception):
    """A failure the UI can show. ``user_message`` is short English with no internals; ``retryable`` says
    whether simply recording again is likely to help."""

    def __init__(self, category: str, detail: str = "", http_status: Optional[int] = None):
        self.category = category
        self.detail = detail
        self.http_status = http_status
        self.retryable = category in RETRYABLE_CATEGORIES
        cfg = VoiceConfig.from_env()
        template = USER_MESSAGES.get(category, USER_MESSAGES["unknown"])
        self.user_message = template.format(max_seconds=int(cfg.max_seconds), max_mb=cfg.max_bytes // (1024 * 1024))
        super().__init__(f"{category}: {detail}" if detail else category)


@dataclass
class VoiceConfig:
    model: str = DEFAULT_MODEL
    provider: str = DEFAULT_PROVIDER
    timeout: float = 30.0
    max_seconds: float = 90.0
    max_bytes: int = 10 * 1024 * 1024
    token: Optional[str] = field(default=None, repr=False)
    disabled: bool = False

    @classmethod
    def from_env(cls) -> "VoiceConfig":
        def number(name, default, cast):
            try:
                return cast(os.getenv(name, default))
            except ValueError:
                return cast(default)
        return cls(
            model=os.getenv("VOICE_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            provider=os.getenv("VOICE_PROVIDER", DEFAULT_PROVIDER).strip() or DEFAULT_PROVIDER,
            timeout=max(5.0, number("VOICE_TIMEOUT", "30", float)),
            max_seconds=max(5.0, number("VOICE_MAX_SECONDS", "90", float)),
            max_bytes=max(64 * 1024, number("VOICE_MAX_BYTES", str(10 * 1024 * 1024), int)),
            token=(os.getenv("HF_TOKEN") or "").strip() or None,
            disabled=os.getenv("QATARONE_OFFLINE", "0") == "1",
        )

    @property
    def third_party(self) -> bool:
        return self.provider in THIRD_PARTY_PROVIDERS


@dataclass
class AudioInfo:
    path: str
    size_bytes: int
    format: str                        # "wav" | "webm" | "ogg" | "mp3" | "mp4" | "flac" | "unknown"
    seconds: Optional[float] = None    # known for WAV only
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    sample_width: Optional[int] = None  # bytes per sample

    @property
    def content_type(self) -> str:
        return AUDIO_TYPES.get(self.format, "application/octet-stream")


@dataclass
class Transcription:
    text: str
    language: Optional[str]            # providers rarely return it; None means "not reported"
    seconds: float                     # clip duration when known, else 0.0
    model: str
    provider: str
    latency_ms: int = 0
    attempts: int = 1


# ---------------------------------------------------------------------------------------------- configuration
def is_configured() -> bool:
    """True when a token is present and inference is not switched off."""
    cfg = VoiceConfig.from_env()
    return bool(cfg.token) and not cfg.disabled


def disclosure() -> str:
    """One line for the UI saying where the audio goes."""
    cfg = VoiceConfig.from_env()
    if cfg.provider == "auto":
        where = "Hugging Face Inference Providers (provider chosen automatically; may be a third party)"
    elif cfg.third_party:
        where = f"Hugging Face Inference Providers, routed to the third-party provider {cfg.provider}"
    else:
        where = "Hugging Face (hf-inference, Hugging Face's own servers)"
    return f"Audio is transcribed by {cfg.model} via {where}. Recordings are not stored by Tayseer."


# ---------------------------------------------------------------------------------------------- audio files
def _sniff_format(head: bytes) -> str:
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"OggS":
        return "ogg"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "webm"
    if head[:4] == b"fLaC":
        return "flac"
    if head[4:8] == b"ftyp":
        return "mp4"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"                                   # ID3 tag or an MPEG frame sync (11 set bits)
    return "unknown"


def inspect_audio(path: str | os.PathLike) -> AudioInfo:
    """Size and container of the file; duration, rate and channels for WAV (read from the header only)."""
    file = Path(path)
    if not file.is_file():
        raise VoiceError("missing", "file not found")
    size = file.stat().st_size
    with open(file, "rb") as fh:
        head = fh.read(16)
    fmt = _sniff_format(head)
    info = AudioInfo(path=str(file), size_bytes=size, format=fmt)
    if fmt == "unknown":
        raise VoiceError("invalid", "unrecognised container")
    if fmt == "wav":
        try:
            with wave.open(str(file), "rb") as wav:
                info.sample_rate = wav.getframerate()
                info.channels = wav.getnchannels()
                info.sample_width = wav.getsampwidth()
                frames = wav.getnframes()
        except (wave.Error, EOFError, struct.error) as exc:
            raise VoiceError("invalid", f"bad wav header: {type(exc).__name__}") from exc
        if not info.sample_rate or not info.channels or info.sample_width not in (1, 2, 3, 4):
            raise VoiceError("invalid", "unsupported wav layout")
        info.seconds = frames / float(info.sample_rate)
    return info


def _decode_wav(path: str, info: AudioInfo) -> np.ndarray:
    """WAV → float32 mono samples in [-1, 1] at the file's own rate."""
    with wave.open(path, "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    width, channels = info.sample_width, info.channels
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        usable = len(raw) - len(raw) % 3
        b = np.frombuffer(raw[:usable], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16))
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        samples = ints.astype(np.float32) / 8388608.0
    else:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    usable = len(samples) - len(samples) % channels
    samples = samples[:usable]
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def resample(samples: np.ndarray, rate_in: int, rate_out: int = TARGET_RATE) -> np.ndarray:
    """Linear-interpolation resampling: good enough for speech recognition, no extra dependency."""
    if rate_in == rate_out or len(samples) == 0:
        return samples
    n_out = int(round(len(samples) * rate_out / rate_in))
    positions = np.linspace(0.0, len(samples) - 1, num=n_out, dtype=np.float64)
    return np.interp(positions, np.arange(len(samples), dtype=np.float64), samples).astype(np.float32)


def _to_wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


def is_silent(samples: np.ndarray) -> bool:
    """True when the clip holds no usable signal (RMS and peak both below the thresholds)."""
    if samples is None or len(samples) == 0:
        return True
    data = np.asarray(samples)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / float(2 ** (8 * data.dtype.itemsize - 1))
    data = data.astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(data))))
    peak = float(np.max(np.abs(data)))
    return rms < SILENCE_RMS and peak < SILENCE_PEAK


def normalize_audio(path: str | os.PathLike, max_seconds: Optional[float] = None) -> tuple[bytes, str]:
    """Bytes to send to the provider plus their content type.

    WAV becomes 16 kHz mono int16 WAV (what Whisper is trained on, and 3-6x smaller than a stereo 44.1/48 kHz
    recording). Other containers pass through unchanged. Raises ``VoiceError('too_long')`` past the limit.
    """
    cfg = VoiceConfig.from_env()
    limit = max_seconds if max_seconds is not None else cfg.max_seconds
    info = inspect_audio(path)
    if info.format != "wav":
        return Path(path).read_bytes(), info.content_type
    if info.seconds is not None and info.seconds > limit:
        raise VoiceError("too_long", f"{info.seconds:.1f}s > {limit}s")
    samples = _decode_wav(info.path, info)
    samples = resample(samples, info.sample_rate, TARGET_RATE)
    return _to_wav_bytes(samples, TARGET_RATE), "audio/wav"


# ---------------------------------------------------------------------------------------------- text cleanup
_PUNCT_RE = re.compile(r"[\s\.,!?;:'\"\-–—…،؛؟«»()\[\]{}♪]+", re.UNICODE)


def clean_transcript(text: Any) -> str:
    """Whitespace-normalised transcript, or "" when the output is empty or a known silence hallucination."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    key = _PUNCT_RE.sub(" ", cleaned).strip().lower()
    if not key or key in HALLUCINATIONS:
        return ""
    return cleaned


# ---------------------------------------------------------------------------------------------- provider call
def _default_client_factory(cfg: VoiceConfig):
    from huggingface_hub import InferenceClient
    return InferenceClient(provider=cfg.provider, api_key=cfg.token, timeout=cfg.timeout)


def hf_provider_call(client: Any, audio: bytes, content_type: str, model: str) -> dict:
    """The one place that talks to Hugging Face. Swap via ``transcribe(provider_call=...)`` for another backend.

    Returns ``{"text": str, "language": str | None}``. ``huggingface_hub`` sends raw bytes to hf-inference,
    a multipart form to deepinfra and a base64 data URL to fal-ai; the MIME type travels with the bytes.
    """
    try:
        from huggingface_hub.inference._common import MimeBytes
        payload: bytes = MimeBytes(audio, mime_type=content_type)
    except ImportError:                                   # older/newer hub without MimeBytes: plain bytes
        payload = audio
    output = client.automatic_speech_recognition(payload, model=model)
    text = getattr(output, "text", None)
    if text is None and isinstance(output, dict):
        text = output.get("text")
    language = output.get("language") if isinstance(output, dict) else getattr(output, "language", None)
    return {"text": text if isinstance(text, str) else "", "language": language if isinstance(language, str) else None}


def transcribe(path: str | os.PathLike, *, client_factory: Optional[Callable[[VoiceConfig], Any]] = None,
               provider_call: Optional[Callable[[Any, bytes, str, str], dict]] = None,
               sleep: Callable[[float], None] = time.sleep) -> Transcription:
    """Validate, normalise and transcribe one recording. Raises :class:`VoiceError` on every failure."""
    cfg = VoiceConfig.from_env()
    if cfg.disabled:
        raise VoiceError("disabled")
    if not cfg.token:
        raise VoiceError("not_configured")
    info = inspect_audio(path)
    if info.size_bytes > cfg.max_bytes:
        raise VoiceError("too_large", f"{info.size_bytes} bytes")
    if info.size_bytes == 0:
        raise VoiceError("invalid", "empty file")
    seconds = info.seconds or 0.0
    if info.format == "wav":
        if seconds < MIN_SECONDS:
            raise VoiceError("too_short", f"{seconds:.2f}s")
        if seconds > cfg.max_seconds:
            raise VoiceError("too_long", f"{seconds:.1f}s > {cfg.max_seconds}s")
        samples = _decode_wav(info.path, info)
        if is_silent(samples):
            raise VoiceError("silent")
        audio = _to_wav_bytes(resample(samples, info.sample_rate), TARGET_RATE)
        content_type = "audio/wav"
    else:
        audio, content_type = Path(info.path).read_bytes(), info.content_type

    call = provider_call or hf_provider_call
    client = (client_factory or _default_client_factory)(cfg)
    started = time.monotonic()
    attempts = 0
    while True:
        attempts += 1
        try:
            result = call(client, audio, content_type, cfg.model)
            break
        except VoiceError:
            raise
        except Exception as exc:                       # classified; the UI only ever sees a VoiceError
            category, status = classify_error(exc)
            latency = int((time.monotonic() - started) * 1000)
            log.warning("voice_call provider=%s model=%s status=error category=%s http=%s attempt=%s latency_ms=%s "
                        "seconds=%.1f bytes=%s error=%s", cfg.provider, cfg.model, category, status, attempts, latency,
                        seconds, len(audio), type(exc).__name__)
            if category in RETRYABLE and attempts < 2:
                sleep(1.0)
                continue
            raise VoiceError(category, type(exc).__name__, http_status=status) from exc
    latency = int((time.monotonic() - started) * 1000)
    text = clean_transcript(result.get("text") if isinstance(result, dict) else getattr(result, "text", ""))
    log.info("voice_call provider=%s model=%s status=%s attempts=%s latency_ms=%s seconds=%.1f bytes=%s format=%s chars=%s",
             cfg.provider, cfg.model, "ok" if text else "empty", attempts, latency, seconds, len(audio), info.format, len(text))
    if not text:
        raise VoiceError("empty")
    language = result.get("language") if isinstance(result, dict) else None
    return Transcription(text=text, language=language, seconds=round(seconds, 2), model=cfg.model,
                         provider=cfg.provider, latency_ms=latency, attempts=attempts)


def cleanup(path: str | os.PathLike | None) -> None:
    """Best-effort removal of the temporary recording. Never raises."""
    if not path:
        return
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.debug("voice_cleanup_failed error=%s", type(exc).__name__)
