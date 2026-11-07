"""Real speech-to-text round trip against Hugging Face (needs HF_TOKEN; not imported by tests).

    python scripts/voice_smoke.py path/to/clip.wav [more clips...]
    VOICE_PROVIDER=deepinfra python scripts/voice_smoke.py clip.wav      # try another provider
    VOICE_MODEL=openai/whisper-large-v3 VOICE_PROVIDER=fal-ai python scripts/voice_smoke.py clip.wav

Prints the detected container, duration, bytes sent, latency and the transcript. Nothing is written anywhere.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import voice  # noqa: E402


def main(paths: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    if not paths:
        print(__doc__)
        return 2
    if not voice.is_configured():
        print("HF_TOKEN is not set (or QATARONE_OFFLINE=1); nothing to do.")
        return 1
    print(voice.disclosure())
    failures = 0
    for path in paths:
        print(f"\n== {path}")
        try:
            info = voice.inspect_audio(path)
            print(f"   format={info.format} size={info.size_bytes}B seconds={info.seconds} "
                  f"rate={info.sample_rate} channels={info.channels}")
            audio, ctype = voice.normalize_audio(path)
            print(f"   sending {len(audio)}B as {ctype}")
            started = time.monotonic()
            result = voice.transcribe(path)
            print(f"   latency={time.monotonic() - started:.2f}s attempts={result.attempts} "
                  f"model={result.model} provider={result.provider} language={result.language}")
            print(f"   text: {result.text}")
        except voice.VoiceError as err:
            failures += 1
            print(f"   FAILED category={err.category} http={err.http_status} retryable={err.retryable}")
            print(f"   user message: {err.user_message}")
            if err.__cause__:
                print(f"   cause: {type(err.__cause__).__name__}: {str(err.__cause__)[:300]}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
