"""Pluggable OCR / vision providers.

``VisionProvider`` is the contract a future Fanar or Hugging Face model can
implement. Providers declare ``remote``: the pipeline never sends a document
to a remote provider unless the user explicitly consented for that document.

Built in:

* ``TesseractProvider`` — local OCR through the ``tesseract`` command, used
  only if it is installed (or ``TESSERACT_CMD`` points to it). No network.
* ``UnavailableProvider`` — the honest default when no OCR is installed: it
  returns no text and says why, so the document is marked for review.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable


@dataclass
class OcrLine:
    text: str
    confidence: float          # 0..1


@dataclass
class OcrResult:
    lines: list[OcrLine] = field(default_factory=list)
    available: bool = True
    note: str = ""


@runtime_checkable
class VisionProvider(Protocol):
    name: str
    remote: bool

    def available(self) -> bool: ...

    def ocr(self, image: bytes) -> OcrResult: ...


class UnavailableProvider:
    name = "none"
    remote = False

    def available(self) -> bool:
        return False

    def ocr(self, image: bytes) -> OcrResult:
        return OcrResult(available=False, note="No OCR engine is installed on this server, so text in images "
                                               "could not be read. Enter the details yourself or install Tesseract.")


class TesseractProvider:
    """Runs the local Tesseract binary with English + Arabic when available."""

    name = "tesseract-local"
    remote = False

    def __init__(self, command: Optional[str] = None, languages: str = "eng+ara", timeout: int = 60):
        self.command = command or os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
        self.languages = languages
        self.timeout = timeout

    def available(self) -> bool:
        if not self.command:
            return False
        return Path(self.command).exists() or shutil.which(self.command) is not None

    def ocr(self, image: bytes) -> OcrResult:
        if not self.available():
            return UnavailableProvider().ocr(image)
        with tempfile.TemporaryDirectory(prefix="qatarone-ocr-") as tmp:
            source = Path(tmp) / "page.png"
            source.write_bytes(image)
            try:
                completed = subprocess.run([self.command, str(source), "stdout", "-l", self.languages, "tsv"],
                                           capture_output=True, timeout=self.timeout, check=False)
            except (OSError, subprocess.TimeoutExpired):
                return OcrResult(available=False, note="Local OCR failed to run; please enter the details yourself.")
        if completed.returncode != 0:
            return OcrResult(available=False, note="Local OCR could not read this image.")
        return OcrResult(lines=_tsv_lines(completed.stdout.decode("utf-8", "replace")))


def _tsv_lines(tsv: str) -> list[OcrLine]:
    """Group Tesseract word rows into lines with an average confidence."""
    rows = [r.split("\t") for r in tsv.splitlines()[1:]]
    grouped: dict[tuple, list[tuple[str, float]]] = {}
    for row in rows:
        if len(row) < 12 or not row[11].strip():
            continue
        key = (row[1], row[2], row[3], row[4])  # page, block, paragraph, line
        try:
            conf = max(0.0, float(row[10])) / 100
        except ValueError:
            conf = 0.0
        grouped.setdefault(key, []).append((row[11], conf))
    return [OcrLine(" ".join(w for w, _ in words), round(sum(c for _, c in words) / len(words), 2))
            for _, words in sorted(grouped.items())]


def default_vision_provider() -> VisionProvider:
    provider = TesseractProvider()
    return provider if provider.available() else UnavailableProvider()
