"""Reading uploaded documents: PDFs, photos, screenshots and plain-text files.

This module implements section 1 of ``docs/DOCUMENT_PIPELINE.md``. It turns a file into an ``OcrResult``
(lines with confidence, page and box) that ``extraction.py`` interprets. It never raises for a bad file:
a corrupted PDF, an unsupported type or an oversize upload come back as ``problem`` text for the user.

Providers (``QATARONE_OCR`` = ``auto`` | ``rapidocr`` | ``docai`` | ``tesseract`` | ``off``):

* ``RapidOcrProvider``  local, default. ONNX models bundled in the wheel; reads Latin text and digits.
  It cannot read Arabic words, so Arabic-looking pages get a note and the digits are kept.
* ``DocumentAIProvider``  remote (Google Document AI). Only configured through ``DOCAI_*`` and Google
  credentials, and only used when the caller passes ``consent_remote=True``.
* ``TesseractProvider``  local, optional (``tesseract`` binary + ``pytesseract``). ``eng+ara``.

Privacy: nothing in this module logs or prints document text, numbers or file names. The ``qatarone.ocr``
logger only records provider names, page counts, timings and confidence.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

log = logging.getLogger("qatarone.ocr")

MAX_BYTES = 15 * 1024 * 1024
MAX_SIDE = 2200                       # longest image side before OCR
MAX_PIXELS = 60_000_000               # refuse absurd images instead of exhausting memory
RASTER_DPI = 200
SCANNED_TEXT_CHARS = 20               # a page with fewer text-layer characters and an image is a scan
RETRY_MIN_CONF = 0.8
RETRY_MIN_LINES = 3
ROTATIONS = (90, 180, 270)

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
TEXT_TYPES = {".txt", ".md", ".csv", ".json"}
PDF_TYPES = {".pdf"}
SUPPORTED = IMAGE_TYPES | TEXT_TYPES | PDF_TYPES

PROBLEM_UNSUPPORTED = "Unsupported file type. Upload a PDF, PNG, JPG, WEBP or plain-text file."
PROBLEM_TOO_LARGE = "The file is larger than 15 MB. Upload a smaller file or a photo of the document."
PROBLEM_MISSING = "The file could not be found. Upload it again."
PROBLEM_CORRUPT_PDF = "This PDF could not be opened. It may be damaged; export it again or upload a photo."
PROBLEM_ENCRYPTED_PDF = "This PDF is password-protected. Remove the password and upload it again."
PROBLEM_EMPTY_PDF = "This PDF has no pages."
PROBLEM_BAD_IMAGE = "This image could not be opened. Save it as JPEG or PNG and try again."
PROBLEM_EMPTY_TEXT = "The file is empty."
PROBLEM_NO_TEXT = "No readable text was found. Try a sharper, well-lit photo or a clearer scan."
PROBLEM_NO_ENGINE = ("No OCR engine is available on this server, so scanned pages and photos cannot be read. "
                     "Type the details in instead.")
PROBLEM_OFF = "OCR is switched off on this server. Type the details in instead."
PROBLEM_FAILED = "The document could not be read. Try again with a clearer file."

NOTE_ARABIC = ("Arabic words are unreliable with the local reader; digits were kept. Use the cloud reader "
               "(with consent) or type Arabic details in.")
NOTE_ARABIC_MAYBE = ("If this document is in Arabic, the local OCR engine cannot read Arabic words; digits were kept. "
                     "Use cloud OCR (with consent) or type the details.")
NOTE_REMOTE_NEEDS_CONSENT ="The cloud reader was not used because you have not consented to sending this file."
NOTE_REMOTE_UNAVAILABLE = "The cloud reader is not configured on this server; the local reader was used."
NOTE_PAGES_TRUNCATED = "Only the first {n} pages were read."


# --------------------------------------------------------------------------------------------------
# Data shapes (contract)
# --------------------------------------------------------------------------------------------------

@dataclass
class OcrLine:
    text: str
    confidence: float                       # 0..1 (1.0 for text-layer lines)
    page: int                               # 1-based
    bbox: Optional[tuple[float, float, float, float]]   # x0,y0,x1,y1 in page pixels/points


@dataclass
class OcrResult:
    text: str                               # full text, lines joined with "\n", pages separated by "\f"
    lines: list[OcrLine]
    confidence: float                       # mean line confidence, 0..1
    provider: str                           # "text_layer" | "rapidocr" | "docai" | "tesseract" | "none"
    method: str                             # "text_layer" | "ocr" | "mixed" | "none"
    pages: int
    problem: Optional[str]                  # user-facing, plain English, no file contents
    language_hint: str                      # "en" | "ar" | "mixed" | "unknown"
    notes: list[str] = field(default_factory=list)   # user-facing hints that are not failures


def _failure(problem: str, *, provider: str = "none", method: str = "none", pages: int = 0,
             notes: Optional[list[str]] = None) -> OcrResult:
    return OcrResult("", [], 0.0, provider, method, pages, problem, "unknown", list(notes or []))


# --------------------------------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------------------------------

@runtime_checkable
class OcrProvider(Protocol):
    name: str
    remote: bool

    def available(self) -> bool: ...

    def read_image(self, image: Any, page: int) -> list[OcrLine]:
        """Raw recognised fragments (one per detected box) for a prepared RGB PIL image."""
        ...


def _quad_bbox(quad) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def _clamp(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


class RapidOcrProvider:
    """Bundled ONNX models (``rapidocr_onnxruntime``). One engine, created lazily, guarded by a lock."""

    name = "rapidocr"
    remote = False

    def __init__(self) -> None:
        self._engine: Any = None
        self._lock = threading.Lock()
        self._import_ok: Optional[bool] = None

    def available(self) -> bool:
        if self._import_ok is None:
            try:
                import rapidocr_onnxruntime  # noqa: F401
                self._import_ok = True
            except Exception:
                self._import_ok = False
        return self._import_ok

    def _get_engine(self):
        with self._lock:
            if self._engine is None:
                from rapidocr_onnxruntime import RapidOCR
                started = time.perf_counter()
                self._engine = RapidOCR()
                log.info("ocr_engine_loaded provider=%s seconds=%.2f", self.name, time.perf_counter() - started)
            return self._engine

    def read_image(self, image: Any, page: int) -> list[OcrLine]:
        import numpy as np
        engine = self._get_engine()
        array = np.asarray(image.convert("RGB"))
        with self._lock:                                  # one inference session shared by worker threads
            out = engine(array, use_cls=True)
        results = out[0] if isinstance(out, tuple) else out
        lines: list[OcrLine] = []
        for row in results or []:
            quad, text, conf = row[0], str(row[1]).strip(), row[2]
            if text:
                lines.append(OcrLine(text, _clamp(conf), page, _quad_bbox(quad)))
        return lines


class TesseractProvider:
    """Local ``tesseract`` binary through ``pytesseract``; English + Arabic when the packs are installed."""

    name = "tesseract"
    remote = False

    def __init__(self) -> None:
        self._languages: Optional[str] = None
        self._lock = threading.Lock()

    def command(self) -> Optional[str]:
        cmd = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
        if cmd and (Path(cmd).exists() or shutil.which(cmd)):
            return cmd
        return None

    def available(self) -> bool:
        if not self.command():
            return False
        try:
            import pytesseract  # noqa: F401
            return True
        except Exception:
            return False

    def _langs(self, pytesseract) -> str:
        if self._languages is None:
            try:
                installed = set(pytesseract.get_languages(config=""))
            except Exception:
                installed = set()
            self._languages = "eng+ara" if "ara" in installed else "eng"
        return self._languages

    def read_image(self, image: Any, page: int) -> list[OcrLine]:
        import pytesseract
        cmd = self.command()
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        with self._lock:
            data = pytesseract.image_to_data(image.convert("RGB"), lang=self._langs(pytesseract),
                                             output_type=pytesseract.Output.DICT)
        groups: dict[tuple, list[tuple[str, float, tuple[float, float, float, float]]]] = {}
        for i, word in enumerate(data.get("text", [])):
            word = str(word).strip()
            conf = float(data["conf"][i]) if str(data["conf"][i]) not in ("", "-1") else -1.0
            if not word or conf < 0:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            x, y, w, h = (float(data[k][i]) for k in ("left", "top", "width", "height"))
            groups.setdefault(key, []).append((word, conf / 100.0, (x, y, x + w, y + h)))
        lines: list[OcrLine] = []
        for words in groups.values():
            text = " ".join(w for w, _, _ in words)
            conf = sum(c for _, c, _ in words) / len(words)
            bbox = (min(b[0] for _, _, b in words), min(b[1] for _, _, b in words),
                    max(b[2] for _, _, b in words), max(b[3] for _, _, b in words))
            lines.append(OcrLine(text, _clamp(conf), page, bbox))
        return lines


class DocumentAIProvider:
    """Google Document AI OCR. Remote: used only with explicit consent and full configuration."""

    name = "docai"
    remote = True

    REQUIRED_ENV = ("DOCAI_PROJECT", "DOCAI_LOCATION", "DOCAI_PROCESSOR")

    def __init__(self) -> None:
        self._client: Any = None
        self._lock = threading.Lock()

    def configured(self) -> bool:
        if not all(os.getenv(k) for k in self.REQUIRED_ENV):
            return False
        return bool(os.getenv("GOOGLE_APPLICATION_CREDENTIALS") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON"))

    def available(self) -> bool:
        if not self.configured():
            return False
        try:
            from google.cloud import documentai  # noqa: F401
            return True
        except Exception:
            return False

    def _get_client(self):
        with self._lock:
            if self._client is None:
                from google.api_core.client_options import ClientOptions
                from google.cloud import documentai
                location = os.environ["DOCAI_LOCATION"]
                options = ClientOptions(api_endpoint=f"{location}-documentai.googleapis.com")
                credentials = None
                raw = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
                if raw:
                    from google.oauth2 import service_account
                    credentials = service_account.Credentials.from_service_account_info(json.loads(raw))
                self._client = documentai.DocumentProcessorServiceClient(client_options=options,
                                                                        credentials=credentials)
            return self._client

    def read_image(self, image: Any, page: int) -> list[OcrLine]:
        from google.cloud import documentai
        client = self._get_client()
        name = client.processor_path(os.environ["DOCAI_PROJECT"], os.environ["DOCAI_LOCATION"],
                                     os.environ["DOCAI_PROCESSOR"])
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        request = documentai.ProcessRequest(
            name=name, raw_document=documentai.RawDocument(content=buffer.getvalue(), mime_type="image/png"))
        document = client.process_document(request=request).document
        return self.lines_from_document(document, page)

    @staticmethod
    def lines_from_document(document: Any, page: int) -> list[OcrLine]:
        """Map ``document.pages[].lines`` (or tokens when a page has no lines) to ``OcrLine``."""
        full_text = getattr(document, "text", "") or ""
        out: list[OcrLine] = []
        for doc_page in getattr(document, "pages", []) or []:
            dim = getattr(doc_page, "dimension", None)
            width = float(getattr(dim, "width", 0) or 0) or 1.0
            height = float(getattr(dim, "height", 0) or 0) or 1.0
            elements = list(getattr(doc_page, "lines", []) or []) or list(getattr(doc_page, "tokens", []) or [])
            for element in elements:
                layout = getattr(element, "layout", None)
                if layout is None:
                    continue
                pieces = []
                anchor = getattr(layout, "text_anchor", None)
                for segment in getattr(anchor, "text_segments", []) or []:
                    start = int(getattr(segment, "start_index", 0) or 0)
                    end = int(getattr(segment, "end_index", 0) or 0)
                    pieces.append(full_text[start:end])
                text = "".join(pieces).strip()
                if not text:
                    continue
                bbox = None
                poly = getattr(layout, "bounding_poly", None)
                verts = list(getattr(poly, "normalized_vertices", []) or [])
                if verts:
                    xs = [float(getattr(v, "x", 0) or 0) * width for v in verts]
                    ys = [float(getattr(v, "y", 0) or 0) * height for v in verts]
                    bbox = (min(xs), min(ys), max(xs), max(ys))
                else:
                    verts = list(getattr(poly, "vertices", []) or [])
                    if verts:
                        bbox = _quad_bbox([(getattr(v, "x", 0) or 0, getattr(v, "y", 0) or 0) for v in verts])
                out.append(OcrLine(text, _clamp(getattr(layout, "confidence", 1.0)), page, bbox))
        return out


# --------------------------------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------------------------------

_PROVIDERS: dict[str, Any] = {}
_OVERRIDE: Any = None
_OVERRIDE_SET = False
_SETUP = threading.Lock()


def _instance(name: str) -> Any:
    with _SETUP:
        if name not in _PROVIDERS:
            _PROVIDERS[name] = {"rapidocr": RapidOcrProvider, "docai": DocumentAIProvider,
                                "tesseract": TesseractProvider}[name]()
        return _PROVIDERS[name]


def _mode() -> str:
    mode = (os.getenv("QATARONE_OCR") or "auto").strip().lower()
    return mode if mode in ("auto", "rapidocr", "docai", "tesseract", "off") else "auto"


def _available(provider: Any) -> bool:
    try:
        return bool(provider.available())
    except Exception:
        return False


def set_provider(provider: Any) -> None:
    """Inject a provider (tests), or ``None`` to go back to environment-based detection."""
    global _OVERRIDE, _OVERRIDE_SET
    with _SETUP:
        _OVERRIDE, _OVERRIDE_SET = provider, provider is not None


def get_provider(*, consent_remote: bool = False) -> Any:
    """The provider ``read_document`` would use for OCR, or ``None``."""
    return _resolve(consent_remote)[0]


def _local_chain() -> list[Any]:
    return [_instance("rapidocr"), _instance("tesseract")]


def _resolve(consent_remote: bool) -> tuple[Any, list[str], Optional[str]]:
    """Pick the provider. Returns ``(provider or None, notes, problem_if_none)``."""
    notes: list[str] = []
    mode = _mode()
    if _OVERRIDE_SET:
        # an injected remote provider that may not be used falls back to whatever the environment allows
        candidates = [_OVERRIDE] + (_local_chain() if getattr(_OVERRIDE, "remote", False) else [])
    elif mode == "off":
        return None, notes, PROBLEM_OFF
    elif mode == "auto":
        candidates = _local_chain()
    elif mode == "docai":
        candidates = [_instance("docai")] + _local_chain()
    else:
        candidates = [_instance(mode)]
    for provider in candidates:
        if getattr(provider, "remote", False) and not consent_remote:
            notes.append(NOTE_REMOTE_NEEDS_CONSENT)
            continue
        if not _available(provider):
            if getattr(provider, "remote", False):
                notes.append(NOTE_REMOTE_UNAVAILABLE)
            continue
        return provider, notes, None
    return None, notes, PROBLEM_NO_ENGINE


def providers_status() -> list[dict]:
    status = []
    for name in ("rapidocr", "docai", "tesseract"):
        provider = _instance(name)
        if name == "rapidocr":
            note = "Local, bundled models. Latin text and digits; Arabic words are not reliable."
        elif name == "docai":
            note = ("Remote (Google Document AI). Requires DOCAI_PROJECT, DOCAI_LOCATION, DOCAI_PROCESSOR, "
                    "Google credentials and the google-cloud-documentai package. Used only with consent.")
        else:
            note = "Local tesseract binary (eng+ara) through pytesseract."
        status.append({"name": name, "available": _available(provider), "remote": bool(provider.remote), "note": note})
    status.append({"name": "none", "available": True, "remote": False,
                   "note": f"Mode: {_mode()}. Text-layer PDFs and text files never need OCR."})
    return status


# --------------------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------------------

_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def _is_arabic(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _ARABIC_RANGES)


def language_hint(text: str) -> str:
    """``ar`` when >= 30% of letters are Arabic script, ``mixed`` when both scripts matter, ``en`` for Latin."""
    arabic = latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if _is_arabic(ch):
            arabic += 1
        elif unicodedata.category(ch).startswith("L"):
            latin += 1
    letters = arabic + latin
    if letters == 0:
        return "unknown"
    ar_ratio = arabic / letters
    if ar_ratio >= 0.3:
        return "mixed" if latin / letters >= 0.3 else "ar"
    if arabic and ar_ratio >= 0.05:
        return "mixed"
    return "en"


_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_VOWELS = set("aeiouyAEIOUY")


def _garbled_word(word: str) -> bool:
    """A Latin token the OCR model would not produce for real English: no vowel, a long consonant run, or capitals
    in the middle of a lower-case word (``slpwVl``, ``arwiJl``). All-caps words (``KAHRAMAA``) are fine."""
    if not any(ch in _VOWELS for ch in word):
        return True
    if re.search(r"[^aeiouyAEIOUY]{5,}", word):
        return True
    if not word.isupper() and re.search(r"[a-z][A-Z]", word):
        return True
    return False


def looks_garbled(lines: list[OcrLine]) -> bool:
    """Weak local OCR output that is mostly non-words: the Latin model's rendering of Arabic script.

    Conservative: needs mean confidence below the retry threshold AND at least half of the 3+ letter tokens to be
    garbage (or no letters at all), so clean English at any confidence never triggers it."""
    if not lines or _mean_conf(lines) >= RETRY_MIN_CONF:
        return False
    words = _WORD_RE.findall(" ".join(l.text for l in lines))
    if not words:
        return True                       # digits and punctuation only: Latin letters simply were not found
    garbled = sum(1 for w in words if _garbled_word(w))
    return garbled >= 2 and garbled / len(words) >= 0.5


def arabic_note(lines: list[OcrLine], hint: str, provider: Any) -> Optional[str]:
    """The Arabic limitation note for a local (RapidOCR) result, or None."""
    if provider is None or getattr(provider, "name", "") != "rapidocr":
        return None
    if hint in ("ar", "mixed"):
        return NOTE_ARABIC
    if looks_garbled(lines) or (hint == "unknown" and lines and _mean_conf(lines) < RETRY_MIN_CONF):
        return NOTE_ARABIC_MAYBE
    return None


def merge_lines(fragments: list[OcrLine]) -> list[OcrLine]:
    """Reading order: top-to-bottom, then left-to-right. Boxes whose vertical overlap exceeds 50% of the
    smaller box are the same line and are joined with a single space."""
    boxed = [f for f in fragments if f.bbox is not None and f.text.strip()]
    unboxed = [f for f in fragments if f.bbox is None and f.text.strip()]
    rows: list[list[OcrLine]] = []
    for frag in sorted(boxed, key=lambda f: ((f.bbox[1] + f.bbox[3]) / 2, f.bbox[0])):
        placed = False
        for row in rows:
            top = min(f.bbox[1] for f in row)
            bottom = max(f.bbox[3] for f in row)
            overlap = min(bottom, frag.bbox[3]) - max(top, frag.bbox[1])
            smaller = max(1e-6, min(bottom - top, frag.bbox[3] - frag.bbox[1]))
            if overlap / smaller > 0.5:
                row.append(frag)
                placed = True
                break
        if not placed:
            rows.append([frag])
    out: list[OcrLine] = []
    for row in rows:
        row.sort(key=lambda f: f.bbox[0])
        text = " ".join(f.text.strip() for f in row)
        conf = sum(f.confidence for f in row) / len(row)
        bbox = (min(f.bbox[0] for f in row), min(f.bbox[1] for f in row),
                max(f.bbox[2] for f in row), max(f.bbox[3] for f in row))
        out.append(OcrLine(text, round(conf, 4), row[0].page, bbox))
    out.sort(key=lambda l: ((l.bbox[1] + l.bbox[3]) / 2, l.bbox[0]))
    return out + [OcrLine(f.text.strip(), f.confidence, f.page, None) for f in unboxed]


def _mean_conf(lines: list[OcrLine]) -> float:
    return round(sum(l.confidence for l in lines) / len(lines), 4) if lines else 0.0


# --------------------------------------------------------------------------------------------------
# Image handling
# --------------------------------------------------------------------------------------------------

def prepare_image(image: Any) -> Any:
    """EXIF orientation applied, RGB, longest side at most ``MAX_SIDE`` px."""
    from PIL import Image, ImageOps
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("image too large")
    image = ImageOps.exif_transpose(image) or image
    image = image.convert("RGB")
    longest = max(image.size)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.LANCZOS)
    return image


def _score(lines: list[OcrLine]) -> float:
    return sum(l.confidence for l in lines)


def _weak(lines: list[OcrLine]) -> bool:
    return len(lines) < RETRY_MIN_LINES or _mean_conf(lines) < RETRY_MIN_CONF


def ocr_image(provider: Any, image: Any, page: int) -> list[OcrLine]:
    """OCR one prepared image. Weak results trigger a retry at 90/180/270 degrees; the best wins."""
    started = time.perf_counter()
    best = merge_lines(provider.read_image(image, page))
    rotations_tried = 0
    if _weak(best):
        for angle in ROTATIONS:
            rotations_tried += 1
            rotated = image.rotate(angle, expand=True)
            candidate = merge_lines(provider.read_image(rotated, page))
            if _score(candidate) > _score(best):
                best = candidate
            if not _weak(best):
                break
    log.info("ocr_page provider=%s page=%d lines=%d confidence=%.3f rotations=%d seconds=%.2f",
             provider.name, page, len(best), _mean_conf(best), rotations_tried, time.perf_counter() - started)
    return best


# --------------------------------------------------------------------------------------------------
# PDF handling
# --------------------------------------------------------------------------------------------------

def _text_layer_lines(page: Any, number: int) -> list[OcrLine]:
    lines: list[OcrLine] = []
    layout = page.get_text("dict")
    for block in layout.get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if not text:
                continue
            bbox = line.get("bbox")
            lines.append(OcrLine(text, 1.0, number, tuple(float(v) for v in bbox) if bbox else None))
    lines.sort(key=lambda l: ((l.bbox[1] + l.bbox[3]) / 2, l.bbox[0]) if l.bbox else (0.0, 0.0))
    return lines


def _is_scanned(page: Any) -> bool:
    try:
        return len(page.get_text().strip()) < SCANNED_TEXT_CHARS and bool(page.get_images())
    except Exception:
        return False


def _page_image(page: Any) -> Any:
    from PIL import Image
    pix = page.get_pixmap(dpi=RASTER_DPI)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    image.load()
    return image


def _read_pdf(path: Path, consent_remote: bool, max_pages: int) -> OcrResult:
    import pymupdf
    try:
        doc = pymupdf.open(str(path))
    except Exception:
        return _failure(PROBLEM_CORRUPT_PDF)
    try:
        if doc.is_encrypted and not doc.authenticate(""):
            return _failure(PROBLEM_ENCRYPTED_PDF)
        total = doc.page_count
        if total == 0:
            return _failure(PROBLEM_EMPTY_PDF)
        notes: list[str] = []
        limit = max(1, int(max_pages))
        if total > limit:
            notes.append(NOTE_PAGES_TRUNCATED.format(n=limit))
        provider: Any = None
        provider_resolved = False
        no_engine_problem: Optional[str] = None
        all_lines: list[OcrLine] = []
        page_texts: list[str] = []
        used_text_layer = used_ocr = False
        scanned_unread = 0
        for index in range(min(total, limit)):
            try:
                page = doc[index]
                if _is_scanned(page):
                    if not provider_resolved:
                        provider, extra, no_engine_problem = _resolve(consent_remote)
                        notes.extend(extra)
                        provider_resolved = True
                    if provider is None:
                        scanned_unread += 1
                        page_texts.append("")
                        continue
                    lines = ocr_image(provider, prepare_image(_page_image(page)), index + 1)
                    used_ocr = True
                else:
                    lines = _text_layer_lines(page, index + 1)
                    if lines:
                        used_text_layer = True
            except Exception as exc:
                log.warning("ocr_pdf_page_failed page=%d reason=%s", index + 1, type(exc).__name__)
                lines = []
            all_lines.extend(lines)
            page_texts.append("\n".join(l.text for l in lines))
        pages_read = min(total, limit)
        text = "\f".join(page_texts).strip("\f")
        if used_ocr and used_text_layer:
            method = "mixed"
        elif used_ocr:
            method = "ocr"
        elif used_text_layer:
            method = "text_layer"
        else:
            method = "none"
        provider_name = provider.name if (used_ocr and provider is not None) else ("text_layer" if used_text_layer else "none")
        if scanned_unread and not all_lines:
            return _failure(no_engine_problem or PROBLEM_NO_ENGINE, pages=pages_read, notes=notes)
        if scanned_unread:
            notes.append(no_engine_problem or PROBLEM_NO_ENGINE)
        hint = language_hint(text)
        note = arabic_note([l for l in all_lines if l.confidence < 1.0], hint, provider) if used_ocr else None
        if note:
            notes.append(note)
        problem = None if all_lines else PROBLEM_NO_TEXT
        confidence = _mean_conf(all_lines)
        log.info("ocr_document kind=pdf method=%s provider=%s pages=%d lines=%d confidence=%.3f",
                 method, provider_name, pages_read, len(all_lines), confidence)
        return OcrResult(text, all_lines, confidence, provider_name, method, pages_read, problem,
                         hint if all_lines else "unknown", notes)
    except Exception as exc:
        log.warning("ocr_pdf_failed reason=%s", type(exc).__name__)
        return _failure(PROBLEM_CORRUPT_PDF)
    finally:
        try:
            doc.close()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------------

def _read_image_file(path: Path, consent_remote: bool) -> OcrResult:
    provider, notes, no_engine_problem = _resolve(consent_remote)
    if provider is None:
        return _failure(no_engine_problem or PROBLEM_NO_ENGINE, pages=1, notes=notes)
    try:
        from PIL import Image
        with Image.open(path) as raw:
            raw.load()
            image = prepare_image(raw)
    except Exception as exc:
        log.info("ocr_image_open_failed reason=%s", type(exc).__name__)
        return _failure(PROBLEM_BAD_IMAGE, provider=provider.name, pages=1, notes=notes)
    try:
        lines = ocr_image(provider, image, 1)
    except Exception as exc:
        log.warning("ocr_failed provider=%s reason=%s", provider.name, type(exc).__name__)
        return _failure(PROBLEM_FAILED, provider=provider.name, method="ocr", pages=1, notes=notes)
    if not lines:
        return OcrResult("", [], 0.0, provider.name, "ocr", 1, PROBLEM_NO_TEXT, "unknown", notes)
    text = "\n".join(l.text for l in lines)
    hint = language_hint(text)
    note = arabic_note(lines, hint, provider)
    if note:
        notes.append(note)
    return OcrResult(text, lines, _mean_conf(lines), provider.name, "ocr", 1, None, hint, notes)


def _read_text_file(path: Path) -> OcrResult:
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig", errors="replace")
    except Exception:
        return _failure(PROBLEM_FAILED)
    lines = [OcrLine(line.rstrip(), 1.0, 1, None) for line in text.splitlines() if line.strip()]
    if not lines:
        return _failure(PROBLEM_EMPTY_TEXT, provider="text_layer", method="text_layer", pages=1)
    joined = "\n".join(l.text for l in lines)
    log.info("ocr_document kind=text method=text_layer lines=%d", len(lines))
    return OcrResult(joined, lines, 1.0, "text_layer", "text_layer", 1, None, language_hint(joined), [])


def read_document(path: str | Path, *, consent_remote: bool = False, max_pages: int = 10) -> OcrResult:
    """Read a file into an ``OcrResult``. Never raises for a bad file; failures come back as ``problem``."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED:
        return _failure(PROBLEM_UNSUPPORTED)
    try:
        size = file_path.stat().st_size
    except OSError:
        return _failure(PROBLEM_MISSING)
    if size > MAX_BYTES:
        return _failure(PROBLEM_TOO_LARGE)
    try:
        if suffix in TEXT_TYPES:
            return _read_text_file(file_path)
        if suffix in PDF_TYPES:
            return _read_pdf(file_path, consent_remote, max_pages)
        return _read_image_file(file_path, consent_remote)
    except Exception as exc:                       # last line of defence: the UI must never crash on a file
        log.warning("ocr_unexpected reason=%s", type(exc).__name__)
        return _failure(PROBLEM_FAILED)
