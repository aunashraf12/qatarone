"""Turn a stored document into page/line text with provenance.

Reuses the limits and safety checks of ``document_upload`` (page count, zip
expansion, XML entities). Digital PDFs use their text layer; images go to the
configured ``VisionProvider``. Scanned PDFs cannot be OCR'd here (no page
renderer is installed), which is reported rather than hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import Optional

from document_upload import MAX_EXPANDED_BYTES, MAX_PDF_PAGES, DocumentError, _docx_text, _plain_text

from .storage import StoredDocument
from .vision import UnavailableProvider, VisionProvider


@dataclass
class Line:
    page: int
    number: int
    text: str
    confidence: float = 1.0     # text-layer lines are exact; OCR lines carry engine confidence


@dataclass
class ParsedDocument:
    method: str                 # pdf_text | ocr | docx | txt | none
    lines: list[Line] = field(default_factory=list)
    pages: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def readable(self) -> bool:
        return any(line.text.strip() for line in self.lines)


def _lines_from_text(text: str, page: int, confidence: float = 1.0) -> list[Line]:
    return [Line(page, i, raw.strip(), confidence) for i, raw in enumerate(text.splitlines(), 1) if raw.strip()]


def _pdf(data: bytes) -> ParsedDocument:
    from pypdf import PdfReader
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise DocumentError("Password-protected PDFs are not supported. Use an unlocked copy.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise DocumentError(f"Please upload a PDF with {MAX_PDF_PAGES} pages or fewer.")
    parsed = ParsedDocument(method="pdf_text", pages=len(reader.pages))
    expanded = 0
    for number, page in enumerate(reader.pages, 1):
        contents = page.get_contents()
        if contents is not None:
            expanded += len(contents.get_data())
            if expanded > MAX_EXPANDED_BYTES:
                raise DocumentError("This PDF is too complex to read here.")
        parsed.lines += _lines_from_text(page.extract_text() or "", number)
    if not parsed.readable:
        parsed.method = "none"
        parsed.warnings.append("This PDF has no text layer (it may be scanned). Upload photos of the pages "
                               "as PNG/JPEG for OCR, or enter the details yourself.")
    return parsed


def _image(data: bytes, provider: VisionProvider, consent_remote: bool) -> ParsedDocument:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 40_000_000          # decompression-bomb guard
    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
        with Image.open(BytesIO(data)) as img:
            width, height = img.size
            png = BytesIO()
            img.convert("RGB").save(png, format="PNG")
    except Exception:
        raise DocumentError("The image could not be opened. It may be damaged; try another photo.") from None
    parsed = ParsedDocument(method="ocr", pages=1)
    if width < 300 or height < 200:
        parsed.warnings.append("The image is very small, so text may be unreadable.")
    if provider.remote and not consent_remote:
        parsed.method = "none"
        parsed.warnings.append(f"Not sent to {provider.name}: remote analysis needs your explicit consent.")
        return parsed
    result = provider.ocr(png.getvalue())
    if not result.available:
        parsed.method = "none"
        parsed.warnings.append(result.note)
        return parsed
    parsed.lines = [Line(1, i, l.text, l.confidence) for i, l in enumerate(result.lines, 1) if l.text.strip()]
    if not parsed.readable:
        parsed.warnings.append("No text could be read from this image.")
    return parsed


def parse_document(stored: StoredDocument, data: bytes, provider: Optional[VisionProvider] = None,
                   consent_remote: bool = False) -> ParsedDocument:
    """Never raises parser internals; DocumentError messages are safe to show."""
    provider = provider or UnavailableProvider()
    try:
        if stored.kind == "pdf":
            return _pdf(data)
        if stored.kind in ("png", "jpeg"):
            return _image(data, provider, consent_remote)
        if stored.kind == "docx":
            text, _ = _docx_text(data)
            return ParsedDocument(method="docx", pages=1, lines=_lines_from_text(text, 1))
        text, _ = _plain_text(data)
        return ParsedDocument(method="txt", pages=1, lines=_lines_from_text(text, 1))
    except DocumentError:
        raise
    except Exception:
        raise DocumentError("The document could not be read. It may be damaged; try exporting a new copy.") from None
