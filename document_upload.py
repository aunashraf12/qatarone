"""Bounded, local text extraction for documents reviewed by the user."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from pypdf import PdfReader

from agent import redact_sensitive

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 20
MAX_TEXT_CHARS = 12_000
MAX_EXPANDED_BYTES = 20 * 1024 * 1024
SUPPORTED_TYPES = (".pdf", ".docx", ".txt")
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class DocumentError(ValueError):
    """An actionable upload error safe to display without parser details."""


@dataclass(frozen=True)
class DocumentPreview:
    text: str
    truncated: bool
    redacted: bool
    skipped_pages: int = 0


def _pdf_text(data):
    if not data.startswith(b"%PDF-"):
        raise DocumentError("This file is not a readable PDF. Export it as a PDF and try again.")
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise DocumentError("Password-protected PDFs are not supported. Use a non-sensitive, unlocked copy.")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise DocumentError(f"Please upload a PDF with {MAX_PDF_PAGES} pages or fewer.")
    parts, skipped, content_bytes = [], 0, 0
    for page in reader.pages:
        contents = page.get_contents()
        if contents is not None:
            content_bytes += len(contents.get_data())
            if content_bytes > MAX_EXPANDED_BYTES:
                raise DocumentError("This PDF is too complex to read here. Export a shorter text-only copy.")
        text = page.extract_text() or ""
        if not text.strip():
            skipped += 1
        parts.append(text)
    if not any(part.strip() for part in parts):
        raise DocumentError("No readable text was found. Scanned PDFs and images need OCR first; try a text-based PDF or TXT file.")
    return "\n\n".join(parts), skipped


def _docx_text(data):
    with ZipFile(BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 1000 or sum(entry.file_size for entry in entries) > MAX_EXPANDED_BYTES:
            raise DocumentError("This Word document is too large when expanded. Use a shorter document.")
        try:
            entry = archive.getinfo("word/document.xml")
        except KeyError:
            raise DocumentError("This file is not a valid Word .docx document.") from None
        if entry.file_size > 4 * 1024 * 1024:
            raise DocumentError("This Word document contains too much text. Use a shorter document.")
        xml = archive.read(entry)
    # DOCX doesn't require DTDs or entities. Reject them before XML parsing.
    markup = xml.replace(b"\x00", b"").upper()
    if b"<!DOCTYPE" in markup or b"<!ENTITY" in markup:
        raise DocumentError("This Word document uses unsupported XML content. Export it as plain text.")
    root = ElementTree.fromstring(xml)
    paragraphs = []
    for paragraph in root.iter(WORD_NS + "p"):
        parts = []
        for node in paragraph.iter():
            if node.tag == WORD_NS + "t":
                parts.append(node.text or "")
            elif node.tag == WORD_NS + "tab":
                parts.append("\t")
            elif node.tag in (WORD_NS + "br", WORD_NS + "cr"):
                parts.append("\n")
        paragraphs.append("".join(parts))
    return "\n".join(paragraphs), 0


def _plain_text(data):
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        raise DocumentError("Please save the text file using UTF-8 or UTF-16 encoding and try again.") from None
    if "\x00" in text:
        raise DocumentError("This does not appear to be a plain text file. Upload PDF, DOCX or UTF-8 text.")
    return text, 0


def extract_document(filepath):
    """Read one upload; never make a network call or change workflow state."""
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise DocumentError("Supported files are PDF, DOCX and TXT. Images and .doc files are not supported.")
    try:
        with path.open("rb") as file:
            data = file.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise DocumentError("The file is too large. Upload a file no larger than 5 MB.")
        if not data:
            raise DocumentError("The file is empty. Choose a document containing text.")
        reader = {".pdf": _pdf_text, ".docx": _docx_text, ".txt": _plain_text}[suffix]
        text, skipped = reader(data)
    except DocumentError:
        raise
    except (OSError, BadZipFile, ElementTree.ParseError):
        raise DocumentError("The document could not be read. It may be damaged; try exporting a new copy.") from None
    except Exception:
        # Parser exceptions can contain file paths or document contents.
        raise DocumentError("The document could not be read. Try exporting it as a text file.") from None
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()
    if not text:
        raise DocumentError("No readable text was found in this document.")
    redacted = redact_sensitive(text)
    return DocumentPreview(
        text=redacted[:MAX_TEXT_CHARS], truncated=len(redacted) > MAX_TEXT_CHARS,
        redacted=redacted != text, skipped_pages=skipped,
    )


def reviewed_message(preview, draft):
    """Copy a reviewed excerpt into the composer without sending it anywhere."""
    text = (preview or "").strip()
    if not text:
        raise DocumentError("Upload a document and keep some text in the preview first.")
    if len(text) > MAX_TEXT_CHARS:
        raise DocumentError(f"Keep the reviewed excerpt to {MAX_TEXT_CHARS:,} characters or fewer.")
    text = redact_sensitive(text)
    excerpt = "Reviewed document excerpt:\n" + text
    draft = (draft or "").strip()
    # Repeated clicks should not duplicate an already-copied excerpt.
    return draft if excerpt in draft else "\n\n".join(part for part in (draft, excerpt) if part)
