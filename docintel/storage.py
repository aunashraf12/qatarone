"""Temporary, private document storage.

* Files are stored under a process-private temp directory with random IDs
  (``secrets.token_hex``); the user's filename is never used in a path and is
  only kept, sanitised, for display.
* The type is decided from the file's actual bytes (magic numbers), not its
  extension, and must agree with an allowed extension.
* Nothing here logs file names or contents. Files can be deleted individually
  and stale files are removed after ``TTL_SECONDS``.
"""
from __future__ import annotations

import os
import re
import secrets
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

MAX_FILE_BYTES = 5 * 1024 * 1024
TTL_SECONDS = 60 * 60
ALLOWED = {
    "pdf": (".pdf",),
    "png": (".png",),
    "jpeg": (".jpg", ".jpeg"),
    "docx": (".docx",),
    "txt": (".txt",),
}
ID_RE = re.compile(r"^[0-9a-f]{32}$")


class UploadRejected(ValueError):
    """Safe-to-display reason an upload was refused."""


@dataclass(frozen=True)
class StoredDocument:
    doc_id: str
    kind: str            # pdf | png | jpeg | docx | txt
    display_name: str
    size: int
    path: Path


def sniff(data: bytes) -> Optional[str]:
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"PK\x03\x04"):
        return "docx"
    try:
        text = data[:4096].decode("utf-8-sig")
    except UnicodeDecodeError:
        return "txt" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else None
    return "txt" if "\x00" not in text else None


def safe_display_name(name: str) -> str:
    base = Path(name or "document").name
    base = re.sub(r"[^\w.\- ()؀-ۿ]", "_", base)[:80].strip(" .") or "document"
    return base


class DocumentStore:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="qatarone-docs-"))
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass

    def save(self, data: bytes, original_name: str) -> StoredDocument:
        if not data:
            raise UploadRejected("The file is empty.")
        if len(data) > MAX_FILE_BYTES:
            raise UploadRejected("The file is too large. Upload a file no larger than 5 MB.")
        kind = sniff(data)
        suffix = Path(original_name or "").suffix.lower()
        if kind is None or suffix not in ALLOWED.get(kind, ()):
            raise UploadRejected("Upload a PDF, PNG, JPEG, DOCX or TXT file whose contents match its extension.")
        self.cleanup_stale()
        doc_id = secrets.token_hex(16)
        path = self._path(doc_id, kind)
        with open(path, "xb") as handle:  # never overwrite
            handle.write(data)
        return StoredDocument(doc_id, kind, safe_display_name(original_name), len(data), path)

    def save_file(self, filepath: str) -> StoredDocument:
        path = Path(filepath)
        with path.open("rb") as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
        return self.save(data, path.name)

    def read(self, doc_id: str, kind: str) -> bytes:
        return self._path(doc_id, kind).read_bytes()

    def delete(self, doc_id: str, kind: Optional[str] = None) -> bool:
        if not ID_RE.match(doc_id or ""):
            return False
        removed = False
        for path in self.root.glob(f"{doc_id}.*"):
            path.unlink(missing_ok=True)
            removed = True
        return removed

    def cleanup_stale(self, now: Optional[float] = None) -> int:
        now = now or time.time()
        count = 0
        for path in self.root.glob("*.*"):
            try:
                if now - path.stat().st_mtime > TTL_SECONDS:
                    path.unlink(missing_ok=True)
                    count += 1
            except OSError:
                continue
        return count

    def destroy(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _path(self, doc_id: str, kind: str) -> Path:
        if not ID_RE.match(doc_id or "") or kind not in ALLOWED:
            raise UploadRejected("Unknown document.")
        path = (self.root / f"{doc_id}.{kind}").resolve()
        if path.parent != self.root.resolve():
            raise UploadRejected("Unknown document.")
        return path


_STORE: Optional[DocumentStore] = None


def default_store() -> DocumentStore:
    global _STORE
    if _STORE is None:
        _STORE = DocumentStore()
    return _STORE
