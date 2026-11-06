"""Deterministic JSONL I/O (UTF-8, Arabic kept unescaped, stable key order)."""
from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, List

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("QATARONE_KB_DATA", ROOT / "data"))


def _to_obj(x: Any) -> Any:
    if isinstance(x, BaseModel):
        return x.model_dump(mode="json", exclude_none=False)
    return x


# Files larger than this are stored as <name>.jsonl.gz (keeps every file well under the 10 MB limit above which
# Hugging Face Spaces require Git LFS). Readers accept either form transparently.
GZIP_THRESHOLD = int(os.environ.get("QATARONE_KB_GZIP_THRESHOLD", 5 * 1024 * 1024))


def gz_path(path: Path | str) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".gz")


def data_exists(path: Path | str) -> bool:
    """True if ``path`` or its gzip twin exists."""
    return Path(path).exists() or gz_path(path).exists()


def write_jsonl(path: Path | str, rows: Iterable[Any]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    n = 0
    for r in rows:
        buf.write(json.dumps(_to_obj(r), ensure_ascii=False, sort_keys=False) + "\n")
        n += 1
    data = buf.getvalue().encode("utf-8")
    gz = gz_path(path)
    if len(data) > GZIP_THRESHOLD:
        tmp = gz.with_name(gz.name + ".tmp")
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:  # mtime=0: reproducible bytes
            f.write(data)
        os.replace(tmp, gz)
        if path.exists():
            path.unlink()
    else:
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        if gz.exists():
            gz.unlink()
    return n


def read_jsonl(path: Path | str) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        if gz_path(path).exists():
            path = gz_path(path)
        else:
            return iter(())

    def gen():
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    return gen()


def load_jsonl(path: Path | str) -> List[dict]:
    return list(read_jsonl(path))


def write_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_to_obj(obj), f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
