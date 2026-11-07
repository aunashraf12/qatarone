"""SQLite persistence for journeys.

One row per journey, addressed only by the SHA-256 of an unguessable journey
key (a 128-bit random "resume code" held in the user's browser). There is no
listing endpoint and no user table, so one visitor cannot enumerate or read
another visitor's journey. The raw key is never stored.

``QATARONE_DB`` selects the file (default ``data/runtime/qatarone.db``; on a
Hugging Face Space with persistent storage set it to ``/data/qatarone.db``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from typing import Optional

KEY_PATTERN = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
MAX_STATE_BYTES = 2_000_000
MASKED_KINDS = ("qid", "phone")


def _mask(value) -> str:
    value = "" if value is None else str(value)
    return "X" * (len(value) - 4) + value[-4:] if len(value) > 4 else value


def for_storage(state: dict) -> dict:
    """A copy of the state safe to persist: identifiers on confirmed documents are masked (``XXXXXXX1234``),
    no file bytes, and generated-PDF records that point at files which no longer exist are dropped.

    The in-memory ``profile`` keeps the full values for the rest of the session so the official PDF can be filled.
    """
    out = {k: v for k, v in state.items() if k != "journey_key"}
    out["documents"] = deepcopy(state.get("documents", []))
    for doc in out["documents"]:
        doc.pop("bytes", None)
        for f in doc.get("fields", []):
            if f.get("kind") not in MASKED_KINDS or not f.get("value"):
                continue
            f["snippet"] = ""                 # the source line repeats the identifier; it is not shown after ingestion
            if doc.get("status") == "confirmed":
                f["value"] = _mask(f["value"])  # unconfirmed values stay readable so the review table can be finished
    out["forms"] = deepcopy(state.get("forms", {}))
    for instance in out["forms"].values():
        generated = instance.get("generated")
        if generated and not os.path.exists(generated.get("pdf") or ""):
            instance["generated"] = None
    return out


def _scrub_loaded(state: dict) -> dict:
    """Drop stale file paths from a loaded state (temp files do not survive a restart)."""
    for instance in (state.get("forms") or {}).values():
        generated = instance.get("generated")
        if generated and not os.path.exists(generated.get("pdf") or ""):
            instance["generated"] = None
        elif generated:
            generated["previews"] = [p for p in generated.get("previews", []) if os.path.exists(p)]
    for turn in state.get("history") or []:
        content = turn.get("content")
        if isinstance(content, dict) and content.get("path") and not os.path.exists(content["path"]):
            turn["content"] = content.get("alt_text") or "[attached file]"
        elif isinstance(content, list):
            turn["content"] = [c.get("alt_text") or "[attached file]" if isinstance(c, dict) and c.get("path") and not os.path.exists(c["path"]) else c
                               for c in content]
    return state


def db_path() -> Path:
    return Path(os.getenv("QATARONE_DB") or Path(__file__).parent / "data" / "runtime" / "qatarone.db")


def new_key() -> str:
    return secrets.token_urlsafe(16)


def valid_key(key) -> bool:
    return isinstance(key, str) and bool(KEY_PATTERN.match(key))


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS assistant_journeys (
        key_hash TEXT PRIMARY KEY, state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL)""")
    return conn


def save_journey(state: dict) -> bool:
    """Upsert the journey. Returns False (and stores nothing) for an invalid key or oversized state."""
    key = state.get("journey_key")
    if not valid_key(key):
        return False
    # The key is the credential: only its hash is written, and it is stripped from the stored state.
    payload = json.dumps(for_storage(state), ensure_ascii=False, separators=(",", ":"))
    if len(payload.encode("utf-8")) > MAX_STATE_BYTES:
        return False
    now = time.time()
    with closing(_connect()) as conn, conn:
        conn.execute("""INSERT INTO assistant_journeys (key_hash, state, created_at, updated_at) VALUES (?, ?, ?, ?)
                        ON CONFLICT(key_hash) DO UPDATE SET state = excluded.state, updated_at = excluded.updated_at""",
                     (_hash(key), payload, now, now))
    return True


def load_journey(key) -> Optional[dict]:
    if not valid_key(key):
        return None
    with closing(_connect()) as conn:
        row = conn.execute("SELECT state FROM assistant_journeys WHERE key_hash = ?", (_hash(key),)).fetchone()
    if not row:
        return None
    try:
        state = json.loads(row[0])
    except ValueError:
        return None
    if not isinstance(state, dict):
        return None
    state["journey_key"] = key
    return _scrub_loaded(state)


def delete_journey(key) -> bool:
    if not valid_key(key):
        return False
    with closing(_connect()) as conn, conn:
        return conn.execute("DELETE FROM assistant_journeys WHERE key_hash = ?", (_hash(key),)).rowcount > 0
