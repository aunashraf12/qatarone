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
from pathlib import Path
from typing import Optional

KEY_PATTERN = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
MAX_STATE_BYTES = 2_000_000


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
    payload = json.dumps({k: v for k, v in state.items() if k != "journey_key"}, ensure_ascii=False, separators=(",", ":"))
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
    return state


def delete_journey(key) -> bool:
    if not valid_key(key):
        return False
    with closing(_connect()) as conn, conn:
        return conn.execute("DELETE FROM assistant_journeys WHERE key_hash = ?", (_hash(key),)).rowcount > 0
