"""SQLite persistence for journeys, execution steps, checkpoints and the audit trail.

Access control: a journey ID is random (``token_urlsafe``) *and* every read/write needs
a separate secret access token, of which only a SHA-256 hash is stored. A wrong token
and a missing journey give the same error, so IDs cannot be probed.

Data minimisation: the journey snapshot keeps goals, yes/no facts, completions and
document *metadata* (type, confirmed, expiry date). Chat text, names, ID numbers and
file contents are never stored.

State changes use conditional ``UPDATE ... WHERE state = ?`` so two concurrent requests
cannot both start the same step, and events carry a unique idempotency key.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "runtime" / "qatarone.sqlite3"

MIGRATIONS = [
    """
    CREATE TABLE journeys (
        id TEXT PRIMARY KEY,
        token_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        paused INTEGER NOT NULL DEFAULT 0,
        provider TEXT,
        snapshot TEXT NOT NULL
    );
    CREATE TABLE steps (
        journey_id TEXT NOT NULL REFERENCES journeys(id) ON DELETE CASCADE,
        step_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        task_id TEXT NOT NULL,
        title TEXT NOT NULL,
        service_url TEXT,
        provider TEXT NOT NULL,
        state TEXT NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 0,
        evidence TEXT NOT NULL DEFAULT 'none',
        acknowledged TEXT NOT NULL DEFAULT '[]',
        message TEXT NOT NULL DEFAULT '',
        updated_at TEXT NOT NULL,
        PRIMARY KEY (journey_id, step_id)
    );
    CREATE TABLE checkpoints (
        id TEXT PRIMARY KEY,
        journey_id TEXT NOT NULL REFERENCES journeys(id) ON DELETE CASCADE,
        step_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        message TEXT NOT NULL,
        official_url TEXT,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        resolved_at TEXT
    );
    CREATE TABLE events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        journey_id TEXT NOT NULL REFERENCES journeys(id) ON DELETE CASCADE,
        ts TEXT NOT NULL,
        actor TEXT NOT NULL,
        action TEXT NOT NULL,
        step_id TEXT,
        from_state TEXT,
        to_state TEXT,
        result TEXT NOT NULL,
        evidence TEXT NOT NULL DEFAULT 'none',
        idempotency_key TEXT UNIQUE
    );
    CREATE INDEX events_by_journey ON events(journey_id, id);
    """,
]


class AccessDenied(PermissionError):
    """The journey does not exist or the token is wrong (indistinguishable on purpose)."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Repository:
    def __init__(self, path: Optional[os.PathLike] = None):
        self.path = Path(path or os.getenv("QATARONE_DB") or DEFAULT_DB)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self.migrate()

    # ------------------------------------------------------------------ schema
    def migrate(self) -> int:
        with self._lock:
            self._conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
            row = self._conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
            current = row["v"] or 0
            for version, script in enumerate(MIGRATIONS[current:], current + 1):
                self._conn.executescript("BEGIN;" + script + f"INSERT INTO schema_version VALUES ({version}); COMMIT;")
            return len(MIGRATIONS)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------ journeys
    def create_journey(self, snapshot: dict[str, Any]) -> tuple[str, str]:
        journey_id, token = secrets.token_urlsafe(16), secrets.token_urlsafe(32)
        with self.tx() as db:
            db.execute("INSERT INTO journeys (id, token_hash, created_at, updated_at, snapshot) VALUES (?,?,?,?,?)",
                       (journey_id, _hash(token), now(), now(), json.dumps(snapshot)))
        return journey_id, token

    def authorize(self, journey_id: str, token: str) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM journeys WHERE id = ?", (str(journey_id or ""),)).fetchone()
        if row is None or not token or not hmac.compare_digest(row["token_hash"], _hash(str(token))):
            raise AccessDenied("This saved journey could not be opened.")
        return row

    def load(self, journey_id: str, token: str) -> dict[str, Any]:
        row = self.authorize(journey_id, token)
        return {"id": row["id"], "paused": bool(row["paused"]), "provider": row["provider"],
                "snapshot": json.loads(row["snapshot"]), "updated_at": row["updated_at"]}

    def save_snapshot(self, journey_id: str, token: str, snapshot: dict[str, Any]) -> None:
        self.authorize(journey_id, token)
        with self.tx() as db:
            db.execute("UPDATE journeys SET snapshot = ?, updated_at = ? WHERE id = ?",
                       (json.dumps(snapshot), now(), journey_id))

    def set_paused(self, journey_id: str, paused: bool) -> None:
        with self.tx() as db:
            db.execute("UPDATE journeys SET paused = ?, updated_at = ? WHERE id = ?", (int(paused), now(), journey_id))

    def set_provider(self, journey_id: str, provider: str) -> None:
        with self.tx() as db:
            db.execute("UPDATE journeys SET provider = ?, updated_at = ? WHERE id = ?", (provider, now(), journey_id))

    def delete_journey(self, journey_id: str, token: str) -> None:
        self.authorize(journey_id, token)
        with self.tx() as db:
            db.execute("DELETE FROM journeys WHERE id = ?", (journey_id,))

    # ------------------------------------------------------------------ steps
    def steps(self, journey_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM steps WHERE journey_id = ? ORDER BY position", (journey_id,)).fetchall()
        return [dict(r, acknowledged=json.loads(r["acknowledged"])) for r in rows]

    def step(self, journey_id: str, step_id: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM steps WHERE journey_id = ? AND step_id = ?", (journey_id, step_id)).fetchone()
        return dict(row, acknowledged=json.loads(row["acknowledged"])) if row else None

    def upsert_step(self, journey_id: str, step: dict[str, Any]) -> bool:
        """Insert a step if new. Existing steps are never reset (idempotent re-planning)."""
        with self.tx() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO steps (journey_id, step_id, position, task_id, title, service_url, provider, state,"
                " updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (journey_id, step["step_id"], step["position"], step["task_id"], step["title"], step.get("service_url"),
                 step["provider"], "pending", now()))
            if not cur.rowcount:
                db.execute("UPDATE steps SET position = ? WHERE journey_id = ? AND step_id = ?",
                           (step["position"], journey_id, step["step_id"]))
            return bool(cur.rowcount)

    def compare_and_set(self, journey_id: str, step_id: str, expected: str, target: str, **fields: Any) -> bool:
        """Atomically move a step from ``expected`` to ``target``; False if someone else moved it first."""
        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = [json.dumps(v) if k == "acknowledged" else v for k, v in fields.items()]
        sql = (f"UPDATE steps SET state = ?, updated_at = ?{', ' + assignments if assignments else ''} "
               "WHERE journey_id = ? AND step_id = ? AND state = ?")
        with self.tx() as db:
            return db.execute(sql, [target, now(), *values, journey_id, step_id, expected]).rowcount == 1

    # ------------------------------------------------------------------ checkpoints
    def open_checkpoint(self, journey_id: str, step_id: str, kind: str, message: str, url: Optional[str]) -> str:
        existing = self._conn.execute(
            "SELECT id FROM checkpoints WHERE journey_id = ? AND step_id = ? AND kind = ? AND status = 'open'",
            (journey_id, step_id, kind)).fetchone()
        if existing:
            return existing["id"]
        checkpoint_id = secrets.token_hex(8)
        with self.tx() as db:
            db.execute("INSERT INTO checkpoints (id, journey_id, step_id, kind, message, official_url, status, created_at)"
                       " VALUES (?,?,?,?,?,?, 'open', ?)", (checkpoint_id, journey_id, step_id, kind, message, url, now()))
        return checkpoint_id

    def checkpoints(self, journey_id: str, status: Optional[str] = "open") -> list[dict[str, Any]]:
        sql = "SELECT * FROM checkpoints WHERE journey_id = ?" + (" AND status = ?" if status else "") + " ORDER BY created_at"
        args = (journey_id, status) if status else (journey_id,)
        return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def resolve_checkpoint(self, journey_id: str, checkpoint_id: str, status: str = "acknowledged") -> Optional[dict]:
        with self.tx() as db:
            row = db.execute("SELECT * FROM checkpoints WHERE id = ? AND journey_id = ?", (checkpoint_id, journey_id)).fetchone()
            if row is None or row["status"] != "open":
                return None
            db.execute("UPDATE checkpoints SET status = ?, resolved_at = ? WHERE id = ?", (status, now(), checkpoint_id))
            return dict(row)

    # ------------------------------------------------------------------ audit trail
    def record(self, journey_id: str, actor: str, action: str, result: str, step_id: Optional[str] = None,
               from_state: Optional[str] = None, to_state: Optional[str] = None, evidence: str = "none",
               idempotency_key: Optional[str] = None) -> bool:
        """Append an event. Returns False if this idempotency key was already recorded."""
        try:
            with self.tx() as db:
                db.execute("INSERT INTO events (journey_id, ts, actor, action, step_id, from_state, to_state, result,"
                           " evidence, idempotency_key) VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (journey_id, now(), actor, action, step_id, from_state, to_state, result, evidence, idempotency_key))
            return True
        except sqlite3.IntegrityError:
            return False

    def seen(self, idempotency_key: str) -> bool:
        return self._conn.execute("SELECT 1 FROM events WHERE idempotency_key = ?", (idempotency_key,)).fetchone() is not None

    def events(self, journey_id: str, limit: int = 500) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM events WHERE journey_id = ? ORDER BY id DESC LIMIT ?", (journey_id, limit))
        return [dict(r) for r in rows.fetchall()][::-1]

    def close(self) -> None:
        self._conn.close()


_REPO: Optional[Repository] = None


def default_repository() -> Repository:
    global _REPO
    if _REPO is None:
        _REPO = Repository()
    return _REPO
