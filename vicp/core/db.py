"""SQLite persistence: sessions, the action log, assets, timelines, jobs, custom functions and settings.

One connection in WAL mode guarded by a lock. Every statement is short, so callers may use it from the
event loop or from worker threads. JSON columns hold validated pydantic payloads.

Concurrency model
-----------------
* A single :class:`sqlite3.Connection` is shared by every thread and guarded by one
  :class:`threading.RLock` (see :meth:`Store._all`, :meth:`Store._one`, :meth:`Store._run`).
  Writers hold it only for one short statement, so the event loop never blocks on the DB.
* ``PRAGMA journal_mode=WAL`` lets readers proceed while one connection writes; ``busy_timeout=5000``
  makes a colliding writer wait 5 s instead of failing with ``SQLITE_BUSY``.
* ``PRAGMA foreign_keys=ON`` is set per connection (SQLite defaults it off): deleting a session
  cascades to its actions, assets, timelines and jobs.

Job updates
-----------
:meth:`Store.update_job` writes only the columns in :data:`_JOB_UPDATE_COLUMNS`, each through its
own static parameterized statement (M4): no SQL is ever built from a variable, so a future caller
with user-controlled keys cannot inject anything.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

if TYPE_CHECKING:
    # Runtime import would close the assets -> db -> voices -> assets cycle
    # (voices needs check_name from assets only lazily inside functions).
    from .voices import Voice

# JSON-compatible values stored in SQLite TEXT columns. Pydantic models are
# dumped to JSON on write and parsed back on read, so the DB layer stays
# untyped at the boundary while callers work with validated models.
# Recursive (not Any): objects hold JsonValue, arrays hold JsonValue, leaves
# are JSON scalars. json.loads() still returns Any, so readers cast on the way
# in (see _load); writers accept only this shape at type-check time.
type JsonScalar = str | int | float | bool | None
type JsonValue = dict[str, JsonValue] | list[JsonValue] | JsonScalar

SCHEMA_VERSION = 2
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS actions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
    tool TEXT NOT NULL, params TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT,
    duration_ms REAL NOT NULL, created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS actions_by_session ON actions(session_id, id);
CREATE TABLE IF NOT EXISTS blobs(
    sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL, ext TEXT NOT NULL, kind TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS session_assets(
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, name TEXT NOT NULL,
    sha256 TEXT NOT NULL REFERENCES blobs(sha256), meta TEXT NOT NULL, created_at REAL NOT NULL,
    PRIMARY KEY(session_id, name));
CREATE TABLE IF NOT EXISTS timelines(
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, name TEXT NOT NULL,
    body TEXT NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY(session_id, name));
CREATE TABLE IF NOT EXISTS documents(
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, name TEXT NOT NULL,
    body TEXT NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY(session_id, name));
CREATE TABLE IF NOT EXISTS jobs(
    id TEXT PRIMARY KEY, session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE, pool TEXT NOT NULL,
    kind TEXT NOT NULL, status TEXT NOT NULL, progress REAL NOT NULL, message TEXT NOT NULL,
    params TEXT NOT NULL, result TEXT, error TEXT, created_at REAL NOT NULL, started_at REAL, finished_at REAL);
CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS functions(
    name TEXT PRIMARY KEY, kind TEXT NOT NULL, description TEXT NOT NULL, source TEXT NOT NULL,
    sha256 TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS voices(
    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, model TEXT NOT NULL, sample_path TEXT NOT NULL,
    language TEXT, consent INTEGER NOT NULL, note TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
-- Function-result cache (see vicp/cache.py): JSON-able return values live here
-- keyed by function identity + arguments; anything else stays in process memory.
-- No version bump needed: CREATE TABLE IF NOT EXISTS runs on every Store init.
CREATE TABLE IF NOT EXISTS cache_entries(
    key TEXT PRIMARY KEY, value TEXT NOT NULL, created_at REAL NOT NULL, expires_at REAL NULL);
"""


class NotFoundError(LookupError):
    """A session, asset, timeline, job or function does not exist."""


# M4: update_job() interpolates column names into SET, so only these may be written. The allow-list
# is checked on every call: unknown keys raise ValueError instead of reaching SQL. ``id`` and
# ``created_at`` are immutable by design and therefore absent; ``session_id``/``pool``/``kind`` never
# change after creation.
_JOB_UPDATE_SQL: dict[str, str] = {
    "status": "UPDATE jobs SET status=? WHERE id=?",
    "progress": "UPDATE jobs SET progress=? WHERE id=?",
    "message": "UPDATE jobs SET message=? WHERE id=?",
    "params": "UPDATE jobs SET params=? WHERE id=?",
    "result": "UPDATE jobs SET result=? WHERE id=?",
    "error": "UPDATE jobs SET error=? WHERE id=?",
    "started_at": "UPDATE jobs SET started_at=? WHERE id=?",
    "finished_at": "UPDATE jobs SET finished_at=? WHERE id=?",
}
_JOB_UPDATE_COLUMNS = frozenset(_JOB_UPDATE_SQL)


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINISHED = frozenset({JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED})


class Session(BaseModel):
    id: str
    title: str
    created_at: float
    updated_at: float


class Action(BaseModel):
    id: int
    session_id: str | None
    tool: str
    params: dict[str, Any]
    status: str
    result: Any = None
    error: str | None = None
    duration_ms: float
    created_at: float


class Blob(BaseModel):
    sha256: str
    size: int
    ext: str
    kind: str
    created_at: float


class SessionAsset(BaseModel):
    session_id: str
    name: str
    sha256: str
    size: int
    ext: str
    kind: str
    meta: dict[str, Any]
    created_at: float


class Job(BaseModel):
    id: str
    session_id: str | None
    pool: str
    kind: str
    status: JobStatus
    progress: float
    message: str
    params: dict[str, Any]
    result: Any = None
    error: str | None = None
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None


class Function(BaseModel):
    name: str
    kind: str
    description: str
    source: str
    sha256: str
    created_at: float
    updated_at: float


def _dump(value: JsonValue) -> str:
    """Serialize a JSON-compatible value for a TEXT column."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _load(value: str | None) -> JsonValue:
    """Parse a TEXT column back to JSON; None stays None for nullable fields."""
    return None if value is None else cast("JsonValue", json.loads(value))


class Store:
    """Thread-safe repository over one SQLite file.

    All access goes through :meth:`_all`/:meth:`_one`/:meth:`_run`, which hold ``self._lock`` for the
    single statement they run. ``check_same_thread=False`` is safe only because of that lock.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            # WAL: readers never block on the one writer. foreign_keys: ON is per-connection in
            # SQLite, so set it here or session deletes will not cascade. busy_timeout: wait 5 s
            # on lock contention instead of raising SQLITE_BUSY to a worker thread.
            self._conn.execute("PRAGMA journal_mode=WAL")
            # NORMAL in WAL mode: commits stay atomic and consistent, only a
            # power loss can roll back the last transaction(s). FULL fsyncs per
            # commit (~100ms measured on overlay filesystems), which makes the
            # per-call action log unusable; sessions/blobs are rebuildable
            # content-addressed work product, so NORMAL is the right trade.
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(SCHEMA)
            self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _all(self, sql: str, *args: Any) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def _one(self, sql: str, *args: Any) -> sqlite3.Row | None:
        with self._lock:
            row: sqlite3.Row | None = self._conn.execute(sql, args).fetchone()
            return row

    def _run(self, sql: str, *args: Any) -> int:
        with self._lock:
            return self._conn.execute(sql, args).rowcount

    # sessions -------------------------------------------------------------------------------------
    def create_session(self, title: str) -> Session:
        now = time.time()
        session = Session(id=str(uuid.uuid4()), title=title, created_at=now, updated_at=now)
        self._run("INSERT INTO sessions VALUES(?,?,?,?)", session.id, title, now, now)
        return session

    def get_session(self, session_id: str) -> Session:
        row = self._one("SELECT * FROM sessions WHERE id=?", session_id)
        if row is None:
            raise NotFoundError(f"session {session_id} not found")
        return Session(**dict(row))

    def list_sessions(self, limit: int = 100) -> list[Session]:
        rows = self._all("SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", limit)
        return [Session(**dict(row)) for row in rows]

    def touch_session(self, session_id: str) -> None:
        self._run("UPDATE sessions SET updated_at=? WHERE id=?", time.time(), session_id)

    def delete_session(self, session_id: str) -> None:
        if not self._run("DELETE FROM sessions WHERE id=?", session_id):
            raise NotFoundError(f"session {session_id} not found")

    # action log -----------------------------------------------------------------------------------
    # Tool-call audit trail: one row per MCP/dashboard call with JSON params/result.
    def log_action(
        self,
        session_id: str | None,
        tool: str,
        params: dict[str, JsonValue],
        status: str,
        result: JsonValue,
        error: str | None,
        duration_ms: float,
    ) -> None:
        self._run(
            "INSERT INTO actions(session_id,tool,params,status,result,error,duration_ms,created_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            session_id,
            tool,
            _dump(params),
            status,
            _dump(result),
            error,
            duration_ms,
            time.time(),
        )

    def list_actions(self, session_id: str, limit: int = 50) -> list[Action]:
        rows = self._all("SELECT * FROM actions WHERE session_id=? ORDER BY id DESC LIMIT ?", session_id, limit)
        return [Action(**{**dict(row), "params": _load(row["params"]), "result": _load(row["result"])}) for row in rows]

    # blobs and session assets ---------------------------------------------------------------------
    def put_blob(self, sha256: str, size: int, ext: str, kind: str) -> Blob:
        self._run("INSERT OR IGNORE INTO blobs VALUES(?,?,?,?,?)", sha256, size, ext, kind, time.time())
        return self.get_blob(sha256)

    def get_blob(self, sha256: str) -> Blob:
        row = self._one("SELECT * FROM blobs WHERE sha256=?", sha256)
        if row is None:
            raise NotFoundError(f"blob {sha256} not found")
        return Blob(**dict(row))

    def link_asset(
        self, session_id: str, name: str, sha256: str, meta: dict[str, JsonValue] | None = None
    ) -> SessionAsset:
        self.get_session(session_id)
        self._run(
            "INSERT INTO session_assets VALUES(?,?,?,?,?) ON CONFLICT(session_id,name) DO UPDATE SET "
            "sha256=excluded.sha256, meta=excluded.meta, created_at=excluded.created_at",
            session_id,
            name,
            sha256,
            _dump(meta or {}),
            time.time(),
        )
        self.touch_session(session_id)
        return self.get_asset(session_id, name)

    _ASSET_SQL = (
        "SELECT a.session_id, a.name, a.sha256, a.meta, a.created_at, b.size, b.ext, b.kind "
        "FROM session_assets a JOIN blobs b USING(sha256) WHERE a.session_id=?"
    )

    def get_asset(self, session_id: str, name: str) -> SessionAsset:
        row = self._one(self._ASSET_SQL + " AND a.name=?", session_id, name)
        if row is None:
            raise NotFoundError(f"asset {name!r} not found in session {session_id}")
        return SessionAsset(**{**dict(row), "meta": _load(row["meta"])})

    def list_assets(self, session_id: str) -> list[SessionAsset]:
        rows = self._all(self._ASSET_SQL + " ORDER BY a.created_at", session_id)
        return [SessionAsset(**{**dict(row), "meta": _load(row["meta"])}) for row in rows]

    def orphan_blobs(self) -> list[Blob]:
        rows = self._all("SELECT * FROM blobs WHERE sha256 NOT IN (SELECT sha256 FROM session_assets)")
        return [Blob(**dict(row)) for row in rows]

    def delete_blob(self, sha256: str) -> None:
        self._run("DELETE FROM blobs WHERE sha256=?", sha256)

    # timelines ------------------------------------------------------------------------------------
    # Timeline bodies are validated pydantic dumps (JSON objects); _load stays wider for other TEXT columns.
    def save_timeline(self, session_id: str, name: str, body: dict[str, JsonValue]) -> None:
        self.get_session(session_id)
        self._run(
            "INSERT INTO timelines VALUES(?,?,?,?) ON CONFLICT(session_id,name) DO UPDATE SET "
            "body=excluded.body, updated_at=excluded.updated_at",
            session_id,
            name,
            _dump(body),
            time.time(),
        )
        self.touch_session(session_id)

    def get_timeline(self, session_id: str, name: str) -> dict[str, JsonValue]:
        row = self._one("SELECT body FROM timelines WHERE session_id=? AND name=?", session_id, name)
        if row is None:
            raise NotFoundError(f"timeline {name!r} not found in session {session_id}")
        # Stored timelines are always JSON objects; _load is wider for other TEXT columns.
        return cast("dict[str, JsonValue]", _load(row["body"]))

    def list_timelines(self, session_id: str) -> list[str]:
        rows = self._all("SELECT name FROM timelines WHERE session_id=? ORDER BY name", session_id)
        return [row["name"] for row in rows]

    # documents -------------------------------------------------------------------------------------
    # Generic small editor state (canvas boards, color grades, ...) as named JSON objects.
    def save_document(self, session_id: str, name: str, body: dict[str, JsonValue]) -> None:
        self.get_session(session_id)
        self._run(
            "INSERT INTO documents VALUES(?,?,?,?) ON CONFLICT(session_id,name) DO UPDATE SET "
            "body=excluded.body, updated_at=excluded.updated_at",
            session_id,
            name,
            _dump(body),
            time.time(),
        )
        self.touch_session(session_id)

    def get_document(self, session_id: str, name: str) -> dict[str, JsonValue]:
        row = self._one("SELECT body FROM documents WHERE session_id=? AND name=?", session_id, name)
        if row is None:
            raise NotFoundError(f"document {name!r} not found in session {session_id}")
        return cast("dict[str, JsonValue]", _load(row["body"]))

    def list_documents(self, session_id: str) -> list[str]:
        self.get_session(session_id)  # a typo'd session is an error, not an empty list
        rows = self._all("SELECT name FROM documents WHERE session_id=? ORDER BY name", session_id)
        return [row["name"] for row in rows]

    def delete_document(self, session_id: str, name: str) -> bool:
        """Delete one document; False when there was nothing with that name."""
        removed = self._run("DELETE FROM documents WHERE session_id=? AND name=?", session_id, name) > 0
        self.touch_session(session_id)
        return removed

    # jobs -----------------------------------------------------------------------------------------
    def create_job(self, session_id: str | None, pool: str, kind: str, params: dict[str, JsonValue]) -> Job:
        job_id = str(uuid.uuid4())
        self._run(
            "INSERT INTO jobs(id,session_id,pool,kind,status,progress,message,params,created_at) "
            "VALUES(?,?,?,?,?,0,'',?,?)",
            job_id,
            session_id,
            pool,
            kind,
            JobStatus.QUEUED,
            _dump(params),
            time.time(),
        )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Job:
        row = self._one("SELECT * FROM jobs WHERE id=?", job_id)
        if row is None:
            raise NotFoundError(f"job {job_id} not found")
        return Job(**{**dict(row), "params": _load(row["params"]), "result": _load(row["result"])})

    def list_jobs(self, limit: int = 50, session_id: str | None = None) -> list[Job]:
        # Single SELECT * in created_at order, then row -> Job in one pass: no
        # per-row get_job() round trip (the previous N+1 shape). Same order and
        # same model mapping as get_job().
        if session_id:
            rows = self._all(
                "SELECT * FROM jobs WHERE session_id=? ORDER BY created_at DESC LIMIT ?", session_id, limit
            )
        else:
            rows = self._all("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", limit)
        return [Job(**{**dict(row), "params": _load(row["params"]), "result": _load(row["result"])}) for row in rows]

    def update_job(self, job_id: str, **fields: JsonValue) -> None:
        # M4: one static statement per allow-listed column - SQL never comes from a
        # variable, so a future caller with user-controlled keys cannot inject any.
        # All current callers use status/progress/message/params/started_at/finished_at/result/error.
        unknown = set(fields) - _JOB_UPDATE_COLUMNS
        if unknown:
            raise ValueError(f"refusing to update unknown job columns: {sorted(unknown)}")
        if not fields:
            return
        if "result" in fields:
            fields["result"] = _dump(fields["result"])
        with self._lock:  # one lock and one transaction: a reader never sees a half-updated row
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for column, value in fields.items():
                    self._conn.execute(_JOB_UPDATE_SQL[column], (value, job_id))
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def fail_unfinished_jobs(self, reason: str) -> int:
        """Jobs left queued or running by a previous process can never finish: mark them failed."""
        return self._run(
            "UPDATE jobs SET status=?, error=?, finished_at=? WHERE status IN (?,?)",
            JobStatus.FAILED,
            reason,
            time.time(),
            JobStatus.QUEUED,
            JobStatus.RUNNING,
        )

    # custom functions -----------------------------------------------------------------------------
    def save_function(self, name: str, kind: str, description: str, source: str, sha256: str) -> Function:
        now = time.time()
        self._run(
            "INSERT INTO functions VALUES(?,?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET kind=excluded.kind, "
            "description=excluded.description, source=excluded.source, sha256=excluded.sha256, "
            "updated_at=excluded.updated_at",
            name,
            kind,
            description,
            source,
            sha256,
            now,
            now,
        )
        return self.get_function(name)

    def get_function(self, name: str) -> Function:
        row = self._one("SELECT * FROM functions WHERE name=?", name)
        if row is None:
            raise NotFoundError(f"function {name!r} not found")
        return Function(**dict(row))

    def list_functions(self) -> list[Function]:
        return [Function(**dict(row)) for row in self._all("SELECT * FROM functions ORDER BY name")]

    def delete_function(self, name: str) -> None:
        if not self._run("DELETE FROM functions WHERE name=?", name):
            raise NotFoundError(f"function {name!r} not found")

    # voices ---------------------------------------------------------------------------------------
    @staticmethod
    def _voice_from_row(row: sqlite3.Row) -> Voice:
        """Build a Voice from a voices row, normalizing the INTEGER consent flag."""
        from .voices import Voice

        data = dict(row)
        data["consent"] = bool(data["consent"])
        return Voice(**data)

    def save_voice(self, voice: Voice) -> Voice:
        """Insert or replace a voice record keyed by its id."""
        self._run(
            "INSERT INTO voices VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
            "name=excluded.name, model=excluded.model, sample_path=excluded.sample_path, "
            "language=excluded.language, consent=excluded.consent, note=excluded.note, "
            "created_at=excluded.created_at",
            voice.id,
            voice.name,
            voice.model,
            voice.sample_path,
            voice.language,
            int(voice.consent),
            voice.note,
            voice.created_at,
        )
        return self.get_voice(voice.id)

    def get_voice(self, voice_id: str) -> Voice:
        """Fetch a voice by id or name; both identify the enrollment."""
        row = self._one("SELECT * FROM voices WHERE id=? OR name=?", voice_id, voice_id)
        if row is None:
            raise NotFoundError(f"voice {voice_id!r} not found")
        return self._voice_from_row(row)

    def list_voices(self) -> list[Voice]:
        """All enrolled voices, ordered by name for a stable listing."""
        return [self._voice_from_row(row) for row in self._all("SELECT * FROM voices ORDER BY name")]

    def delete_voice(self, voice_id: str) -> None:
        """Remove a voice record looked up by id or name."""
        if not self._run("DELETE FROM voices WHERE id=? OR name=?", voice_id, voice_id):
            raise NotFoundError(f"voice {voice_id!r} not found")

    # settings -------------------------------------------------------------------------------------
    def get_setting(self, key: str) -> JsonValue:
        """Read a live setting; None when the key was never stored."""
        row = self._one("SELECT value FROM settings WHERE key=?", key)
        return None if row is None else _load(row["value"])

    def set_setting(self, key: str, value: JsonValue) -> None:
        """Persist a live setting shared by every process on this data directory."""
        self._run(
            "INSERT INTO settings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", key, _dump(value)
        )

    # function-result cache ------------------------------------------------------------------
    # Only JSON-able values reach SQLite (TEXT column); the decorator in vicp/cache.py keeps
    # everything else (PIL Images, ndarrays, model objects) in a process-local LRU dict.
    def cache_get(self, key: str, now: float | None = None) -> tuple[bool, JsonValue]:
        """Look up one cache entry; expired or corrupt rows read as a miss and are removed."""
        row = self._one("SELECT value, expires_at FROM cache_entries WHERE key=?", key)
        if row is None:
            return (False, None)
        exp = row["expires_at"]
        at = time.time() if now is None else now
        if exp is not None and exp <= at:
            self._run("DELETE FROM cache_entries WHERE key=?", key)
            return (False, None)
        try:
            return (True, cast("JsonValue", json.loads(row["value"])))
        except ValueError:
            self._run("DELETE FROM cache_entries WHERE key=?", key)
            return (False, None)

    def cache_set(self, key: str, value: JsonValue, expires_at: float | None = None) -> None:
        """Upsert one cache entry, pruning expired rows first so the table cannot grow stale."""
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True)
        now = time.time()
        # One lock for prune + upsert so concurrent writers cannot interleave a stale row back in.
        with self._lock:
            self._conn.execute("DELETE FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            self._conn.execute(
                "INSERT INTO cache_entries(key,value,created_at,expires_at) VALUES(?,?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, created_at=excluded.created_at, "
                "expires_at=excluded.expires_at",
                (key, raw, now, expires_at),
            )

    def cache_invalidate(self, key: str) -> bool:
        """Drop one cache entry; True when a row was actually removed."""
        return self._run("DELETE FROM cache_entries WHERE key=?", key) > 0

    def cache_clear(self, prefix: str | None = None) -> int:
        """Drop cache entries: all of them, or only keys starting with ``prefix``.

        The prefix match uses substr(), not LIKE, so JSON payloads containing % or _
        cannot act as wildcards.
        """
        if prefix is None:
            return self._run("DELETE FROM cache_entries")
        return self._run("DELETE FROM cache_entries WHERE substr(key, 1, ?) = ?", len(prefix), prefix)
