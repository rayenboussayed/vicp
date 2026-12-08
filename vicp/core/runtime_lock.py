"""Render runtime lock (OpenMontage #65).

A render runtime choice, once made, is recorded in a small JSON file so that
later stages cannot silently swap to a different runtime (e.g. from a local
renderer to a cloud one) mid-project. :class:`RuntimeLockStore` persists the
lock and exposes :meth:`swap_attempted` so callers can ask "would switching to
``new_runtime`` be allowed?" before doing anything destructive.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class RuntimeLock:
    """A locked render-runtime choice.

    Attributes:
        runtime: Name of the locked runtime (e.g. ``"local"``, ``"cloud"``).
        locked_at: Unix timestamp (seconds) when the lock was taken.
        locked_by: Identity that took the lock (defaults to ``"system"``).
    """

    runtime: str
    locked_at: float
    locked_by: str


def _lock_from_dict(raw: Any) -> RuntimeLock | None:
    if not isinstance(raw, dict):
        return None
    runtime = raw.get("runtime")
    if not isinstance(runtime, str) or not runtime:
        return None
    locked_at_raw = raw.get("locked_at", time.time())
    try:
        locked_at = float(locked_at_raw)
    except (TypeError, ValueError):
        locked_at = time.time()
    locked_by = raw.get("locked_by", "system")
    if not isinstance(locked_by, str) or not locked_by:
        locked_by = "system"
    return RuntimeLock(runtime=runtime, locked_at=locked_at, locked_by=locked_by)


class RuntimeLockStore:
    """JSON-backed store for a single :class:`RuntimeLock`.

    The store holds at most one lock at a time. :meth:`lock` replaces any
    existing lock; :meth:`unlock` clears it. Persistence is a single JSON
    object (or ``null`` when unlocked) written to ``path``.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("null", encoding="utf-8")

    def _read_raw(self) -> Any:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _write_raw(self, value: Any) -> None:
        self.path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")

    def get(self) -> RuntimeLock | None:
        """Return the current lock, or ``None`` when unlocked."""
        return _lock_from_dict(self._read_raw())

    def is_locked(self) -> bool:
        """Return ``True`` when a lock is currently recorded."""
        return self.get() is not None

    def lock(self, runtime: str, by: str = "system") -> RuntimeLock:
        """Record (and persist) a lock on ``runtime`` taken by ``by``."""
        lock = RuntimeLock(runtime=runtime, locked_at=time.time(), locked_by=by)
        self._write_raw(asdict(lock))
        return lock

    def unlock(self) -> None:
        """Clear any recorded lock."""
        self._write_raw(None)

    def swap_attempted(self, new_runtime: str) -> tuple[bool, str]:
        """Report whether swapping to ``new_runtime`` is allowed.

        Returns ``(allowed, reason)``. ``allowed`` is ``False`` when a lock
        already exists for a different runtime; otherwise ``True``.
        """
        current = self.get()
        if current is None:
            return True, "no runtime locked; swap allowed"
        if current.runtime == new_runtime:
            return True, f"runtime already locked to {new_runtime!r}; no swap needed"
        return False, (
            f"runtime locked to {current.runtime!r} by {current.locked_by!r}; cannot swap to {new_runtime!r}"
        )
