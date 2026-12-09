"""Structured job progress events for the dashboard and Backlot.

Every job reports through :class:`JobEvent` records - started, progress, log, completed,
failed, cancelled - and :class:`JobEventLog` stores them as JSON lines (one event per
line, appended atomically) so the dashboard can tail a job live and Backlot can replay
its history. Reads are tolerant: a corrupt or truncated line (a crash mid-write) is
skipped, and a missing file is an empty log.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = ["KINDS", "JobEvent", "JobEventLog", "event", "from_dict", "to_dict"]

KINDS: Final = ("started", "progress", "log", "completed", "failed", "cancelled")


@dataclass
class JobEvent:
    """One structured job progress event.

    Attributes:
        job_id: Job the event belongs to.
        kind: One of :data:`KINDS`.
        progress: Completion fraction in [0, 1].
        message: Human-readable line for the dashboard.
        at: POSIX timestamp in seconds.
        payload: Extra structured data for the dashboard or Backlot.
    """

    job_id: str
    kind: str
    progress: float = 0.0
    message: str = ""
    at: float = field(default_factory=time.time)
    payload: dict[str, Any] = field(default_factory=dict)


def _clamp01(value: float) -> float:
    """Clamp ``value`` into [0, 1]."""
    return min(max(value, 0.0), 1.0)


def event(
    job_id: str,
    kind: str,
    *,
    progress: float = 0.0,
    message: str = "",
    payload: dict[str, Any] | None = None,
    at: float | None = None,
) -> JobEvent:
    """Build a validated :class:`JobEvent`.

    Args:
        job_id: Job the event belongs to.
        kind: One of :data:`KINDS`.
        progress: Completion fraction; values outside [0, 1] are clamped.
        message: Human-readable line for the dashboard.
        payload: Extra structured data; copied, so later mutation of the caller's dict is not seen.
        at: POSIX timestamp; defaults to now.

    Returns:
        The event.

    Raises:
        ValueError: When ``kind`` is not one of :data:`KINDS`.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown job event kind {kind!r}; expected one of {', '.join(KINDS)}")
    return JobEvent(
        job_id=job_id,
        kind=kind,
        progress=_clamp01(progress),
        message=message,
        at=time.time() if at is None else at,
        payload=dict(payload) if payload else {},
    )


def to_dict(e: JobEvent) -> dict[str, Any]:
    """Serialise ``e`` to a JSON-ready mapping."""
    return {
        "job_id": e.job_id,
        "kind": e.kind,
        "progress": e.progress,
        "message": e.message,
        "at": e.at,
        "payload": dict(e.payload),
    }


def from_dict(d: dict[str, Any]) -> JobEvent:
    """Rebuild a :class:`JobEvent` from a mapping written by :func:`to_dict`.

    Optional fields fall back to their defaults and a non-mapping ``payload`` becomes ``{}``.
    ``kind`` is not validated against :data:`KINDS`: a log written by a newer version may carry
    kinds this one does not know, and reading it must not fail.

    Raises:
        ValueError: When ``job_id`` or ``kind`` is missing or not a string, or a numeric field
            cannot be read as a float.
    """
    job_id, kind = d.get("job_id"), d.get("kind")
    if not isinstance(job_id, str) or not isinstance(kind, str):
        raise ValueError("a job event needs a string 'job_id' and 'kind'")
    try:
        progress, at = float(d.get("progress", 0.0)), float(d.get("at", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"a job event has a non-numeric 'progress' or 'at': {exc}") from exc
    payload = d.get("payload")
    return JobEvent(
        job_id=job_id,
        kind=kind,
        progress=_clamp01(progress),
        message=str(d.get("message", "")),
        at=at,
        payload=payload if isinstance(payload, dict) else {},
    )


def _parse_line(line: str) -> JobEvent | None:
    """Decode one JSON-lines record, or ``None`` when the line is corrupt."""
    line = line.strip()
    if not line:
        return None
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return from_dict(data)
    except ValueError:
        return None


class JobEventLog:
    """Append-only JSON-lines log of :class:`JobEvent` records.

    Each append is one ``O_APPEND`` write of one complete line, so concurrent processes cannot
    interleave a record. Corrupt or truncated lines are skipped on read, and a missing file
    reads as an empty log.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, item: JobEvent) -> JobEvent:
        """Append ``item`` as one JSON line, durably, and return it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(to_dict(item), ensure_ascii=False, default=str) + "\n"
        fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            # One write on an O_APPEND descriptor is atomic on POSIX; never split the line.
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return item

    def _events(self) -> Iterator[JobEvent]:
        """Yield every intact event in file order; corrupt lines and a missing file yield nothing."""
        try:
            with self.path.open("r", encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    item = _parse_line(line)
                    if item is not None:
                        yield item
        except OSError:
            return

    def read(self, job_id: str | None = None, limit: int = 1000) -> list[JobEvent]:
        """Return events in file order (oldest first).

        Args:
            job_id: Only events of this job when given.
            limit: Keep at most the newest ``limit`` matching events; ``<= 0`` reads nothing.

        Returns:
            The matching events, newest last. A corrupt line is skipped, never fatal.
        """
        if limit <= 0:
            return []
        kept: deque[JobEvent] = deque(maxlen=limit)
        for item in self._events():
            if job_id is None or item.job_id == job_id:
                kept.append(item)
        return list(kept)

    def since(self, job_id: str, after: float) -> list[JobEvent]:
        """Return events of ``job_id`` strictly newer than timestamp ``after``, oldest first."""
        return [item for item in self._events() if item.job_id == job_id and item.at > after]

    def latest(self, job_id: str) -> JobEvent | None:
        """Return the newest event of ``job_id``, or ``None`` when the job has none."""
        newest = self.read(job_id, limit=1)
        return newest[0] if newest else None

    def clear(self, job_id: str | None = None) -> int:
        """Drop stored events and return how many were removed.

        With ``job_id`` only that job's events go and the rest are rewritten atomically; without
        it the whole log is removed. Corrupt lines are dropped by any rewrite, and a filtered
        clear is meant for a quiet log: an append landing during the rewrite would be lost.
        """
        events = list(self._events())
        kept = [] if job_id is None else [item for item in events if item.job_id != job_id]
        removed = len(events) - len(kept)
        if removed == 0:
            return 0
        if kept:
            text = "".join(json.dumps(to_dict(item), ensure_ascii=False, default=str) + "\n" for item in kept)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.path)
        else:
            self.path.unlink(missing_ok=True)
        return removed
