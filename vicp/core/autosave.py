"""Project autosave: timestamped JSON snapshots on disk with rotation.

An editor hands :meth:`Autosaver.save` the current project payload. Every snapshot
is one plain JSON file named by its UTC save time and a slugified label, so a
directory listing is already ordered by age and no label can escape the folder.
Writes are atomic (a temporary file, then an atomic rename): a crash mid-write
leaves no half-written snapshot behind. After each save only the newest ``keep``
snapshots survive, so the autosave folder never grows without bound.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_NAME_RE = re.compile(r"^(?P<stamp>\d{8}T\d{6}\.\d{6})(?:-(?P<label>[a-z0-9]+(?:-[a-z0-9]+)*))?\.json$")
_STAMP_FORMAT = "%Y%m%dT%H%M%S.%f"
_SUFFIX = ".json"
_SLUG_MAX = 48


def _slugify(label: str) -> str:
    """Lowercase ASCII slug, so a label can only ever add safe characters to a filename."""
    ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", ascii_label.lower()).strip("-")[:_SLUG_MAX].strip("-")


def _stamp(now: float) -> str:
    """Fixed-width UTC timestamp: filenames sort lexicographically by time."""
    return datetime.fromtimestamp(now, UTC).strftime(_STAMP_FORMAT)


def _parse(name: str) -> tuple[float, str] | None:
    """``(created_at, label)`` from a snapshot filename, or None for a file we did not write."""
    match = _NAME_RE.match(name)
    if match is None:
        return None
    created_at = datetime.strptime(match.group("stamp"), _STAMP_FORMAT).replace(tzinfo=UTC).timestamp()
    return created_at, match.group("label") or ""


@dataclass
class Snapshot:
    """One autosave file on disk: where it is, when it was made and how big it is."""

    path: str
    created_at: float
    size_bytes: int
    label: str


class Autosaver:
    """Keeps the newest ``keep`` JSON snapshots of a project in one directory."""

    def __init__(self, directory: str | Path, keep: int = 10, interval_s: float = 60.0) -> None:
        if keep < 1:
            raise ValueError("keep must be at least 1")
        if interval_s < 0:
            raise ValueError("interval_s must not be negative")
        self.directory = Path(directory)
        self.keep = keep
        self.interval_s = interval_s
        self.directory.mkdir(parents=True, exist_ok=True)
        self._last_save: float | None = None

    def save(self, payload: dict[str, Any], label: str = "") -> Snapshot:
        """Write ``payload`` as a new snapshot atomically, then prune old snapshots."""
        self.directory.mkdir(parents=True, exist_ok=True)
        slug = _slugify(label)
        now = time.time()
        if self._last_save is not None and now <= self._last_save:
            now = self._last_save + 1e-6  # a frozen or backwards clock must not reorder snapshots
        path = self._path_for(now, slug)
        while path.exists():  # same microsecond twice: step forward instead of overwriting
            now += 1e-6
            path = self._path_for(now, slug)
        tmp = path.with_name(f".{path.name}.tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)  # atomic: a reader sees the old file or the new one, never a partial one
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        # The filename is the source of truth for list(), so read the timestamp back from it
        # instead of keeping the unrounded float: save() and list() must report the same Snapshot.
        created_at, stored_label = _parse(path.name) or (now, slug)
        self._last_save = created_at
        self._rotate()
        return Snapshot(path=str(path), created_at=created_at, size_bytes=path.stat().st_size, label=stored_label)

    def latest(self) -> Snapshot | None:
        """The newest snapshot, or None when there is none."""
        snapshots = self.list()
        return snapshots[0] if snapshots else None

    def list(self) -> list[Snapshot]:
        """Every snapshot we wrote, newest first."""
        snapshots: list[Snapshot] = []
        for path in self.directory.glob(f"*{_SUFFIX}"):
            parsed = _parse(path.name)
            if parsed is None or not path.is_file():
                continue
            created_at, label = parsed
            snapshots.append(
                Snapshot(path=str(path), created_at=created_at, size_bytes=path.stat().st_size, label=label)
            )
        return sorted(snapshots, key=lambda snap: (snap.created_at, snap.path), reverse=True)

    def restore(self, snapshot: Snapshot | None = None) -> dict[str, Any]:
        """The payload of ``snapshot`` (or of the latest one); {} when there is nothing usable."""
        target = snapshot or self.latest()
        if target is None:
            return {}
        try:
            data = json.loads(Path(target.path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def should_save(self, now: float) -> bool:
        """Whether ``interval_s`` has passed since the last save (a clock going back also saves)."""
        return self._last_save is None or now < self._last_save or now - self._last_save >= self.interval_s

    def clear(self) -> int:
        """Delete every snapshot and return how many files were removed."""
        snapshots = self.list()
        for snapshot in snapshots:
            Path(snapshot.path).unlink(missing_ok=True)
        self._last_save = None
        return len(snapshots)

    def _path_for(self, now: float, slug: str) -> Path:
        """Timestamped filename inside the snapshot directory (never user-controlled)."""
        stamp = _stamp(now)
        return self.directory / f"{stamp}-{slug}{_SUFFIX}" if slug else self.directory / f"{stamp}{_SUFFIX}"

    def _rotate(self) -> None:
        """Drop snapshots older than the newest ``keep``."""
        for old in self.list()[self.keep :]:
            Path(old.path).unlink(missing_ok=True)
