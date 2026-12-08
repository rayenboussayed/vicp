"""Version history for project folders (OpenFilm/OpenMontage): snapshots, 3-way merge, list and restore."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_MISSING = object()


def _ordered_keys(base: dict[str, Any], ours: dict[str, Any], theirs: dict[str, Any]) -> list[str]:
    """Every key of the three sides, base order first, then additions from each side."""
    seen: dict[str, None] = {}
    for source in (base, ours, theirs):
        for key in source:
            seen.setdefault(key, None)
    return list(seen)


def _merge_dicts(
    base: dict[str, Any], ours: dict[str, Any], theirs: dict[str, Any], path: str
) -> tuple[dict[str, Any], list[str]]:
    merged: dict[str, Any] = {}
    conflicts: list[str] = []
    for key in _ordered_keys(base, ours, theirs):
        b = base.get(key, _MISSING)
        o = ours.get(key, _MISSING)
        t = theirs.get(key, _MISSING)
        where = f"{path}.{key}" if path else key
        if isinstance(o, dict) and isinstance(t, dict) and (b is _MISSING or isinstance(b, dict)):
            # Both sides still have a mapping here: merge it key by key (a missing
            # base side means both sides added the mapping, so merge from empty).
            sub, sub_conflicts = _merge_dicts(b if isinstance(b, dict) else {}, o, t, where)
            merged[key] = sub
            conflicts.extend(sub_conflicts)
        elif o == t:
            if o is not _MISSING:
                merged[key] = o
        elif o == b:
            if t is not _MISSING:
                merged[key] = t
        elif t == b:
            if o is not _MISSING:
                merged[key] = o
        else:
            conflicts.append(f"conflict at '{where}': kept ours")
            if o is not _MISSING:
                merged[key] = o
    return merged, conflicts


def merge3(base: dict[str, Any], ours: dict[str, Any], theirs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """3-way merge of JSON-like dicts, returning ``(merged, conflicts)``.

    Unchanged on both sides keeps ``base``; a change on one side wins; a key
    changed differently on both sides keeps ``ours`` and is reported in the
    conflict list. Nested dicts merge recursively; lists (and every other
    value) are atomic.
    """
    return _merge_dicts(base, ours, theirs, "")


@dataclass
class VersionSnapshot:
    version: str
    timestamp: float = field(default_factory=time.time)
    files: list[str] = field(default_factory=list)
    summary: str = ""


class VersionStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index = self.root / "versions.json"
        if not self._index.exists():
            self._index.write_text("[]", encoding="utf-8")

    def snapshot(self, version: str, files: list[str | Path], summary: str = "") -> VersionSnapshot:
        vdir = self.root / version
        vdir.mkdir(parents=True, exist_ok=True)
        names: list[str] = []
        for f in files:
            src = Path(f)
            if src.exists():
                shutil.copy2(src, vdir / src.name)
                names.append(src.name)
        snap = VersionSnapshot(version=version, files=names, summary=summary)
        items = self.list_versions()
        items.append(asdict(snap))
        self._index.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")
        return snap

    def list_versions(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self._index.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def restore(self, version: str, dest: str | Path) -> bool:
        vdir = self.root / version
        if not vdir.exists():
            return False
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for f in vdir.iterdir():
            if f.is_file():
                shutil.copy2(f, dest / f.name)
        return True


def list_versions(store: VersionStore) -> list[dict[str, Any]]:
    """Version metadata from ``store``, newest first (ties: latest snapshot first)."""
    versions = list(reversed(store.list_versions()))
    versions.sort(key=lambda v: float(v.get("timestamp") or 0.0), reverse=True)
    return versions


def _version_dir(store: VersionStore, version_id: str) -> Path:
    """``store.root / version_id``, refusing empty ids and path traversal."""
    if not version_id or version_id in {".", ".."} or Path(version_id).name != version_id:
        raise KeyError(version_id)
    return store.root / version_id


def restore_version(store: VersionStore, version_id: str) -> dict[str, Any]:
    """Restore ``version_id`` as a NEW version and return its metadata.

    History is never deleted: the restored files are snapshotted under a fresh
    id (``<version_id>-restored-<stamp>``) and appended to the store index.
    Raises ``KeyError`` for an unknown or unsafe version id.
    """
    vdir = _version_dir(store, version_id)
    if not vdir.is_dir():
        raise KeyError(version_id)
    files: list[str | Path] = sorted(f for f in vdir.iterdir() if f.is_file())
    stamp = time.strftime("%Y%m%d-%H%M%S")
    existing = {str(item.get("version")) for item in store.list_versions()}
    new_id = f"{version_id}-restored-{stamp}"
    n = 1
    while new_id in existing:
        n += 1
        new_id = f"{version_id}-restored-{stamp}-{n}"
    snap = store.snapshot(new_id, files, summary=f"restored from {version_id}")
    return asdict(snap)
