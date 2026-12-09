"""Library view (OpenMontage #43): every production on disk, live-first.

Pure Python, stdlib only. Scans a root directory for project sub-folders (each
marked by a ``project.json`` or similar marker file) and returns a flat,
sortable, filterable list of :class:`LibraryEntry` records.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "LibraryEntry",
    "delete_production",
    "film_path",
    "filter_by_status",
    "is_safe_name",
    "production_path",
    "rename_production",
    "scan_library",
    "sort_by_recent",
    "to_dict",
]

_MARKER_NAMES = (
    "project.json",
    "project.yaml",
    "project.yml",
    "project.toml",
    "manifest.json",
    "status.json",
    ".project",
)


@dataclass
class LibraryEntry:
    """One production found on disk."""

    project: str
    path: str
    status: str
    updated_at: float
    size_bytes: int


def _marker_for(directory: Path) -> Path | None:
    for name in _MARKER_NAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _read_marker(marker: Path) -> dict[str, Any]:
    if marker.suffix.lower() != ".json":
        return {}
    try:
        raw = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _dir_size(directory: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(directory):
        for name in filenames:
            try:
                total += int((Path(dirpath) / name).stat().st_size)
            except OSError:
                continue
    return total


def scan_library(root: str) -> list[LibraryEntry]:
    """Scan ``root`` for project sub-directories and return library entries.

    A sub-directory counts as a project when it contains one of the recognised
    marker files (``project.json`` and friends).  Metadata is read from the
    marker when present, falling back to filesystem attributes otherwise.

    Args:
        root: Directory to scan.

    Returns:
        A list of :class:`LibraryEntry` (unsorted).
    """
    root_path = Path(root)
    if not root_path.exists() or not root_path.is_dir():
        return []

    entries: list[LibraryEntry] = []
    try:
        children = sorted(root_path.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    for child in children:
        if not child.is_dir():
            continue
        marker = _marker_for(child)
        if marker is None:
            continue

        meta = _read_marker(marker)
        status_raw = meta.get("status", meta.get("state"))
        status = str(status_raw) if status_raw is not None else "unknown"

        project_raw = meta.get("project", meta.get("name", meta.get("title")))
        project = str(project_raw) if project_raw is not None else child.name

        updated_raw = meta.get("updated_at", meta.get("updated", meta.get("mtime")))
        if updated_raw is None:
            try:
                updated_at = float(marker.stat().st_mtime)
            except OSError:
                try:
                    updated_at = float(child.stat().st_mtime)
                except OSError:
                    updated_at = 0.0
        else:
            try:
                updated_at = float(updated_raw)
            except (TypeError, ValueError):
                try:
                    updated_at = float(marker.stat().st_mtime)
                except OSError:
                    updated_at = 0.0

        size_raw = meta.get("size_bytes", meta.get("size"))
        if size_raw is None:
            size_bytes = _dir_size(child)
        else:
            try:
                size_bytes = int(size_raw)
            except (TypeError, ValueError):
                size_bytes = _dir_size(child)

        entries.append(
            LibraryEntry(
                project=project,
                path=str(child),
                status=status,
                updated_at=updated_at,
                size_bytes=size_bytes,
            )
        )
    return entries


def sort_by_recent(entries: list[LibraryEntry]) -> list[LibraryEntry]:
    """Return a new list sorted by ``updated_at`` descending (most recent first)."""
    return sorted(entries, key=lambda e: e.updated_at, reverse=True)


def filter_by_status(entries: list[LibraryEntry], status: str) -> list[LibraryEntry]:
    """Return entries whose ``status`` equals ``status``."""
    return [entry for entry in entries if entry.status == status]


def to_dict(entries: list[LibraryEntry]) -> list[dict[str, Any]]:
    """Serialise entries to a list of plain dictionaries."""
    return [asdict(entry) for entry in entries]


# ---------------------------------------------------------------------------
# Confined path handling for the library row actions (open / rename / delete).
# Every helper resolves the path first and refuses anything outside the root.
# ---------------------------------------------------------------------------

_SEPARATORS = ("/", "\\")


def is_safe_name(name: str) -> bool:
    """True when ``name`` is one plain path segment: no separators and no traversal."""
    return (
        bool(name)
        and name not in {".", ".."}
        and name == name.strip()
        and "\x00" not in name
        and not any(sep in name for sep in _SEPARATORS)
    )


def production_path(root: str | Path, name: str) -> Path:
    """The existing production ``name`` under ``root``, resolved and confined to it.

    Raises:
        FileNotFoundError: The root or the production does not exist.
        ValueError: The name is not one plain path segment, or it resolves outside the root.
    """
    if not str(root).strip():
        raise FileNotFoundError("library root not found")
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError("library root not found")
    if not is_safe_name(name):
        raise ValueError(f"invalid production name: {name!r}")
    path = (root_path / name).resolve()
    if path == root_path or not path.is_relative_to(root_path):
        raise ValueError("production is outside the library root")
    if not path.exists():
        raise FileNotFoundError(f"production not found: {name}")
    return path


def rename_production(root: str | Path, old_name: str, new_name: str) -> Path:
    """Rename one production under ``root`` and return its new path.

    Raises:
        FileNotFoundError: The root or the old production does not exist.
        ValueError: Either name is unsafe, or the target already exists.
    """
    source = production_path(root, old_name)
    if not is_safe_name(new_name):
        raise ValueError(f"invalid production name: {new_name!r}")
    target = source.parent / new_name
    if target.exists() or target.is_symlink():
        raise ValueError(f"target already exists: {new_name}")
    source.rename(target)
    return target


def delete_production(root: str | Path, name: str, *, confirm: bool) -> Path:
    """Delete one production under ``root`` after an explicit confirmation.

    Raises:
        FileNotFoundError: The root or the production does not exist.
        ValueError: ``confirm`` is false, or the name is unsafe / resolves outside the root.
    """
    if not confirm:
        raise ValueError("confirm must be true to delete a production")
    path = production_path(root, name)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return path


def film_path(root: str | Path, name: str) -> Path:
    """The ``film.html`` page inside production ``name``, which must exist.

    Raises:
        FileNotFoundError: The root, the production or its film.html is missing.
        ValueError: The name is unsafe or resolves outside the root.
    """
    page = production_path(root, name) / "film.html"
    if not page.is_file():
        raise FileNotFoundError(f"film.html not found in {name}")
    return page
