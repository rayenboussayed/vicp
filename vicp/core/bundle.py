"""Export bundle as one zip file (OpenMontage export bundle #96).

Collect deliverables and a JSON manifest into a single archive, so a project
can be handed off or archived as one file. Standard library only (``zipfile``
and ``json``), no framework dependencies.

Archive member names come from the caller, so every name is validated before
anything is written: absolute paths, ``..`` traversal, the reserved
``manifest.json`` name and duplicates are refused. The bundle is one file, so
those are the only ways a write could land outside it.
"""

from __future__ import annotations

import contextlib
import json
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

EntryKind = Literal["video", "audio", "image", "json", "text", "other"]

#: Default ceiling for the sum of bundled source sizes (2 GiB).
MAX_BUNDLE_BYTES = 2 * 1024**3

_MANIFEST_NAME = "manifest.json"
_TEXT_KINDS: frozenset[EntryKind] = frozenset({"json", "text"})


@dataclass(frozen=True, slots=True)
class BundleEntry:
    """One file to place inside a bundle.

    Attributes:
        path: Archive-relative member name, e.g. ``"media/clip.mp4"``.
        source: Local file to read; skipped when it is missing or not a file.
        kind: Payload category, used to pick compression and kept for consumers.
    """

    path: str
    source: str | Path
    kind: EntryKind = "other"


def build_bundle(
    entries: list[BundleEntry],
    manifest: dict[str, Any],
    out_zip: str | Path,
    *,
    max_bytes: int = MAX_BUNDLE_BYTES,
) -> dict[str, Any]:
    """Write ``entries`` plus ``manifest.json`` to ``out_zip``.

    Missing or non-file sources are skipped and reported in ``"skipped"``.
    ``"bytes"`` is the size of the finished archive; ``"files"`` lists the
    written member names (the manifest is not included).

    Returns ``{"ok": True, "path", "bytes", "files", "skipped"}`` on success.
    Returns ``{"ok": False, "error", ...}`` when a member name is unsafe or
    reserved, when the total source size exceeds ``max_bytes``, or when the
    archive cannot be written; nothing is left behind on failure.
    """
    out = Path(out_zip)
    skipped: list[str] = []
    seen: set[str] = set()
    sources: list[tuple[str, Path, EntryKind]] = []
    total = 0

    try:
        for entry in entries:
            name = _zip_name(entry.path)
            if name.lower() == _MANIFEST_NAME or name.lower() in seen:
                raise ValueError(f"reserved or duplicate bundle path: {entry.path!r}")
            seen.add(name.lower())
            source = Path(entry.source)
            size = _source_size(source)
            if size is None:
                skipped.append(str(entry.source))
                continue
            total += size
            sources.append((name, source, entry.kind))
    except ValueError as exc:
        return _error(out, str(exc))

    if total > max_bytes:
        return _error(out, f"bundle exceeds {max_bytes} bytes: {total}")

    try:
        manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False, default=str).encode("utf-8")
    except (TypeError, ValueError) as exc:
        return _error(out, f"manifest is not JSON-serializable: {exc}")

    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w") as archive:
            for name, source, kind in sources:
                archive.write(source, arcname=name, compress_type=_compression(kind))
            archive.writestr(_MANIFEST_NAME, manifest_bytes, compress_type=zipfile.ZIP_DEFLATED)
    except (OSError, ValueError) as exc:
        _discard(out)
        return _error(out, f"cannot write bundle: {exc}")

    return {
        "ok": True,
        "path": str(out),
        "bytes": out.stat().st_size,
        "files": [name for name, _source, _kind in sources],
        "skipped": skipped,
    }


def read_manifest(zip_path: str | Path) -> dict[str, Any] | None:
    """Return the bundle's manifest object, or ``None`` when absent or unreadable."""
    try:
        with zipfile.ZipFile(zip_path) as archive:
            raw = archive.read(_MANIFEST_NAME)
        parsed: Any = json.loads(raw)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None
    return parsed if isinstance(parsed, dict) else None


def list_entries(zip_path: str | Path) -> list[str]:
    """Return the archive's member names in stored order (``manifest.json`` included).

    Returns an empty list when the file is missing or is not a zip archive.
    """
    try:
        with zipfile.ZipFile(zip_path) as archive:
            return archive.namelist()
    except (OSError, zipfile.BadZipFile):
        return []


def _source_size(source: Path) -> int | None:
    """Size of a regular file, or ``None`` when it is missing or unreadable."""
    try:
        info = source.stat()
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _zip_name(value: str) -> str:
    """Normalize a member name and reject absolute or traversing paths."""
    name = value.replace("\\", "/").strip()
    posix = PurePosixPath(name)
    if (
        not name
        or name.endswith("/")
        or posix.is_absolute()
        or ".." in posix.parts
        or (len(name) > 1 and name[1] == ":")
    ):
        raise ValueError(f"unsafe bundle path: {value!r}")
    return str(posix)


def _compression(kind: EntryKind) -> int:
    """Compress text-like payloads; store media as-is to avoid wasted work."""
    return zipfile.ZIP_DEFLATED if kind in _TEXT_KINDS else zipfile.ZIP_STORED


def _discard(path: Path) -> None:
    """Remove a partial archive; a directory or other non-file is left alone."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _error(out: Path, message: str) -> dict[str, Any]:
    return {"ok": False, "path": str(out), "bytes": 0, "files": [], "skipped": [], "error": message}
