"""Project scanner (OpenMontage): scan a project folder for media, scripts, artifacts.

Pure Python, stdlib only. Returns a structured inventory of files grouped by
kind (video, audio, image, script, subtitle, json, other) with sizes and mtimes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}
_SCRIPT_EXT = {".txt", ".md", ".srt", ".vtt", ".ass", ".json", ".yaml", ".yml"}


@dataclass
class FileEntry:
    path: str
    name: str
    kind: str
    size_bytes: int
    mtime: float


@dataclass
class ProjectInventory:
    root: str
    files: list[FileEntry] = field(default_factory=list)

    def by_kind(self, kind: str) -> list[FileEntry]:
        return [f for f in self.files if f.kind == kind]

    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


def _classify(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _VIDEO_EXT:
        return "video"
    if ext in _AUDIO_EXT:
        return "audio"
    if ext in _IMAGE_EXT:
        return "image"
    if ext in _SCRIPT_EXT:
        return "script"
    return "other"


def scan_project(root: str | Path, *, max_files: int = 10000) -> ProjectInventory:
    """Walk ``root`` and inventory every file up to ``max_files``."""
    root = Path(root)
    inv = ProjectInventory(root=str(root))
    if not root.exists() or not root.is_dir():
        return inv
    count = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if count >= max_files:
                return inv
            p = Path(dirpath) / name
            try:
                st = p.stat()
            except OSError:
                continue
            inv.files.append(
                FileEntry(
                    path=str(p),
                    name=name,
                    kind=_classify(p),
                    size_bytes=int(st.st_size),
                    mtime=float(st.st_mtime),
                )
            )
            count += 1
    inv.files.sort(key=lambda f: f.path)
    return inv


def summary(inv: ProjectInventory) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    for f in inv.files:
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    return {
        "root": inv.root,
        "total_files": len(inv.files),
        "total_bytes": inv.total_bytes(),
        "by_kind": kinds,
    }
