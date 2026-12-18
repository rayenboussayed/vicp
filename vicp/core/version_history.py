"""Version history for project folders (OpenFilm/OpenMontage): snapshots + restore."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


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

    def snapshot(self, version: str, files: Sequence[str | Path], summary: str = "") -> VersionSnapshot:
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
