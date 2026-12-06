"""Overrides layer: hand edits stored separately from generated code (OpenFilm).

Overrides are applied on top of a generated timeline without modifying source.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class OverrideStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("{}", encoding="utf-8")

    def set(self, clip_id: str, overrides: dict[str, Any]) -> None:
        data = self.read()
        data[clip_id] = {**data.get(clip_id, {}), **overrides}
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def get(self, clip_id: str) -> dict[str, Any]:
        return self.read().get(clip_id, {})  # type: ignore[no-any-return]

    def remove(self, clip_id: str) -> None:
        data = self.read()
        data.pop(clip_id, None)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def apply(self, base: dict[str, Any]) -> dict[str, Any]:
        """Merge overrides into a base timeline dict (clip_id -> overrides)."""
        out = json.loads(json.dumps(base))
        if not isinstance(out, dict):
            return base
        clips = out.get("clips", {})
        if not isinstance(clips, dict):
            clips = {}
            out["clips"] = clips
        for cid, ov in self.read().items():
            if isinstance(clips, dict) and cid in clips and isinstance(clips[cid], dict):
                clips[cid].update(ov)
        return out
