"""Append-only publish log (OpenMontage #96).

Records every publish attempt (platform, title, url, timestamp, status,
error) so the platform rails and Backlot can audit what went out and why.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PublishEntry:
    """A single publish attempt recorded in the log."""

    platform: str
    title: str
    url: str
    published_at: float | str = field(default_factory=time.time)
    status: str = "queued"
    error: str | None = None


class PublishLog:
    """Append-only JSON-backed log of publish attempts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def append(self, entry: PublishEntry) -> None:
        items = self.read()
        items.append(asdict(entry))
        self.path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")

    def read(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def for_platform(self, platform: str) -> list[dict[str, Any]]:
        return [e for e in self.read() if e.get("platform") == platform]

    def count(self, platform: str | None = None) -> int:
        if platform is None:
            return len(self.read())
        return len(self.for_platform(platform))

    def clear(self) -> None:
        self.path.write_text("[]", encoding="utf-8")
