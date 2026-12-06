"""Events system for Backlot (OpenMontage): append-only board events."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class BoardEvent:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class EventLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def emit(self, kind: str, payload: dict[str, Any] | None = None) -> BoardEvent:
        ev = BoardEvent(kind=kind, payload=payload or {})
        items = self.read()
        items.append(asdict(ev))
        self.path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")
        return ev

    def read(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def since(self, ts: float) -> list[dict[str, Any]]:
        return [e for e in self.read() if e.get("timestamp", 0) >= ts]
