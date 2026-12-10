"""Decision audit trail (alternatives considered, confidence, reasoning)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Decision:
    kind: str  # provider_selection | style | music | voice | renderer | fallback
    chosen: str
    alternatives: list[str] = field(default_factory=list)
    confidence: float = 1.0
    reasoning: str = ""
    timestamp: float = field(default_factory=time.time)


class DecisionLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._decisions: list[Decision] = []
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._decisions = [Decision(**d) for d in raw]
            except (json.JSONDecodeError, TypeError):
                self._decisions = []

    def record(self, decision: Decision) -> None:
        self._decisions.append(decision)
        self.path.write_text(json.dumps([asdict(d) for d in self._decisions], indent=2, default=str), encoding="utf-8")

    def all(self) -> list[Decision]:
        return list(self._decisions)

    def by_kind(self, kind: str) -> list[Decision]:
        return [d for d in self._decisions if d.kind == kind]
