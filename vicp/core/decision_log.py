"""Append-only decision audit trail (OpenMontage).

Every creative/technical choice is recorded with alternatives, confidence,
reasoning; persists across stages. Backlot reads this for the Decisions rail.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Decision:
    stage: str
    choice: str
    alternatives: list[str] = field(default_factory=list)
    confidence: float = 1.0
    reasoning: str = ""
    timestamp: float = field(default_factory=time.time)


class DecisionLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def append(self, decision: Decision) -> None:
        items = self.read()
        items.append(asdict(decision))
        self.path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")

    def read(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def for_stage(self, stage: str) -> list[dict[str, Any]]:
        return [d for d in self.read() if d.get("stage") == stage]
