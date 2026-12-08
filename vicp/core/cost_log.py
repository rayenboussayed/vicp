"""Append-only per-project cost log (OpenMontage #32).

Records every cost incurred (provider, capability, amount in USD) so a
project's spend can be audited, summed and broken down by provider or
capability. JSON persistence mirrors :class:`DecisionLog`/``PublishLog``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CostEntry:
    """A single cost record."""

    provider: str
    capability: str
    amount_usd: float
    timestamp: float = field(default_factory=time.time)
    note: str = ""


class CostLog:
    """Append-only JSON-backed per-project cost log."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def append(self, entry: CostEntry) -> None:
        items = self.read()
        items.append(asdict(entry))
        self.path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")

    def read(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def total_usd(self) -> float:
        return float(sum(float(e.get("amount_usd", 0.0)) for e in self.read()))

    def by_provider(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for e in self.read():
            key = str(e.get("provider", ""))
            totals[key] = totals.get(key, 0.0) + float(e.get("amount_usd", 0.0))
        return totals

    def by_capability(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for e in self.read():
            key = str(e.get("capability", ""))
            totals[key] = totals.get(key, 0.0) + float(e.get("amount_usd", 0.0))
        return totals

    def clear(self) -> None:
        self.path.write_text("[]", encoding="utf-8")
