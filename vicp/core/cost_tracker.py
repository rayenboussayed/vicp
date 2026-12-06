"""Cost tracker lifecycle: estimate → reserve → reconcile (OpenMontage).

Adds approval threshold, modes, and persisted cost log.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from vicp.core.budget import Budget, BudgetMode


@dataclass
class CostEntry:
    action: str
    estimated: float
    reserved: float
    actual: float | None = None
    approved: bool = True
    timestamp: float = field(default_factory=time.time)


class CostTracker:
    def __init__(
        self,
        cap_usd: float = 10.0,
        mode: BudgetMode = BudgetMode.WARN,
        approval_threshold: float = 0.50,
        log_path: str | Path | None = None,
    ) -> None:
        self.budget = Budget(cap_usd=cap_usd, mode=mode)
        self.approval_threshold = approval_threshold
        self.log_path = Path(log_path) if log_path else None
        self.entries: list[CostEntry] = []

    def estimate(self, action: str, amount: float) -> CostEntry:
        est = self.budget.estimate(amount)
        entry = CostEntry(action=action, estimated=est, reserved=0.0)
        self.entries.append(entry)
        return entry

    def needs_approval(self, amount: float) -> bool:
        return amount >= self.approval_threshold

    def reserve(self, entry: CostEntry, amount: float) -> bool:
        ok = self.budget.reserve(amount)
        if ok:
            entry.reserved = amount
        return ok

    def reconcile(self, entry: CostEntry, actual: float) -> None:
        self.budget.reconcile(entry.reserved, actual)
        entry.actual = actual

    def persist(self) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(
            json.dumps([e.__dict__ for e in self.entries], indent=2, default=str), encoding="utf-8"
        )

    def total_spent(self) -> float:
        return self.budget.spent_usd

    def over_cap(self) -> bool:
        return self.budget.over_cap()
