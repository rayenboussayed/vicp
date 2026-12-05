"""Budget governance: estimate, reserve, reconcile; modes observe/warn/cap."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class BudgetMode(StrEnum):
    OBSERVE = "observe"
    WARN = "warn"
    CAP = "cap"


@dataclass
class Budget:
    cap_usd: float = 10.0
    mode: BudgetMode = BudgetMode.WARN
    spent_usd: float = 0.0
    reserved_usd: float = 0.0

    def estimate(self, amount: float) -> float:
        return round(float(amount), 4)

    def reserve(self, amount: float) -> bool:
        if self.mode == BudgetMode.CAP and self.spent_usd + self.reserved_usd + amount > self.cap_usd:
            return False
        self.reserved_usd += amount
        return True

    def reconcile(self, reserved: float, actual: float) -> None:
        self.reserved_usd = max(0.0, self.reserved_usd - reserved)
        self.spent_usd += actual

    def over_cap(self) -> bool:
        return self.spent_usd > self.cap_usd
