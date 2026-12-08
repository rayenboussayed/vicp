"""Budget modes for cost tracking (OpenMontage #30).

Pure helpers that turn a spending decision into a typed :class:`BudgetDecision`
based on the configured :class:`BudgetMode`.  No framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class BudgetMode(StrEnum):
    """How a budget is enforced."""

    OBSERVE = "observe"
    WARN = "warn"
    CAP = "cap"


@dataclass
class BudgetDecision:
    """Result of :func:`decide`."""

    allowed: bool
    mode: BudgetMode
    reason: str
    overrun_usd: float


def is_over_budget(spent: float, budget: float) -> bool:
    """Return ``True`` when ``spent`` exceeds ``budget``."""
    return float(spent) > float(budget)


def mode_from_str(s: str) -> BudgetMode:
    """Parse a string into a :class:`BudgetMode`.

    Raises:
        ValueError: if ``s`` does not name a known mode.
    """
    try:
        return BudgetMode(s.strip().lower())
    except ValueError as exc:
        raise ValueError(f"unknown budget mode: {s!r}") from exc


def decide(
    mode: BudgetMode,
    spent_usd: float,
    budget_usd: float,
    action_cost_usd: float,
) -> BudgetDecision:
    """Decide whether an action costing ``action_cost_usd`` may run.

    * ``OBSERVE``: always allowed, no reason.
    * ``WARN``: always allowed; reason set when the action would push spend
      over budget.
    * ``CAP``: blocked when ``spent_usd + action_cost_usd > budget_usd``.
    """
    spent = float(spent_usd)
    budget = float(budget_usd)
    cost = float(action_cost_usd)
    projected = spent + cost
    overrun = max(0.0, projected - budget)

    if mode == BudgetMode.OBSERVE:
        return BudgetDecision(allowed=True, mode=mode, reason="", overrun_usd=overrun)

    if mode == BudgetMode.WARN:
        reason = ""
        if overrun > 0.0:
            reason = f"over budget by {overrun:.4f} USD"
        return BudgetDecision(allowed=True, mode=mode, reason=reason, overrun_usd=overrun)

    # CAP
    if projected > budget:
        return BudgetDecision(
            allowed=False,
            mode=mode,
            reason=f"cap exceeded by {overrun:.4f} USD",
            overrun_usd=overrun,
        )
    return BudgetDecision(allowed=True, mode=mode, reason="", overrun_usd=0.0)
