"""Per-action approval threshold (OpenMontage #31).

Pure helpers for deciding whether a single action (costed in USD) requires
human approval before it may run, and for validating the configured threshold.
No framework dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class ApprovalThreshold:
    """Configuration for per-action approval.

    Attributes:
        threshold_usd: Cost in USD above which approval may be required.
        require_approval_above: When ``True``, actions costing more than
            ``threshold_usd`` require explicit approval.
    """

    threshold_usd: float
    require_approval_above: bool


def needs_approval(cost_usd: float, threshold: ApprovalThreshold) -> bool:
    """Return ``True`` when ``cost_usd`` exceeds ``threshold`` and approval is required."""
    return bool(threshold.require_approval_above) and float(cost_usd) > float(threshold.threshold_usd)


def decide(
    cost_usd: float,
    threshold: ApprovalThreshold,
    *,
    approved: bool = False,
) -> tuple[bool, str]:
    """Decide whether an action costing ``cost_usd`` may run.

    Returns a ``(allowed, reason)`` tuple. When the cost is at or below the
    threshold (or approval is not required) the action is always allowed. When
    it exceeds the threshold, approval must be explicitly granted via
    ``approved=True``.
    """
    cost = float(cost_usd)
    if not needs_approval(cost, threshold):
        return True, "cost within approval threshold"
    if approved:
        return True, "approved"
    return False, "approval required: cost exceeds threshold"


def validate_threshold(t: Any) -> list[str]:
    """Return every validation error in ``t`` (empty when it is usable)."""
    errors: list[str] = []
    value = float(t.threshold_usd)
    if not math.isfinite(value):
        errors.append("threshold_usd must be finite")
    elif value < 0.0:
        errors.append("threshold_usd must be >= 0")
    if not isinstance(t.require_approval_above, bool):
        errors.append("require_approval_above must be a bool")
    return errors
