"""Human approval gate enforcement (OpenMontage): checkpoint writer rejects
'completed' gated stage without recorded approval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GateDecision:
    allowed: bool
    reason: str = ""


def enforce_approval(stage: dict[str, Any], *, human_gate: bool) -> GateDecision:
    if not human_gate:
        return GateDecision(allowed=True)
    if stage.get("status") == "completed" and not stage.get("approved"):
        return GateDecision(allowed=False, reason="gated stage cannot complete without approval")
    return GateDecision(allowed=True)


def enforce(stage: dict[str, Any], *, human_gate: bool) -> GateDecision:
    """Checkpoint-writer entry point: reject unapproved completion of a gated stage."""
    return enforce_approval(stage, human_gate=human_gate)


def can_complete(stage: dict[str, Any], *, human_gate: bool) -> GateDecision:
    return enforce_approval(stage, human_gate=human_gate)
