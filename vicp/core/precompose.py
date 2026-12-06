"""Pre-compose validation gate (OpenMontage): blocks render if delivery promise violated,
slideshow risk critical, or renderer family missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vicp.core.delivery_promise import DeliveryPromise, validate_promise
from vicp.core.qc import slideshow_risk_score


@dataclass
class GateResult:
    ok: bool
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def precompose_gate(
    *,
    promise: DeliveryPromise,
    motion_ratio: float,
    has_source: bool = False,
    has_avatar: bool = False,
    has_screen: bool = False,
    slideshow_risk: dict[str, float] | None = None,
    renderer_available: bool = True,
) -> GateResult:
    blockers: list[str] = []
    warnings: list[str] = []
    blockers.extend(
        validate_promise(
            promise, motion_ratio=motion_ratio, has_source=has_source, has_avatar=has_avatar, has_screen=has_screen
        )
    )
    if slideshow_risk is not None:
        risk = slideshow_risk_score(**slideshow_risk)
        if risk.level == "critical":
            blockers.append(f"slideshow risk critical ({risk.score})")
        elif risk.level == "high":
            warnings.append(f"slideshow risk high ({risk.score})")
    if not renderer_available:
        blockers.append("renderer family missing")
    return GateResult(ok=not blockers, blockers=blockers, warnings=warnings)
