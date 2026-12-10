"""Slideshow-risk scoring (OpenMontage): six dimensions, one verdict level."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SlideshowRisk:
    score: float  # 0..1, higher = more slideshow-like
    dimensions: dict[str, float]
    level: str  # low | medium | high | critical


def slideshow_risk_score(
    *,
    repetition: float = 0.0,
    decorative_visuals: float = 0.0,
    weak_motion: float = 0.0,
    shot_intent: float = 0.0,
    typography_overreliance: float = 0.0,
    unsupported_cinematic_claims: float = 0.0,
) -> SlideshowRisk:
    """6-dimension slideshow risk (OpenMontage). Higher shot_intent reduces risk."""
    dims = {
        "repetition": repetition,
        "decorative_visuals": decorative_visuals,
        "weak_motion": weak_motion,
        "shot_intent": shot_intent,
        "typography_overreliance": typography_overreliance,
        "unsupported_cinematic_claims": unsupported_cinematic_claims,
    }
    # risk rises with bad dims, falls with shot_intent
    risk = (
        repetition + decorative_visuals + weak_motion + typography_overreliance + unsupported_cinematic_claims
    ) / 5.0
    risk = max(0.0, risk - 0.3 * shot_intent)
    risk = min(1.0, risk)
    if risk >= 0.75:
        level = "critical"
    elif risk >= 0.5:
        level = "high"
    elif risk >= 0.25:
        level = "medium"
    else:
        level = "low"
    return SlideshowRisk(score=round(risk, 3), dimensions=dims, level=level)
