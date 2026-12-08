"""Slideshow risk scoring (OpenMontage #34).

Scores a slideshow-style video plan on six risk dimensions (0..1, lower is
better) and folds them into a single :class:`SlideshowRisk` with a verdict.

Each dimension measures a distinct failure mode of slideshow videos:
repetition, decorative visuals, weak motion, weak shot intent,
typography over-reliance and unsupported cinematic claims. The total is the
mean of the dimension scores; verdict thresholds map the total to one of
``strong`` / ``acceptable`` / ``revise`` / ``fail``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DIMS: list[str] = [
    "repetition",
    "decorative_visuals",
    "weak_motion",
    "weak_shot_intent",
    "typography_overreliance",
    "unsupported_cinematic_claims",
]

_DIM_SET: frozenset[str] = frozenset(DIMS)


@dataclass(frozen=True)
class SlideshowRisk:
    """Risk score for a slideshow video plan.

    Attributes:
        dims: Per-dimension scores in ``[0, 1]`` (lower is better).
        total: Mean of the dimension scores.
        verdict: ``strong`` / ``acceptable`` / ``revise`` / ``fail``.
    """

    dims: dict[str, float] = field(default_factory=dict)
    total: float = 0.0
    verdict: str = "strong"


def verdict_for(total: float) -> str:
    """Map a total risk score (0..1) to a verdict."""
    if total < 0.25:
        return "strong"
    if total < 0.5:
        return "acceptable"
    if total < 0.75:
        return "revise"
    return "fail"


def score(dims: dict[str, float]) -> SlideshowRisk:
    """Score a slideshow plan from its dimension scores.

    Raises:
        ValueError: if an unknown dimension is present or any score is outside
            ``[0, 1]``.
    """
    if not isinstance(dims, dict):
        raise ValueError("dims must be a dict")
    unknown = set(dims) - _DIM_SET
    if unknown:
        raise ValueError(f"unknown dimension(s): {sorted(unknown)}")
    for name, value in dims.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"score for {name!r} must be a number")
        if value < 0.0 or value > 1.0:
            raise ValueError(f"score for {name!r} out of range [0, 1]: {value!r}")
    if not dims:
        raise ValueError("dims must not be empty")
    total = sum(dims.values()) / len(dims)
    return SlideshowRisk(dims=dict(dims), total=total, verdict=verdict_for(total))


def to_dict(r: SlideshowRisk) -> dict[str, Any]:
    """Serialize a :class:`SlideshowRisk` to a plain dict."""
    return {"dims": dict(r.dims), "total": r.total, "verdict": r.verdict}
