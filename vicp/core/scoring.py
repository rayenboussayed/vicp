"""Provider scoring engine (OpenMontage #21).

Seven-dimension weighted scoring for media providers. Pure data + arithmetic:
no I/O, no framework dependencies. Dimensions are normalized to ``[0, 1]``;
weights live in :class:`ScoreWeights` and default to the OpenMontage weights.
"""

from __future__ import annotations

from dataclasses import dataclass

_DIMS: tuple[str, ...] = (
    "task_fit",
    "output_quality",
    "control",
    "reliability",
    "cost_efficiency",
    "latency",
    "continuity",
)


@dataclass
class ScoreWeights:
    """Weights for the seven scoring dimensions (sum to 1.0)."""

    task_fit: float = 0.30
    output_quality: float = 0.20
    control: float = 0.15
    reliability: float = 0.15
    cost_efficiency: float = 0.10
    latency: float = 0.05
    continuity: float = 0.05


@dataclass
class ProviderScore:
    """A provider's score across the seven dimensions."""

    provider: str
    task_fit: float
    output_quality: float
    control: float
    reliability: float
    cost_efficiency: float
    latency: float
    continuity: float
    total: float
    explanation: str = ""


def _dim_value(dims: dict[str, float], name: str) -> float:
    return float(dims.get(name, 0.0))


def score_provider(
    provider: str,
    dims: dict[str, float],
    weights: ScoreWeights | None = None,
) -> ProviderScore:
    """Score ``provider`` from its per-dimension values (each in ``[0, 1]``).

    ``dims`` maps dimension name -> value. Unknown keys raise ``ValueError``;
    values outside ``[0, 1]`` raise ``ValueError``. Missing dimensions default
    to ``0.0``. The weighted total uses ``weights`` (or the defaults).
    """
    w = weights if weights is not None else ScoreWeights()
    known = set(_DIMS)
    for key, value in dims.items():
        if key not in known:
            raise ValueError(f"unknown dimension: {key!r}")
        if value < 0.0 or value > 1.0:
            raise ValueError(f"dimension {key!r} out of range [0, 1]: {value}")
    values = {name: _dim_value(dims, name) for name in _DIMS}
    total = sum(values[name] * getattr(w, name) for name in _DIMS)
    score = ProviderScore(
        provider=provider,
        task_fit=values["task_fit"],
        output_quality=values["output_quality"],
        control=values["control"],
        reliability=values["reliability"],
        cost_efficiency=values["cost_efficiency"],
        latency=values["latency"],
        continuity=values["continuity"],
        total=total,
        explanation="",
    )
    score.explanation = explain(score)
    return score


def rank_providers(scores: list[ProviderScore]) -> list[ProviderScore]:
    """Return ``scores`` sorted by total descending, provider name ascending on ties."""
    return sorted(scores, key=lambda s: (-s.total, s.provider))


def explain(score: ProviderScore) -> str:
    """Human-readable breakdown of a :class:`ProviderScore`."""
    w = ScoreWeights()
    lines = [f"Provider: {score.provider}", f"Total: {score.total:.4f}"]
    for name in _DIMS:
        value = getattr(score, name)
        weight = getattr(w, name)
        lines.append(f"  {name}: {value:.4f} x {weight:.2f} = {value * weight:.4f}")
    return "\n".join(lines)
