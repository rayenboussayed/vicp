"""Scored provider selection across 7 dimensions (OpenMontage-style)."""

from __future__ import annotations

from dataclasses import dataclass, field

# Weights (must sum to 1.0).
WEIGHTS: dict[str, float] = {
    "task_fit": 0.30,
    "output_quality": 0.20,
    "control": 0.15,
    "reliability": 0.15,
    "cost_efficiency": 0.10,
    "latency": 0.05,
    "continuity": 0.05,
}


@dataclass
class ProviderSpec:
    name: str
    capabilities: set[str] = field(default_factory=set)
    quality: float = 0.5  # 0..1
    control: float = 0.5
    reliability: float = 0.5
    cost_per_unit: float = 0.0  # lower is better (normalized 0..1 cost)
    latency_ms: float = 1000.0
    continuity: float = 0.5
    agent_skills: list[str] = field(default_factory=list)


@dataclass
class ProviderScore:
    provider: str
    total: float
    breakdown: dict[str, float] = field(default_factory=dict)
    agent_skills: list[str] = field(default_factory=list)


def _norm_cost(cost: float, max_cost: float) -> float:
    if max_cost <= 0:
        return 1.0
    return max(0.0, 1.0 - (cost / max_cost))


def _norm_latency(latency: float, max_latency: float) -> float:
    if max_latency <= 0:
        return 1.0
    return max(0.0, 1.0 - (latency / max_latency))


def select_provider(
    task: str,
    candidates: list[ProviderSpec],
    *,
    required_capabilities: set[str] | None = None,
    budget_cap_usd: float | None = None,
) -> ProviderScore | None:
    """Pick the best provider by weighted 7-dim score. Returns None if no candidate fits."""
    required = required_capabilities or set()
    eligible = [c for c in candidates if required.issubset(c.capabilities)]
    if not eligible:
        return None
    max_cost = max((c.cost_per_unit for c in eligible), default=1.0) or 1.0
    max_latency = max((c.latency_ms for c in eligible), default=1.0) or 1.0

    best: ProviderScore | None = None
    for c in eligible:
        if budget_cap_usd is not None and c.cost_per_unit > budget_cap_usd:
            continue
        task_fit = 1.0 if task in c.capabilities or task == "any" else 0.5
        breakdown = {
            "task_fit": task_fit * WEIGHTS["task_fit"],
            "output_quality": c.quality * WEIGHTS["output_quality"],
            "control": c.control * WEIGHTS["control"],
            "reliability": c.reliability * WEIGHTS["reliability"],
            "cost_efficiency": _norm_cost(c.cost_per_unit, max_cost) * WEIGHTS["cost_efficiency"],
            "latency": _norm_latency(c.latency_ms, max_latency) * WEIGHTS["latency"],
            "continuity": c.continuity * WEIGHTS["continuity"],
        }
        total = sum(breakdown.values())
        score = ProviderScore(provider=c.name, total=round(total, 4), breakdown=breakdown, agent_skills=c.agent_skills)
        if best is None or score.total > best.total:
            best = score
    return best
