"""Scored provider selection across 7 dimensions (OpenMontage-style)."""

from __future__ import annotations

import re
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

# Loose context keywords -> selection signals. Deliberately tiny: this maps
# free-form style words to a few deterministic floats, it is not a classifier.
_CONTEXT_SIGNALS: dict[str, tuple[str, ...]] = {
    "animation_affinity": ("pixar", "animated", "animation", "anime", "cartoon"),
    "live_action_affinity": ("photorealistic", "photoreal", "cinematic", "live action", "realistic"),
    "quality_pref": ("high quality", "best quality", "top quality", "premium", "hq"),
    "cost_pref": ("cheap", "budget", "inexpensive", "affordable", "low cost", "economical"),
    "latency_pref": ("fast", "quick", "speedy", "realtime", "real time", "urgent"),
    "reliability_pref": ("reliable", "dependable", "stable", "production ready"),
}

# Preference signals that boost one scoring dimension (renormalised afterwards).
_CONTEXT_WEIGHT_DIMENSIONS: dict[str, str] = {
    "quality_pref": "output_quality",
    "cost_pref": "cost_efficiency",
    "latency_pref": "latency",
    "reliability_pref": "reliability",
}

_ANIMATION_TOKENS: tuple[str, ...] = ("anim", "cartoon", "pixar", "anime")
_LIVE_ACTION_TOKENS: tuple[str, ...] = ("live", "photo", "real", "cinematic")


def normalize_context(text: str) -> dict[str, float]:
    """Map loose style/context text to deterministic selection signals.

    Example: ``"pixar animated, cheap"`` -> ``{"animation_affinity": 1.0,
    "cost_pref": 1.0}``; ``"photoreal cinematic"`` -> ``{"live_action_affinity":
    1.0}``. Only signals actually mentioned are returned (each ``1.0``), in a
    fixed key order; empty or keyword-free text returns ``{}``. Pure function:
    no I/O, no randomness, same input always yields the same dict.
    """
    spaced = " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "
    signals: dict[str, float] = {}
    for signal, keywords in _CONTEXT_SIGNALS.items():
        if any(f" {keyword} " in spaced for keyword in keywords):
            signals[signal] = 1.0
    return signals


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
    # Name of the env var holding this provider's API key (never the key
    # itself); None means keyless/local. Additive with a default so existing
    # positional/keyword constructions are unaffected.
    env_key: str | None = None


@dataclass
class ProviderScore:
    provider: str
    total: float
    breakdown: dict[str, float] = field(default_factory=dict)
    agent_skills: list[str] = field(default_factory=list)

    def explain(self) -> dict[str, float]:
        """Deterministic score breakdown: ``total`` plus weighted contributions.

        Dimensions appear in ``WEIGHTS`` order (missing ones as ``0.0``),
        followed by any extra breakdown keys in sorted order, so repeated
        calls on the same score always return the same dict.
        """
        explained: dict[str, float] = {"total": float(self.total)}
        for dimension in WEIGHTS:
            explained[dimension] = float(self.breakdown.get(dimension, 0.0))
        for dimension in sorted(set(self.breakdown) - set(WEIGHTS)):
            explained[dimension] = float(self.breakdown[dimension])
        return explained


def _norm_cost(cost: float, max_cost: float) -> float:
    if max_cost <= 0:
        return 1.0
    return max(0.0, 1.0 - (cost / max_cost))


def _norm_latency(latency: float, max_latency: float) -> float:
    if max_latency <= 0:
        return 1.0
    return max(0.0, 1.0 - (latency / max_latency))


def _matches_style(spec: ProviderSpec, tokens: tuple[str, ...]) -> bool:
    haystack = " ".join(
        [
            spec.name.lower(),
            *(skill.lower() for skill in spec.agent_skills),
            *(capability.lower() for capability in spec.capabilities),
        ]
    )
    return any(token in haystack for token in tokens)


def select_provider(
    task: str,
    candidates: list[ProviderSpec],
    *,
    required_capabilities: set[str] | None = None,
    budget_cap_usd: float | None = None,
    context: str = "",
) -> ProviderScore | None:
    """Pick the best provider by weighted 7-dim score. Returns None if no candidate fits.

    ``context`` is loose free text (see :func:`normalize_context`). When it
    yields no signals -- including the default empty string -- scores are
    exactly as before. Otherwise preference signals boost their dimension's
    weight (renormalised to sum 1), providers whose name/skills/capabilities
    mention the requested style get a small ``task_fit`` boost, and providers
    that do not mention it get a small penalty (needed because ``task_fit``
    is already saturated at 1.0 when the task matches a capability).
    """
    # Why: empty/keyword-free context must be a strict no-op, so only touch
    # weights/task_fit when normalize_context actually found a signal.
    signals = normalize_context(context) if context else {}
    weights = dict(WEIGHTS)
    if signals:
        for signal, dimension in _CONTEXT_WEIGHT_DIMENSIONS.items():
            if signals.get(signal):
                weights[dimension] *= 1.5
        # Why no zero guard: WEIGHTS are all positive and boosts only ever
        # multiply a weight up, so the total can never reach zero here.
        weight_total = sum(weights.values())
        weights = {dimension: value / weight_total for dimension, value in weights.items()}

    required = required_capabilities or set()
    eligible = [c for c in candidates if required.issubset(c.capabilities)]
    if not eligible:
        return None
    max_cost = max((c.cost_per_unit for c in eligible), default=1.0) or 1.0
    max_latency = max((c.latency_ms for c in eligible), default=1.0) or 1.0
    # Style affinity only discriminates when at least one eligible provider
    # actually matches; with none matching (the built-in catalog today) the
    # uniform penalty would only compress scores without changing ranks.
    any_animation = bool(signals.get("animation_affinity")) and any(
        _matches_style(c, _ANIMATION_TOKENS) for c in eligible
    )
    any_live_action = bool(signals.get("live_action_affinity")) and any(
        _matches_style(c, _LIVE_ACTION_TOKENS) for c in eligible
    )

    best: ProviderScore | None = None
    for c in eligible:
        if budget_cap_usd is not None and c.cost_per_unit > budget_cap_usd:
            continue
        task_fit = 1.0 if task in c.capabilities or task == "any" else 0.5
        if any_animation:
            task_fit = min(1.0, task_fit + 0.2) if _matches_style(c, _ANIMATION_TOKENS) else max(0.0, task_fit - 0.2)
        if any_live_action:
            task_fit = min(1.0, task_fit + 0.2) if _matches_style(c, _LIVE_ACTION_TOKENS) else max(0.0, task_fit - 0.2)
        breakdown = {
            "task_fit": task_fit * weights["task_fit"],
            "output_quality": c.quality * weights["output_quality"],
            "control": c.control * weights["control"],
            "reliability": c.reliability * weights["reliability"],
            "cost_efficiency": _norm_cost(c.cost_per_unit, max_cost) * weights["cost_efficiency"],
            "latency": _norm_latency(c.latency_ms, max_latency) * weights["latency"],
            "continuity": c.continuity * weights["continuity"],
        }
        total = sum(breakdown.values())
        score = ProviderScore(provider=c.name, total=round(total, 4), breakdown=breakdown, agent_skills=c.agent_skills)
        if best is None or score.total > best.total:
            best = score
    return best


def find_fallback(
    specs: list[ProviderSpec],
    capability: str,
    exclude: set[str],
    *,
    required_capabilities: set[str] | None = None,
    budget_cap_usd: float | None = None,
    context: str = "",
) -> ProviderScore | None:
    """Best provider for ``capability`` excluding the named providers.

    Un-excluded specs are scored by :func:`select_provider`; by default the
    capability itself is required. Returns ``None`` when nothing remains.
    """
    remaining = [spec for spec in specs if spec.name not in exclude]
    if required_capabilities is None:
        required_capabilities = set() if capability == "any" else {capability}
    return select_provider(
        capability,
        remaining,
        required_capabilities=required_capabilities,
        budget_cap_usd=budget_cap_usd,
        context=context,
    )
