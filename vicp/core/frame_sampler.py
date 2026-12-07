"""Frame sampling plans for visual QC contact sheets (OpenMontage #72).

Pure-Python, framework-free helpers that decide *which* timestamps of a
video to inspect and how to lay them out on a contact sheet. No decoding or
rendering happens here; callers feed the resulting timestamps to their own
frame extractor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

STRATEGIES = ("uniform", "scene_midpoints", "keyframes")


@dataclass
class SamplePlan:
    """A plan describing which timestamps to sample from a video.

    Attributes:
        positions: Sample timestamps in seconds, in ascending order.
        count: Number of samples (``len(positions)``).
        strategy: Strategy used to produce ``positions``.
    """

    positions: list[float]
    count: int
    strategy: str = "uniform"


def _uniform(duration_s: float, n: int) -> list[float]:
    """Evenly spaced samples including both endpoints."""
    if n <= 0:
        return []
    if n == 1:
        return [0.0]
    step = duration_s / (n - 1)
    return [i * step for i in range(n)]


def _keyframes(duration_s: float, n: int) -> list[float]:
    """Keyframe-style samples: first, quarters, mid, last (plus filler)."""
    if n <= 0:
        return []
    if n == 1:
        return [0.0]
    candidates = [0.0, 0.25, 0.5, 0.75, 1.0]
    # Pad with uniform points when more than the canonical five are needed.
    if n > len(candidates):
        for k in range(n):
            f = k / (n - 1)
            if all(abs(f - c) > 1e-9 for c in candidates):
                candidates.append(f)
        candidates = sorted({round(c, 9) for c in candidates})
    # Select n, preserving endpoints where possible.
    if len(candidates) <= n:
        frac = list(candidates)
        # Pad if still short.
        while len(frac) < n:
            frac.append(frac[-1])
        frac = frac[:n]
    else:
        idx = [0] if n == 1 else [round(i * (len(candidates) - 1) / (n - 1)) for i in range(n)]
        frac = [candidates[i] for i in idx]
    return [f * duration_s for f in frac]


def plan_samples(duration_s: float, n: int, strategy: str = "uniform") -> SamplePlan:
    """Plan ``n`` sample timestamps within ``[0, duration_s]``.

    ``uniform`` (default) spreads samples evenly, including both endpoints.
    ``keyframes`` anchors samples at first/quarter/mid/three-quarter/last.
    ``scene_midpoints`` falls back to ``uniform`` (no scene data is supplied
    here). Unknown or ``None`` strategies also fall back to ``uniform``.
    """
    if strategy is None or strategy == "scene_midpoints" or strategy not in STRATEGIES:
        strategy = "uniform"
    if duration_s < 0:
        duration_s = 0.0
    n = max(n, 0)
    positions = _keyframes(duration_s, n) if strategy == "keyframes" else _uniform(duration_s, n)
    positions = clamp_positions(positions, duration_s)
    return SamplePlan(positions=positions, count=len(positions), strategy=strategy)


def clamp_positions(positions: list[float], duration_s: float) -> list[float]:
    """Clamp every position to ``[0, max(0, duration_s)]``."""
    upper = max(0.0, float(duration_s))
    out: list[float] = []
    for p in positions:
        v = float(p)
        v = max(v, 0.0)
        v = min(v, upper)
        out.append(v)
    return out


def contact_sheet_grid(n: int) -> tuple[int, int]:
    """Return ``(cols, rows)`` for a contact sheet holding ``n`` frames.

    ``cols`` is approximately ``ceil(sqrt(n))`` and ``rows`` is
    ``ceil(n / cols)``. ``n <= 0`` yields ``(0, 0)``.
    """
    if n <= 0:
        return (0, 0)
    cols = math.ceil(math.sqrt(n))
    cols = max(cols, 1)
    rows = math.ceil(n / cols)
    return (cols, rows)
