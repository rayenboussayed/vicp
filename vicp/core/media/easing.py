"""Easing curves: f(u) for u in [0, 1], f(0) = 0 and f(1) = 1 (back, elastic and bounce overshoot in between)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import get_args

from ..schemas import CubicBezierEase, Ease, EaseSpec, SpringEase

C1 = 1.70158
C2 = C1 * 1.525
C3 = C1 + 1


def _out_bounce(u: float) -> float:
    n, d = 7.5625, 2.75
    if u < 1 / d:
        return n * u * u
    if u < 2 / d:
        u -= 1.5 / d
        return n * u * u + 0.75
    if u < 2.5 / d:
        u -= 2.25 / d
        return n * u * u + 0.9375
    u -= 2.625 / d
    return n * u * u + 0.984375


def _in_out(f_in: Callable[[float], float]) -> Callable[[float], float]:
    return lambda u: f_in(2 * u) / 2 if u < 0.5 else 1 - f_in(2 - 2 * u) / 2


def _in_expo(u: float) -> float:
    return 0.0 if u == 0 else float(2 ** (10 * u - 10))


def _in_back(u: float) -> float:
    return C3 * u**3 - C1 * u**2


def _out_elastic(u: float) -> float:
    if u in (0.0, 1.0):
        return u
    return float(2 ** (-10 * u) * math.sin((u * 10 - 0.75) * (2 * math.pi / 3)) + 1)


EASES: dict[str, Callable[[float], float]] = {
    "linear": lambda u: u,
    "inQuad": lambda u: u * u,
    "outQuad": lambda u: 1 - (1 - u) ** 2,
    "inOutQuad": _in_out(lambda u: u * u),
    "inCubic": lambda u: u**3,
    "outCubic": lambda u: 1 - (1 - u) ** 3,
    "inOutCubic": _in_out(lambda u: u**3),
    "inQuart": lambda u: u**4,
    "outQuart": lambda u: 1 - (1 - u) ** 4,
    "inOutQuart": _in_out(lambda u: u**4),
    "inExpo": _in_expo,
    "outExpo": lambda u: 1 - _in_expo(1 - u),
    "inOutExpo": _in_out(_in_expo),
    "inSine": lambda u: 1 - math.cos(u * math.pi / 2),
    "outSine": lambda u: math.sin(u * math.pi / 2),
    "inOutSine": lambda u: -(math.cos(math.pi * u) - 1) / 2,
    "inBack": _in_back,
    "outBack": lambda u: 1 - _in_back(1 - u),
    "inOutBack": lambda u: (
        ((2 * u) ** 2 * ((C2 + 1) * 2 * u - C2)) / 2
        if u < 0.5
        else ((2 * u - 2) ** 2 * ((C2 + 1) * (u * 2 - 2) + C2) + 2) / 2
    ),
    "outElastic": _out_elastic,
    "outBounce": _out_bounce,
    "smoothstep": lambda u: u * u * (3 - 2 * u),
    "step": lambda u: 1.0 if u >= 1 else 0.0,
}
assert set(EASES) == set(get_args(Ease)), "the Ease literal and the EASES table must list the same names"


def _bezier_component(t: float, p1: float, p2: float) -> float:
    """One coordinate of the cubic bezier with endpoints pinned to 0 and 1."""
    mt = 1.0 - t
    return 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t * t * t


def cubic_bezier_y(x1: float, y1: float, x2: float, y2: float, u: float) -> float:
    """CSS cubic-bezier easing: solve ``x(t) = u`` for ``t``, then return ``y(t)``.

    ``x1``/``x2`` in [0, 1] keep ``x(t)`` monotonic, so a bracketed Newton
    solve (bisection fallback) always converges.
    """
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    t = u
    # Terminates: every iteration either Newton-steps inside the bracket or
    # halves it, and the bracket midpoint fallback bounds the residual by
    # 3 * width (x' <= 3), so |residual| < 1e-10 within ~40 iterations.
    while True:
        residual = _bezier_component(t, x1, x2) - u
        if abs(residual) < 1e-10:
            break
        if residual > 0:
            hi = t
        else:
            lo = t
        mt = 1.0 - t
        dx = 3 * mt * mt * x1 + 6 * mt * t * (x2 - x1) + 3 * t * t * (1.0 - x2)
        candidate = t - residual / dx if dx > 1e-9 else (lo + hi) / 2
        if not lo < candidate < hi:
            candidate = (lo + hi) / 2
        t = candidate
    return _bezier_component(t, y1, y2)


def _spring_terms(mass: float, stiffness: float, damping: float) -> tuple[float, float]:
    """(natural frequency omega, damping ratio zeta) of the spring; both need positive params."""
    if mass <= 0 or stiffness <= 0 or damping <= 0:
        raise ValueError("spring mass, stiffness and damping must all be > 0")
    omega = math.sqrt(stiffness / mass)
    zeta = damping / (2 * math.sqrt(mass * stiffness))
    return omega, zeta


def spring_progress(t: float, mass: float, stiffness: float, damping: float) -> float:
    """Progress of a spring released at 0 toward target 1, at ``t`` seconds (may overshoot)."""
    omega, zeta = _spring_terms(mass, stiffness, damping)
    if t <= 0:
        return 0.0
    if zeta < 1:  # underdamped: decaying oscillation around the target
        wd = omega * math.sqrt(1 - zeta * zeta)
        displacement = math.exp(-zeta * omega * t) * (math.cos(wd * t) + (zeta * omega / wd) * math.sin(wd * t))
    elif zeta > 1:  # overdamped: two decaying exponentials, no overshoot
        disc = omega * math.sqrt(zeta * zeta - 1)
        r_slow, r_fast = -zeta * omega + disc, -zeta * omega - disc
        displacement = (r_fast * math.exp(r_slow * t) - r_slow * math.exp(r_fast * t)) / (r_fast - r_slow)
    else:  # critically damped: fastest approach with no overshoot
        displacement = math.exp(-omega * t) * (1 + omega * t)
    return 1.0 - displacement


def spring_settle_time(mass: float, stiffness: float, damping: float, eps: float = 1e-3) -> float:
    """Seconds after which the spring stays within ``eps`` of its target (analytic envelope bounds).

    Near-critical dampings (0.99 <= zeta <= 1.01) use the critical bound: the
    under/over envelopes blow up as the discriminant vanishes, which would
    make settle time jump ~45% for an infinitesimal damping change at zeta=1.
    The critical bound is within a few hundredths of a percent of the target
    there (vs eps=0.1% nominal), which is invisible in an animation segment.
    """
    if not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    omega, zeta = _spring_terms(mass, stiffness, damping)
    if zeta < 0.99:
        wd = omega * math.sqrt(1 - zeta * zeta)
        envelope = math.sqrt(1 + (zeta * omega / wd) ** 2)
        return math.log(envelope / eps) / (zeta * omega)
    if zeta > 1.01:
        disc = omega * math.sqrt(zeta * zeta - 1)
        r_slow, r_fast = -zeta * omega + disc, -zeta * omega - disc
        bound = abs(r_fast / (r_fast - r_slow)) + abs(r_slow / (r_fast - r_slow))
        return math.log(bound / eps) / (-r_slow)
    # Critical (and near-critical): (1 + omega*t) * exp(-omega*t) decreases monotonically; bisect for eps.
    lo, hi = 0.0, 1.0 / omega
    while (1 + omega * hi) * math.exp(-omega * hi) > eps:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if (1 + omega * mid) * math.exp(-omega * mid) > eps:
            lo = mid
        else:
            hi = mid
    return hi


def ease(spec: EaseSpec, u: float) -> float:
    """Evaluate an easing spec (a named curve, a cubic-bezier, or a spring); u is clamped to [0, 1]."""
    u = min(1.0, max(0.0, u))
    if isinstance(spec, str):
        return EASES[spec](u)
    if isinstance(spec, CubicBezierEase):
        return cubic_bezier_y(spec.x1, spec.y1, spec.x2, spec.y2, u)
    assert isinstance(spec, SpringEase)  # EaseSpec is exhausted by the three cases above
    if u >= 1.0:  # a spring segment must land exactly on its end value
        return 1.0
    duration = spec.duration_s
    if duration is None:
        duration = spring_settle_time(spec.mass, spec.stiffness, spec.damping)
    return spring_progress(u * duration, spec.mass, spec.stiffness, spec.damping)
