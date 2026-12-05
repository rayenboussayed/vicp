"""Easing curves: f(u) for u in [0, 1], f(0) = 0 and f(1) = 1 (back, elastic and bounce overshoot in between)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import get_args

from ..schemas import Ease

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


def ease(name: str, u: float) -> float:
    """Evaluate an easing curve; u is clamped to [0, 1]."""
    return EASES[name](min(1.0, max(0.0, u)))
