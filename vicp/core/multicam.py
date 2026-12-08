"""Multicam angle sync and switch planning (standard NLE feature).

A multicam source is a set of :class:`Angle` recordings of the same take, each
with its own start offset on a shared clock. :func:`align` normalises those
offsets, :func:`plan_switches` lays out a round-robin cut list, :func:`validate`
reports structural problems and :func:`to_dict` serialises the plan.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

_PRECISION = 3


@dataclass
class Angle:
    """One camera of a multicam source: its name, start offset and length in seconds."""

    name: str
    offset_s: float
    duration_s: float


@dataclass
class Switch:
    """A cut to ``angle`` at ``at_s``, with the reason the cut was planned."""

    at_s: float
    angle: str
    reason: str


@dataclass
class MulticamPlan:
    """Aligned angles plus the switch list that cuts between them over ``duration_s``."""

    angles: list[Angle]
    switches: list[Switch]
    duration_s: float


def align(angles: list[Angle], reference: str = "") -> list[Angle]:
    """Re-base ``angles`` so the earliest angle starts at 0.

    When ``reference`` names an existing angle its offset is subtracted instead,
    so that angle starts at 0 (other angles may then be negative, meaning they
    started before the reference). Offsets are rounded to milliseconds and the
    input order is preserved.
    """
    if not angles:
        return []
    base = min(angle.offset_s for angle in angles)
    if reference:
        for angle in angles:
            if angle.name == reference:
                base = angle.offset_s
                break
    return [Angle(a.name, round(a.offset_s - base, _PRECISION), a.duration_s) for a in angles]


def plan_switches(angles: list[Angle], duration_s: float, switch_every_s: float = 8.0) -> MulticamPlan:
    """Round-robin ``angles`` every ``switch_every_s`` for ``duration_s`` seconds.

    The first switch is at 0 (reason ``"start"``), middle ones are ``"cadence"``
    and the last one is ``"end"``. A non-positive duration yields no switches;
    an empty angle list yields a plan with no switches either.
    """
    if switch_every_s <= 0:
        raise ValueError(f"switch_every_s must be > 0, got {switch_every_s!r}")
    duration = max(0.0, duration_s)
    switches: list[Switch] = []
    if angles and duration > 0:
        count = math.ceil(duration / switch_every_s)
        for i in range(count):
            if i == count - 1:
                reason = "end"
            elif i == 0:
                reason = "start"
            else:
                reason = "cadence"
            at_s = round(i * switch_every_s, _PRECISION)
            switches.append(Switch(at_s, angles[i % len(angles)].name, reason))
    return MulticamPlan(list(angles), switches, round(duration, _PRECISION))


def validate(plan: MulticamPlan) -> list[str]:
    """Return human-readable problems with ``plan``; an empty list means it is valid."""
    errors: list[str] = []
    known: set[str] = set()
    for angle in plan.angles:
        if angle.name in known:
            errors.append(f"duplicate angle name: {angle.name!r}")
        known.add(angle.name)
        if angle.duration_s < 0:
            errors.append(f"angle {angle.name!r} has negative duration {angle.duration_s}")
    if plan.duration_s < 0:
        errors.append(f"plan duration is negative: {plan.duration_s}")
    for switch in plan.switches:
        if switch.at_s < 0 or switch.at_s > plan.duration_s:
            errors.append(f"switch at {switch.at_s}s is outside 0..{plan.duration_s}s")
        if switch.angle not in known:
            errors.append(f"switch at {switch.at_s}s references unknown angle {switch.angle!r}")
    return errors


def to_dict(plan: MulticamPlan) -> dict[str, object]:
    """Serialise ``plan`` to plain JSON-friendly nested dicts."""
    return asdict(plan)
