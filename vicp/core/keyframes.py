"""Keyframe override model for elements inside a page clip (OpenFilm).

An element of a page clip can be overridden with a keyframed property: a
:class:`KeyframeTrack` holds the :class:`Keyframe` values of one property over
the clip's own time. The module is a small, framework-free data model with
piecewise interpolation, frame sampling, validation and serialisation helpers,
so tracks can be stored as JSON artifacts and played back deterministically.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any


def _cubic_in(u: float) -> float:
    return u**3


def _cubic_out(u: float) -> float:
    return 1 - (1 - u) ** 3


def _cubic_in_out(u: float) -> float:
    if u < 0.5:
        return 4 * u**3
    return 1 - (-2 * u + 2) ** 3 / 2


# Named easing curves f(u) for u in [0, 1], with f(0) = 0 and f(1) = 1.
EASINGS: dict[str, Callable[[float], float]] = {
    "linear": lambda u: u,
    "ease_in": _cubic_in,
    "ease_out": _cubic_out,
    "ease_in_out": _cubic_in_out,
    "step": lambda u: 0.0 if u < 1 else 1.0,
}


@dataclass
class Keyframe:
    """One keyed value of a tracked property.

    Attributes:
        t: Time of the keyframe in seconds, on the page clip's own time.
        value: Property value at ``t``.
        easing: Easing curve applied on the segment that starts here.
    """

    t: float
    value: float
    easing: str = "linear"


@dataclass
class KeyframeTrack:
    """Ordered keyframes of one property.

    Attributes:
        keyframes: Keyframes of the track, ascending by time.
        property_name: Name of the animated property (e.g. ``"x"``, ``"opacity"``).
    """

    keyframes: list[Keyframe]
    property_name: str


def _ease(name: str) -> Callable[[float], float]:
    curve = EASINGS.get(name)
    if curve is None:
        raise ValueError(f"unknown easing {name!r}")
    return curve


def track(property_name: str, keyframes: list[Keyframe]) -> KeyframeTrack:
    """Build a track with ``keyframes`` sorted by time.

    Raises:
        ValueError: Two keyframes share the same timestamp.
    """
    ordered = sorted(keyframes, key=lambda k: k.t)
    for left, right in pairwise(ordered):
        if left.t == right.t:
            raise ValueError(f"duplicate keyframe time {left.t} in track {property_name!r}")
    return KeyframeTrack(keyframes=ordered, property_name=property_name)


def interpolate(track: KeyframeTrack, t: float) -> float:
    """Value of ``track`` at time ``t`` in seconds.

    Piecewise interpolation inside the keyed range, using the easing of the
    segment's left keyframe; clamped to the first/last value outside it.

    Raises:
        ValueError: The track is empty, unsorted or names an unknown easing.
    """
    kfs = track.keyframes
    if not kfs:
        raise ValueError(f"track {track.property_name!r} has no keyframes")
    if t <= kfs[0].t:
        return kfs[0].value
    if t >= kfs[-1].t:
        return kfs[-1].value
    for left, right in pairwise(kfs):
        if left.t <= t < right.t:
            u = (t - left.t) / (right.t - left.t)
            return left.value + (right.value - left.value) * _ease(left.easing)(u)
    raise ValueError(f"track {track.property_name!r} is not sorted by time")


def animate(track: KeyframeTrack, duration_s: float, fps: int = 30) -> list[tuple[int, float]]:
    """Sample ``track`` once per displayed frame of a ``duration_s`` long clip.

    Returns ``(frame, value)`` pairs for frames ``0 .. n - 1`` with
    ``n = round(duration_s * fps)``, each sampled at ``frame / fps``.

    Raises:
        ValueError: ``fps`` is not positive or ``duration_s`` is negative.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if duration_s < 0:
        raise ValueError(f"duration_s must be non-negative, got {duration_s}")
    return [(frame, interpolate(track, frame / fps)) for frame in range(round(duration_s * fps))]


def validate(track: KeyframeTrack) -> list[str]:
    """Return human-readable errors of ``track``; an empty list means it is valid.

    Checks that the track has keyframes, that times are strictly ascending
    (no duplicates) and that every easing is known.
    """
    errors: list[str] = []
    kfs = track.keyframes
    if not kfs:
        return [f"track {track.property_name!r} has no keyframes"]
    for i, kf in enumerate(kfs):
        if kf.easing not in EASINGS:
            errors.append(f"keyframe {i}: unknown easing {kf.easing!r}")
    for i, (prev, cur) in enumerate(pairwise(kfs)):
        if cur.t < prev.t:
            errors.append(f"keyframe {i + 1}: time {cur.t} is before keyframe {i} ({prev.t})")
        elif cur.t == prev.t:
            errors.append(f"keyframe {i + 1}: duplicate time {cur.t}")
    return errors


def to_dict(track: KeyframeTrack) -> dict[str, Any]:
    """Serialise ``track`` to a plain, JSON-friendly dict."""
    return {
        "property_name": track.property_name,
        "keyframes": [{"t": kf.t, "value": kf.value, "easing": kf.easing} for kf in track.keyframes],
    }
