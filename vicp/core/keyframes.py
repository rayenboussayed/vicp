"""Keyframe override model for elements inside a page clip (OpenFilm).

An element of a page clip can be overridden with a keyframed property: a
:class:`KeyframeTrack` holds the :class:`Keyframe` values of one property over
the clip's own time. The module is a small, framework-free data model with
piecewise interpolation, seamless looping, a declarative timeline builder,
frame sampling, validation and serialisation helpers, so tracks can be stored
as JSON artifacts and played back deterministically.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

_BEZIER_EPSILON = 1e-12
_SETTLE_THRESHOLD = 0.001
_CRITICAL_DAMPING_EPSILON = 1e-9


def _cubic_in(u: float) -> float:
    return u**3


def _cubic_out(u: float) -> float:
    return 1 - (1 - u) ** 3


def _cubic_in_out(u: float) -> float:
    if u < 0.5:
        return 4 * u**3
    return 1 - (-2 * u + 2) ** 3 / 2


def _bezier_coefficients(p1: float, p2: float) -> tuple[float, float, float]:
    """Polynomial coefficients of one axis of a cubic Bezier from (0, 0) to (1, 1)."""
    c = 3.0 * p1
    b = 3.0 * (p2 - p1) - c
    a = 1.0 - c - b
    return a, b, c


def _bezier_value(a: float, b: float, c: float, t: float) -> float:
    return ((a * t + b) * t + c) * t


def _bezier_slope(a: float, b: float, c: float, t: float) -> float:
    return (3.0 * a * t + 2.0 * b) * t + c


def cubic_bezier(x1: float, y1: float, x2: float, y2: float) -> Callable[[float], float]:
    """CSS-style ``cubic-bezier(x1, y1, x2, y2)`` easing.

    ``x1`` and ``x2`` must lie in [0, 1], which keeps the curve's x axis
    monotone so it is a function of the input ``u``; ``y1`` and ``y2`` are
    unrestricted and may overshoot. The u -> t inversion is solved with
    Newton-Raphson, falling back to bisection where the slope vanishes.
    Endpoints are exact: the result is 0 at 0 and 1 at 1.

    Raises:
        ValueError: ``x1`` or ``x2`` lies outside [0, 1].
    """
    for name, value in (("x1", x1), ("x2", x2)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    ax, bx, cx = _bezier_coefficients(x1, x2)
    ay, by, cy = _bezier_coefficients(y1, y2)

    def solve(u: float) -> float:
        """Curve parameter ``t`` with ``x(t) = u``."""
        t = u
        for _ in range(8):
            error = _bezier_value(ax, bx, cx, t) - u
            if abs(error) < _BEZIER_EPSILON:
                return t
            slope = _bezier_slope(ax, bx, cx, t)
            if slope < _BEZIER_EPSILON:
                break
            t -= error / slope
            if not 0.0 <= t <= 1.0:
                break
        low, high = 0.0, 1.0
        while high - low > _BEZIER_EPSILON:
            t = (low + high) / 2.0
            if _bezier_value(ax, bx, cx, t) < u:
                low = t
            else:
                high = t
        return (low + high) / 2.0

    def ease(u: float) -> float:
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        return _bezier_value(ay, by, cy, solve(u))

    return ease


def _validate_spring(mass: float, stiffness: float, damping: float) -> None:
    if mass <= 0.0:
        raise ValueError(f"mass must be positive, got {mass}")
    if stiffness <= 0.0:
        raise ValueError(f"stiffness must be positive, got {stiffness}")
    if damping < 0.0:
        raise ValueError(f"damping must be non-negative, got {damping}")


def _spring_parameters(mass: float, stiffness: float, damping: float) -> tuple[float, float]:
    """Natural angular frequency and damping ratio of the spring."""
    omega = math.sqrt(stiffness / mass)
    zeta = damping / (2.0 * math.sqrt(stiffness * mass))
    return omega, zeta


def _spring_residual(t: float, omega: float, zeta: float) -> float:
    """Distance left to the target at time ``t``, released from rest at 0."""
    decay = math.exp(-zeta * omega * t)
    if abs(zeta - 1.0) < _CRITICAL_DAMPING_EPSILON:
        return decay * (1.0 + omega * t)
    if zeta < 1.0:
        damped = omega * math.sqrt(1.0 - zeta * zeta)
        return decay * (math.cos(damped * t) + zeta * omega / damped * math.sin(damped * t))
    damped = omega * math.sqrt(zeta * zeta - 1.0)
    return decay * (math.cosh(damped * t) + zeta * omega / damped * math.sinh(damped * t))


def _spring_envelope(t: float, omega: float, zeta: float) -> float:
    """Decreasing upper bound of ``abs(_spring_residual(t, omega, zeta))``."""
    if abs(zeta - 1.0) < _CRITICAL_DAMPING_EPSILON or zeta > 1.0:
        return _spring_residual(t, omega, zeta)
    damped = omega * math.sqrt(1.0 - zeta * zeta)
    return math.exp(-zeta * omega * t) * math.hypot(1.0, zeta * omega / damped)


def settle_time(mass: float = 1.0, stiffness: float = 170.0, damping: float = 26.0) -> float:
    """Seconds until the spring settles within 0.1% of its target.

    Returns ``math.inf`` for an undamped spring (``damping=0``), which never
    settles.

    Raises:
        ValueError: ``mass`` or ``stiffness`` is not positive, or ``damping`` is negative.
    """
    _validate_spring(mass, stiffness, damping)
    omega, zeta = _spring_parameters(mass, stiffness, damping)
    if zeta * omega == 0.0:
        return math.inf
    low, high = 0.0, 1.0 / omega
    while _spring_envelope(high, omega, zeta) > _SETTLE_THRESHOLD:
        low = high
        high *= 2.0
    while high - low > 1e-12 * high:
        mid = (low + high) / 2.0
        if _spring_envelope(mid, omega, zeta) > _SETTLE_THRESHOLD:
            low = mid
        else:
            high = mid
    return high


def spring(mass: float = 1.0, stiffness: float = 170.0, damping: float = 26.0) -> Callable[[float], float]:
    """Normalised damped-spring easing over ``t`` in [0, 1].

    The spring is released from rest at 0 and the unit interval spans
    :func:`settle_time` seconds, so the curve has settled by ``t=1`` (an
    undamped spring, which never settles, spans the quarter period where it
    first reaches the target). Underdamped springs overshoot like the
    physical motion.

    Raises:
        ValueError: ``mass`` or ``stiffness`` is not positive, or ``damping`` is negative.
    """
    _validate_spring(mass, stiffness, damping)
    omega, zeta = _spring_parameters(mass, stiffness, damping)
    duration = settle_time(mass, stiffness, damping)
    if not math.isfinite(duration):
        duration = math.pi / (2.0 * omega)

    def ease(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return 1.0 - _spring_residual(t * duration, omega, zeta)

    return ease


# Named easing curves f(u) for u in [0, 1], with f(0) = 0 and f(1) = 1.
EASINGS: dict[str, Callable[[float], float]] = {
    "linear": lambda u: u,
    "ease_in": _cubic_in,
    "ease_out": _cubic_out,
    "ease_in_out": _cubic_in_out,
    "step": lambda u: 0.0 if u < 1 else 1.0,
}
# Parameterised easings at their defaults: CSS `ease` for the bezier, a
# near-critically damped spring for the spring.
EASINGS.update(
    {
        "spring": spring(),
        "cubic_bezier": cubic_bezier(0.25, 0.1, 0.25, 1.0),
    }
)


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


def animate_loop(track: KeyframeTrack, t: float) -> float:
    """Looping value of ``track`` at time ``t`` seconds.

    ``t`` is wrapped into the track's span (``t % span``, in the track's own
    time range), so the animation repeats forever in both directions. When the
    first and last keyframes hold different values the wrap would jump; the
    last segment then crossfades towards the first value, weighted by its own
    easing (the segment's left keyframe easing, as in :func:`interpolate`), so
    the end of the loop lands exactly on its start. Tracks whose end values
    match are already seamless and are sampled as a plain
    :func:`interpolate` of the wrapped time.

    Raises:
        ValueError: The track is empty, unsorted or names an unknown easing.
    """
    kfs = track.keyframes
    if not kfs:
        raise ValueError(f"track {track.property_name!r} has no keyframes")
    span = kfs[-1].t - kfs[0].t
    if span <= 0.0:
        return interpolate(track, t)
    wrapped = kfs[0].t + (t - kfs[0].t) % span
    value = interpolate(track, wrapped)
    head, tail = kfs[-2], kfs[-1]
    if kfs[0].value == tail.value or wrapped < head.t or tail.t <= head.t:
        return value
    u = (wrapped - head.t) / (tail.t - head.t)
    weight = _ease(head.easing)(u)
    return value + (kfs[0].value - value) * weight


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


@dataclass
class _Segment:
    """One animation segment queued by :class:`TimelineBuilder`."""

    property_name: str
    start: float
    end: float | None
    frm: float
    to: float
    easing: str


class TimelineBuilder:
    """Declarative builder of keyframe tracks, the Python form of fframes' ``timeline!``.

    ``at`` moves the cursor (and may fix the length of the segments that
    follow), ``animate`` appends one segment for a property, ``loop`` appends a
    full cycle of values, and ``build`` resolves everything into one
    :class:`KeyframeTrack` per property.

    A segment without an explicit duration ends at the next ``at``, so it must
    be closed before ``build``. Chained segments of one property must meet at
    the same value: a jump at one timestamp cannot be represented by a track.

    Example:
        >>> tracks = (
        ...     TimelineBuilder()
        ...     .at(0.0, duration=1.0)
        ...     .animate("x", 0.0, 100.0, easing="ease_out")
        ...     .at(1.0)
        ...     .animate("x", 100.0, 0.0)
        ...     .at(2.0)
        ...     .build()
        ... )
        >>> [k.value for k in tracks["x"].keyframes]
        [0.0, 100.0, 0.0]
    """

    def __init__(self) -> None:
        self._start = 0.0
        self._duration: float | None = None
        self._segments: list[_Segment] = []

    def at(self, start: float, *, duration: float | None = None) -> TimelineBuilder:
        """Move the cursor to ``start`` seconds.

        Closes every segment still waiting for its end at ``start`` and, when
        ``duration`` is given, makes the following ``animate`` calls span that
        many seconds instead of waiting for the next ``at``.

        Raises:
            ValueError: ``start`` or ``duration`` is negative.
        """
        if start < 0.0:
            raise ValueError(f"start must be non-negative, got {start}")
        if duration is not None and duration < 0.0:
            raise ValueError(f"duration must be non-negative, got {duration}")
        for segment in self._segments:
            if segment.end is None:
                segment.end = start
        self._start = start
        self._duration = duration
        return self

    def animate(self, property_name: str, frm: float, to: float, *, easing: str = "linear") -> TimelineBuilder:
        """Append a segment of ``property_name`` from ``frm`` to ``to``.

        The segment starts at the cursor and ends after the cursor's duration,
        or at the next ``at`` when none was given.

        Raises:
            ValueError: ``easing`` is not in :data:`EASINGS`.
        """
        _ease(easing)
        end = None if self._duration is None else self._start + self._duration
        self._segments.append(_Segment(property_name, self._start, end, frm, to, easing))
        return self

    def loop(self, property_name: str, values: list[float], *, period: float) -> TimelineBuilder:
        """Append one seamless cycle of ``values`` over ``period`` seconds.

        Each value holds ``period / len(values)`` seconds, in order, and the
        cycle closes back on ``values[0]`` at the end of the period, so the
        resulting track can be played with :func:`animate_loop` without a
        crossfade.

        Raises:
            ValueError: ``values`` is empty or ``period`` is not positive.
        """
        if not values:
            raise ValueError("loop needs at least one value")
        if period <= 0.0:
            raise ValueError(f"period must be positive, got {period}")
        step = period / len(values)
        for i, value in enumerate(values):
            start = self._start + i * step
            self._segments.append(
                _Segment(property_name, start, start + step, value, values[(i + 1) % len(values)], "linear")
            )
        return self

    def build(self) -> dict[str, KeyframeTrack]:
        """Resolve the queued segments into one track per property.

        Raises:
            ValueError: A segment was never closed, has no duration, overlaps
                another segment of its property, or jumps to a different value
                at a shared timestamp.
        """
        grouped: dict[str, list[tuple[float, float, float, float, str]]] = {}
        for segment in self._segments:
            end = segment.end
            if end is None:
                raise ValueError(
                    f"segment of {segment.property_name!r} at t={segment.start} has no duration and no following at()"
                )
            if end <= segment.start:
                raise ValueError(f"segment of {segment.property_name!r} at t={segment.start} has no duration")
            grouped.setdefault(segment.property_name, []).append(
                (segment.start, end, segment.frm, segment.to, segment.easing)
            )
        tracks: dict[str, KeyframeTrack] = {}
        for name, entries in grouped.items():
            keyframes: list[Keyframe] = []
            for start, end, frm, to, easing in sorted(entries, key=lambda entry: entry[0]):
                if keyframes:
                    last = keyframes[-1]
                    if start < last.t:
                        raise ValueError(f"segments of {name!r} overlap at t={start}")
                    if start == last.t:
                        if last.value != frm:
                            raise ValueError(f"{name!r} jumps from {last.value} to {frm} at t={start}")
                        keyframes.pop()
                keyframes.append(Keyframe(start, frm, easing))
                keyframes.append(Keyframe(end, to))
            tracks[name] = track(name, keyframes)
        return tracks
