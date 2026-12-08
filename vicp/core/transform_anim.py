"""Animated transform values: keyframed :class:`~vicp.core.schemas.Transform` properties over time.

A :class:`TransformTrack` keeps one :class:`~vicp.core.keyframes.KeyframeTrack` per animatable
transform property. :func:`from_keyframes` builds it from the JSON form,
:func:`sample`/:func:`samples` evaluate it into a :class:`~vicp.core.schemas.Transform` at a time or on a
frame grid, :func:`merge` blends two transforms and :func:`to_dict` serialises the track back.
Framework-free: the standard library, :mod:`vicp.core.keyframes` and the schema only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from . import keyframes
from .schemas import Transform

# Transform properties that keyframe tracks may animate.
ANIMATABLE: tuple[str, ...] = ("x", "y", "width", "height", "rotation", "rotation_x", "rotation_y", "opacity", "z")


@dataclass
class TransformTrack:
    """Keyframe tracks of one layer's animated transform.

    Attributes:
        tracks: Track of each animated property, keyed by property name (an entry of :data:`ANIMATABLE`).
    """

    tracks: dict[str, keyframes.KeyframeTrack] = field(default_factory=dict)


def from_keyframes(data: Mapping[str, Sequence[Mapping[str, float | str]]]) -> TransformTrack:
    """Build a :class:`TransformTrack` from ``{property: [{"t": ..., "value": ..., "easing": ...}]}``.

    Each property's keyframes are sorted by time; ``easing`` defaults to ``"linear"``.

    Args:
        data: Keyframe entries (time in seconds) keyed by animatable property name.

    Returns:
        One track per property, in the order the properties appear in ``data``.

    Raises:
        ValueError: ``data`` names a property outside :data:`ANIMATABLE`, or a track repeats a time.
    """
    tracks: dict[str, keyframes.KeyframeTrack] = {}
    for name, entries in data.items():
        if name not in ANIMATABLE:
            raise ValueError(f"{name!r} is not animatable; expected one of {ANIMATABLE}")
        keyed = [
            keyframes.Keyframe(
                t=float(entry["t"]),
                value=float(entry["value"]),
                easing=str(entry.get("easing", "linear")),
            )
            for entry in entries
        ]
        tracks[name] = keyframes.track(name, keyed)
    return TransformTrack(tracks)


def sample(track: TransformTrack, t: float) -> Transform:
    """Transform at time ``t`` seconds.

    Properties without a track keep the :class:`Transform` defaults; a tracked property is clamped to
    its first/last keyframe outside its keyed range.

    Args:
        track: Tracks of the animated transform.
        t: Time in seconds.

    Returns:
        The sampled transform.

    Raises:
        ValueError: A track is empty or names an unknown easing, or a sampled value violates a
            Transform field constraint (e.g. a non-positive width, opacity outside [0, 1]).
    """
    values = Transform().model_dump()
    for name, keyed in track.tracks.items():
        values[name] = keyframes.interpolate(keyed, t)
    return Transform(**values)


def samples(track: TransformTrack, duration_s: float, fps: int = 30) -> list[tuple[int, Transform]]:
    """Sample ``track`` once per displayed frame of a ``duration_s`` long clip.

    Returns ``(frame, transform)`` pairs for frames ``0 .. n - 1`` with ``n = round(duration_s * fps)``,
    each sampled at ``frame / fps``.

    Raises:
        ValueError: ``fps`` is not positive or ``duration_s`` is negative.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if duration_s < 0:
        raise ValueError(f"duration_s must be non-negative, got {duration_s}")
    return [(frame, sample(track, frame / fps)) for frame in range(round(duration_s * fps))]


def _lerp(a: float, b: float, weight: float) -> float:
    """Linear blend of two numbers; the endpoints are exact."""
    if weight == 0.0:
        return a
    if weight == 1.0:
        return b
    return a + (b - a) * weight


def _lerp_optional(a: float | None, b: float | None, weight: float) -> float | None:
    """Blend two optional numbers; an unset side keeps the set one."""
    if a is None or b is None:
        return b if a is None else a
    return _lerp(a, b, weight)


def merge(a: Transform, b: Transform, weight: float) -> Transform:
    """Linear blend of two transforms: ``weight`` 0 is ``a``, 1 is ``b``.

    Every numeric field is interpolated. The optional sizes (``width``/``height``) blend only when both
    sides set them; otherwise the set value survives. ``fit`` is categorical, so it takes ``b``'s value
    from ``weight >= 0.5`` on and ``a``'s below.

    Args:
        a: Transform at weight 0.
        b: Transform at weight 1.
        weight: Blend factor in [0, 1].

    Returns:
        The blended transform.

    Raises:
        ValueError: ``weight`` is outside [0, 1], or the blend violates a Transform field constraint.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    return Transform(
        x=_lerp(a.x, b.x, weight),
        y=_lerp(a.y, b.y, weight),
        anchor=(_lerp(a.anchor[0], b.anchor[0], weight), _lerp(a.anchor[1], b.anchor[1], weight)),
        width=_lerp_optional(a.width, b.width, weight),
        height=_lerp_optional(a.height, b.height, weight),
        fit=b.fit if weight >= 0.5 else a.fit,
        scale=_lerp(a.scale, b.scale, weight),
        rotation=_lerp(a.rotation, b.rotation, weight),
        rotation_x=_lerp(a.rotation_x, b.rotation_x, weight),
        rotation_y=_lerp(a.rotation_y, b.rotation_y, weight),
        z=_lerp(a.z, b.z, weight),
        opacity=_lerp(a.opacity, b.opacity, weight),
    )


def to_dict(track: TransformTrack) -> dict[str, list[dict[str, float | str]]]:
    """Serialise ``track`` to the plain dict :func:`from_keyframes` reads back (JSON-friendly)."""
    return {
        name: [{"t": kf.t, "value": kf.value, "easing": kf.easing} for kf in keyed.keyframes]
        for name, keyed in track.tracks.items()
    }
