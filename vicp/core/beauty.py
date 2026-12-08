"""Beauty / skin-smoothing filter planning (OpenFilm beauty feature).

A :class:`BeautyPlan` describes a beauty pass: how strongly to smooth skin,
sharpen detail, lift brightness and warm the colour. :func:`plan` builds and
validates one, :func:`validate` reports problems without raising,
:func:`ffmpeg_filter` turns it into ffmpeg ``smartblur`` + ``unsharp`` + ``eq``
filters and :func:`to_dict` serialises it. Pure Python, no framework
dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

_BOUNDS: dict[str, tuple[float, float]] = {
    "smoothing": (0.0, 1.0),
    "sharpen": (0.0, 1.0),
    "brightness": (-1.0, 1.0),
    "warmth": (-1.0, 1.0),
}


@dataclass
class BeautyPlan:
    """Parameters for a beauty / skin-smoothing pass.

    ``smoothing`` blurs skin texture with ``smartblur`` and ``sharpen`` restores
    detail with ``unsharp``; both lie in ``[0, 1]``. ``brightness`` lifts or
    lowers the image and ``warmth`` tilts the colour towards saturation, both in
    ``[-1, 1]`` with 0 meaning untouched.
    """

    smoothing: float = 0.4
    sharpen: float = 0.2
    brightness: float = 0.0
    warmth: float = 0.0


def validate(p: BeautyPlan) -> list[str]:
    """Return every problem with ``p``; an empty list means it is usable."""
    errors: list[str] = []
    for name, (low, high) in _BOUNDS.items():
        value = getattr(p, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{name} must be a number, got {value!r}")
            continue
        if not math.isfinite(value):
            errors.append(f"{name} must be finite, got {value!r}")
        elif value < low or value > high:
            errors.append(f"{name} must be between {low:g} and {high:g}, got {value!r}")
    return errors


def plan(
    smoothing: float = 0.4,
    sharpen: float = 0.2,
    brightness: float = 0.0,
    warmth: float = 0.0,
) -> BeautyPlan:
    """Build a :class:`BeautyPlan`, raising ``ValueError`` when a value is out of range."""
    p = BeautyPlan(
        smoothing=float(smoothing),
        sharpen=float(sharpen),
        brightness=float(brightness),
        warmth=float(warmth),
    )
    errors = validate(p)
    if errors:
        raise ValueError("; ".join(errors))
    return p


def ffmpeg_filter(p: BeautyPlan) -> str:
    """Return an ffmpeg filter chain for ``p``.

    Each pass is emitted only when it would change the picture: ``smartblur``
    for smoothing (its radius grows with the amount), ``unsharp`` for
    sharpening and ``eq`` for brightness or warmth (mapped onto saturation).
    A plan with nothing set returns ``"null"``, ffmpeg's no-op filter.
    """
    parts: list[str] = []
    if p.smoothing > 0.0:
        radius = 1.0 + 4.0 * p.smoothing
        parts.append(f"smartblur=luma_radius={radius:.3f}:luma_strength={p.smoothing:.3f}:luma_threshold=0.0")
    if p.sharpen > 0.0:
        parts.append(f"unsharp=5:5:{p.sharpen:.3f}:5:5:0.0")
    if p.brightness != 0.0 or p.warmth != 0.0:
        parts.append(f"eq=brightness={p.brightness:.3f}:saturation={1.0 + p.warmth:.3f}")
    return ",".join(parts) if parts else "null"


def to_dict(p: BeautyPlan) -> dict[str, float]:
    """Serialise ``p`` to a plain dict."""
    return {
        "smoothing": p.smoothing,
        "sharpen": p.sharpen,
        "brightness": p.brightness,
        "warmth": p.warmth,
    }
