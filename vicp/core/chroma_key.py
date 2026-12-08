"""Chroma key matting plan (OpenFilm matting feature).

A :class:`KeyPlan` bundles the parameters of ffmpeg's ``chromakey`` and ``despill`` filters for one
green- or blue-screen removal, so matting, render and QC code share the same numbers.
:func:`plan` builds a validated plan, :func:`validate` reports values ffmpeg would reject,
:func:`ffmpeg_filter` renders the filter chain and :func:`to_dict` returns plain data for artifacts.
Nothing here touches pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GREEN = (0, 255, 0)
BLUE = (0, 0, 255)

_UNIT_RANGE = (0.0, 1.0)
_CHANNEL_RANGE = (0, 255)


@dataclass
class KeyPlan:
    """Parameters for keying one flat backdrop color.

    ``color`` is the RGB backdrop to remove, ``similarity`` how far a pixel may differ from it and
    still be keyed out, ``blend`` the edge softness and ``despill`` how much reflected backdrop light
    is removed from the subject.
    """

    color: tuple[int, int, int]
    similarity: float
    blend: float
    despill: float


def plan(
    color: tuple[int, int, int] = GREEN,
    similarity: float = 0.1,
    blend: float = 0.1,
    despill: float = 0.5,
) -> KeyPlan:
    """Build a :class:`KeyPlan`, raising ``ValueError`` when any value is out of range."""
    key_plan = KeyPlan(color=color, similarity=similarity, blend=blend, despill=despill)
    errors = validate(key_plan)
    if errors:
        raise ValueError("; ".join(errors))
    return key_plan


def validate(p: KeyPlan) -> list[str]:
    """Return one error per invalid value in ``p`` (empty when it is usable)."""
    errors: list[str] = []
    for index, channel in enumerate(p.color):
        if not _within(channel, _CHANNEL_RANGE):
            errors.append(f"color channel {index} {channel} outside {_CHANNEL_RANGE[0]}..{_CHANNEL_RANGE[1]}")
    for name, value in (("similarity", p.similarity), ("blend", p.blend), ("despill", p.despill)):
        if not _within(value, _UNIT_RANGE):
            errors.append(f"{name} {value:g} outside {_UNIT_RANGE[0]:g}..{_UNIT_RANGE[1]:g}")
    return errors


def ffmpeg_filter(p: KeyPlan) -> str:
    """Return the ffmpeg filter chain (``chromakey`` then ``despill``) for ``p``."""
    spill = "green" if p.color[1] >= p.color[2] else "blue"
    return (
        f"chromakey=0x{_hex_color(p.color)}:{_format_number(p.similarity)}:{_format_number(p.blend)}"
        f",despill=type={spill}:mix={_format_number(p.despill)}"
    )


def to_dict(p: KeyPlan) -> dict[str, float | list[int]]:
    """Return ``p`` as JSON-friendly plain data."""
    return {
        "color": list(p.color),
        "similarity": p.similarity,
        "blend": p.blend,
        "despill": p.despill,
    }


def _within(value: float, bounds: tuple[float, float]) -> bool:
    """True when ``value`` is finite and inside the inclusive ``bounds``."""
    return math.isfinite(value) and bounds[0] <= value <= bounds[1]


def _hex_color(color: tuple[int, int, int]) -> str:
    """Render ``color`` as uppercase ``RRGGBB`` hex."""
    return "".join(f"{channel:02X}" for channel in color)


def _format_number(value: float) -> str:
    """Render an ffmpeg option value without trailing zeros."""
    return f"{value:.4f}".rstrip("0").rstrip(".")
