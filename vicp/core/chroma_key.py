"""Chroma key matting plan (OpenFilm matting feature).

A :class:`KeyPlan` bundles the parameters of ffmpeg's ``chromakey`` and ``despill`` filters for one
green- or blue-screen removal, so matting, render and QC code share the same numbers.
:func:`plan` builds a validated plan, :func:`validate` reports values ffmpeg would reject,
:func:`ffmpeg_filter` renders the filter chain and :func:`to_dict` returns plain data for artifacts.
:func:`apply_key` keys the backdrop out of an image in numpy - the pixel path the compositor's
``chroma`` effect uses - while :func:`ffmpeg_filter` stays the export-render path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

GREEN = (0, 255, 0)
BLUE = (0, 0, 255)

_UNIT_RANGE = (0.0, 1.0)
_CHANNEL_RANGE = (0, 255)
# Largest possible RGB distance (black to white), so pixel distances share the plan's 0..1 scale.
_MAX_DISTANCE = math.sqrt(3) * 255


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


def apply_key(image: Image.Image, key: KeyPlan) -> Image.Image:
    """Key ``key``'s backdrop colour out of ``image``, returning an RGBA image of the same size.

    Per pixel, the RGB distance to the key colour is normalised by the largest possible RGB
    distance so it shares the plan's 0..1 scale. The alpha factor is
    ``smoothstep(similarity, similarity + blend, distance)``: 0 (fully keyed) at or inside
    ``similarity``, 1 (fully kept) from ``similarity + blend``, and the classic ``3t^2 - 2t^3``
    ease between them; a ``blend`` of 0 is a hard threshold. The factor multiplies the image's
    own alpha, so transparent pixels stay transparent. Despill then removes ``despill`` of the
    excess of the key colour's dominant channel over the largest other channel.

    Args:
        image: Any Pillow image; it is converted to RGBA first.
        key: The keying parameters, validated before any pixel is touched.

    Returns:
        An RGBA image the same size as ``image``.

    Raises:
        ValueError: When ``key`` fails :func:`validate`.
    """
    errors = validate(key)
    if errors:
        raise ValueError("; ".join(errors))
    pixels = np.asarray(image.convert("RGBA"), dtype=np.float32)
    rgb, alpha = pixels[..., :3], pixels[..., 3]
    distance = np.linalg.norm(rgb - np.array(key.color, np.float32), axis=2) / _MAX_DISTANCE
    keep = _smoothstep(key.similarity, key.similarity + key.blend, distance)
    spill = int(np.argmax(key.color))
    others = np.delete(rgb, spill, axis=2)
    channel = rgb[..., spill]
    rgb[..., spill] = channel - key.despill * np.maximum(channel - others.max(axis=2), 0.0)
    return Image.fromarray(np.rint(np.dstack([np.clip(rgb, 0, 255), alpha * keep])).astype(np.uint8))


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


def _smoothstep(edge0: float, edge1: float, x: NDArray[np.float32]) -> NDArray[np.float32]:
    """Hermite ramp: 0 at or below ``edge0``, 1 from ``edge1``, ``3t^2 - 2t^3`` in between.

    When ``edge1 <= edge0`` the ramp collapses to a hard step at ``edge0``.
    """
    if edge1 <= edge0:
        step: NDArray[np.float32] = (x > edge0).astype(np.float32)
        return step
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    ramp: NDArray[np.float32] = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return ramp


def _hex_color(color: tuple[int, int, int]) -> str:
    """Render ``color`` as uppercase ``RRGGBB`` hex."""
    return "".join(f"{channel:02X}" for channel in color)


def _format_number(value: float) -> str:
    """Render an ffmpeg option value without trailing zeros."""
    return f"{value:.4f}".rstrip("0").rstrip(".")
