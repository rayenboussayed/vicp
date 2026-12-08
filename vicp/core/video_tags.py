"""Lightweight video understanding tags (OpenMontage #56).

Describes frames and scenes from decoded RGB pixels without heavy ML: per-frame
brightness, contrast and dominant colour, black/static flags, and a coarse scene
label. Pure Python and framework-free; callers decode frames themselves and hand
the pixels in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Rec. 709 luma weights, shared with the colour scopes.
_LUMA_R, _LUMA_G, _LUMA_B = 0.2126, 0.7152, 0.0722

# Mean luma below this is treated as black.
BLACK_MAX_BRIGHTNESS = 16.0
# Channel bucket size used to find the dominant colour.
QUANT_STEP = 32
# A frame is static when the dominant colour matches the previous frame and contrast moves by at most this much.
STATIC_CONTRAST_DELTA = 4.0
# Share of static frames that makes a whole scene read as static.
STATIC_RATIO = 0.5
# Mean contrast above which a non-static scene reads as fast motion.
FAST_MOTION_CONTRAST = 48.0


@dataclass
class FrameTags:
    """Lightweight tags for one frame.

    Attributes:
        timestamp_s: Frame time in seconds.
        brightness: Mean luma in ``0..255``.
        contrast: Standard deviation of luma in ``0..255``.
        dominant_color: Most common colour as ``(r, g, b)`` after quantisation.
        is_black: Whether the frame is (near) black.
        is_static: Whether the frame matches the previous one.
    """

    timestamp_s: float
    brightness: float
    contrast: float
    dominant_color: tuple[int, int, int]
    is_black: bool
    is_static: bool


@dataclass
class SceneTags:
    """Tags for a scene: its span, per-frame tags and a coarse label.

    Attributes:
        start_s: Scene start in seconds.
        end_s: Scene end in seconds.
        frames: Per-frame tags in playback order.
        label: One of ``"black"``, ``"static"``, ``"fast-motion"`` or ``"mixed"``.
    """

    start_s: float
    end_s: float
    frames: list[FrameTags]
    label: str


def _luma(pixel: tuple[int, int, int]) -> float:
    """Rec. 709 luma of one RGB pixel."""
    r, g, b = pixel
    return _LUMA_R * r + _LUMA_G * g + _LUMA_B * b


def _dominant_color(pixels: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    """Most common colour, found by quantising channels into buckets.

    The winning bucket holds the most pixels; its colour is the mean of the
    pixels inside it, so a flat red frame stays exactly red instead of snapping
    to a bucket centre. Ties go to the lowest bucket for determinism.
    """
    buckets: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for pixel in pixels:
        key = (pixel[0] // QUANT_STEP, pixel[1] // QUANT_STEP, pixel[2] // QUANT_STEP)
        buckets.setdefault(key, []).append(pixel)
    if not buckets:
        return (0, 0, 0)
    key = min(buckets, key=lambda k: (-len(buckets[k]), k))
    members = buckets[key]
    return (
        round(sum(p[0] for p in members) / len(members)),
        round(sum(p[1] for p in members) / len(members)),
        round(sum(p[2] for p in members) / len(members)),
    )


def tags_from_frame(
    pixels: list[tuple[int, int, int]],
    timestamp_s: float,
    prev: FrameTags | None = None,
) -> FrameTags:
    """Tag one frame from its decoded RGB pixels.

    ``pixels`` is a flat sequence of ``(r, g, b)`` tuples in any order.
    Brightness is mean luma, contrast the luma standard deviation and the
    dominant colour the most common colour after quantisation. A frame is black
    below :data:`BLACK_MAX_BRIGHTNESS` mean luma, and static when it keeps
    ``prev``'s dominant colour without a contrast jump. An empty frame is tagged
    black with zero contrast.
    """
    lumas = [_luma(p) for p in pixels]
    brightness = sum(lumas) / len(lumas) if lumas else 0.0
    if len(lumas) > 1:
        variance = sum((v - brightness) ** 2 for v in lumas) / len(lumas)
        contrast = math.sqrt(variance)
    else:
        contrast = 0.0
    dominant = _dominant_color(pixels)
    is_static = (
        prev is not None and dominant == prev.dominant_color and abs(contrast - prev.contrast) <= STATIC_CONTRAST_DELTA
    )
    return FrameTags(
        timestamp_s=timestamp_s,
        brightness=brightness,
        contrast=contrast,
        dominant_color=dominant,
        is_black=brightness < BLACK_MAX_BRIGHTNESS,
        is_static=is_static,
    )


def scene_label(frames: list[FrameTags]) -> str:
    """Summarise a scene's frames as ``"black"``, ``"static"``, ``"fast-motion"`` or ``"mixed"``.

    All-black frames label the scene ``"black"``. Otherwise at least
    :data:`STATIC_RATIO` of the frames being static labels it ``"static"``; with
    fewer static frames, a high mean contrast labels it ``"fast-motion"``, and
    anything else is ``"mixed"``. An empty scene is ``"mixed"``.
    """
    if not frames:
        return "mixed"
    if all(f.is_black for f in frames):
        return "black"
    if sum(1 for f in frames if f.is_static) / len(frames) >= STATIC_RATIO:
        return "static"
    if sum(f.contrast for f in frames) / len(frames) >= FAST_MOTION_CONTRAST:
        return "fast-motion"
    return "mixed"


def build_scene(start_s: float, end_s: float, frames: list[FrameTags]) -> SceneTags:
    """Bundle a scene span and its frames, deriving the label."""
    return SceneTags(start_s=start_s, end_s=end_s, frames=list(frames), label=scene_label(frames))


def to_dict(scene: SceneTags) -> dict[str, Any]:
    """Serialize a :class:`SceneTags` to a plain JSON-friendly dict."""
    return {
        "start_s": scene.start_s,
        "end_s": scene.end_s,
        "label": scene.label,
        "frames": [
            {
                "timestamp_s": f.timestamp_s,
                "brightness": f.brightness,
                "contrast": f.contrast,
                "dominant_color": list(f.dominant_color),
                "is_black": f.is_black,
                "is_static": f.is_static,
            }
            for f in scene.frames
        ],
    }
