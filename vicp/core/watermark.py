"""Watermark/branding overlay (OpenFilm/OpenMontage).

A :class:`Watermark` describes a logo or branding still laid over the frame:
which image, which corner, how opaque, how large relative to the frame width and
how far it sits from the edges. :func:`validate` reports configuration errors
without raising, while :func:`overlay_filter` and :func:`ffmpeg_args` turn a
watermark into a reusable ``filter_complex`` fragment and the matching input,
graph and mapping arguments.

The graph assumes two ffmpeg inputs: ``0`` is the program video and ``1`` (by
default) is the watermark still. The still is converted to RGBA so opacity can
be applied without tinting, scaled from the frame width to keep its aspect
ratio, then composited. Corner expressions are resolved by ffmpeg at render time
from ``W``/``H`` (program) and ``w``/``h`` (watermark), so one fragment works
for any frame the encoder sees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Position = Literal["top_left", "top_right", "bottom_left", "bottom_right", "center"]

POSITIONS: tuple[Position, ...] = ("top_left", "top_right", "bottom_left", "bottom_right", "center")


@dataclass(frozen=True)
class Watermark:
    """One branding overlay.

    ``image_path`` is the watermark still (PNG with alpha works best),
    ``position`` anchors it to a corner or the centre of the frame, ``opacity``
    is the alpha multiplier from 0 (invisible) to 1 (opaque), ``scale`` is the
    rendered width as a fraction of the frame width and ``margin_px`` is the
    distance kept from the nearest edges (ignored when centred).
    """

    image_path: str
    position: Position = "bottom_right"
    opacity: float = 1.0
    scale: float = 0.15
    margin_px: int = 24


def validate(watermark: Watermark) -> list[str]:
    """Return every problem with ``watermark``; an empty list means it is usable."""
    errors: list[str] = []
    if watermark.position not in POSITIONS:
        errors.append(f"unknown position {watermark.position!r}; expected one of {', '.join(POSITIONS)}")
    if not 0.0 <= watermark.opacity <= 1.0:
        errors.append(f"opacity must be between 0 and 1, got {watermark.opacity!r}")
    if not 0.0 < watermark.scale <= 1.0:
        errors.append(f"scale must be greater than 0 and at most 1, got {watermark.scale!r}")
    if watermark.margin_px < 0:
        errors.append(f"margin_px must not be negative, got {watermark.margin_px}")
    return errors


def _format_number(value: float) -> str:
    """Render a float as a compact decimal without an exponent, which ffmpeg parses."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _position_xy(position: str, margin: int) -> str:
    """Return the ``overlay`` x/y expressions for ``position``.

    Raises:
        ValueError: if ``position`` is not one of :data:`POSITIONS`.
    """
    if position == "top_left":
        return f"x={margin}:y={margin}"
    if position == "top_right":
        return f"x=W-w-{margin}:y={margin}"
    if position == "bottom_left":
        return f"x={margin}:y=H-h-{margin}"
    if position == "bottom_right":
        return f"x=W-w-{margin}:y=H-h-{margin}"
    if position == "center":
        return "x=(W-w)/2:y=(H-h)/2"
    raise ValueError(f"unknown position {position!r}")


def overlay_filter(
    watermark: Watermark,
    width: int,
    height: int,
    input_label: str = "1:v",
    output_label: str = "wm",
) -> str:
    """Return the ``filter_complex`` fragment compositing ``watermark`` over ``[0:v]``.

    The watermark stream ``input_label`` is made RGBA, given the watermark
    opacity, scaled to ``round(width * scale)`` pixels wide with its aspect
    ratio preserved and overlaid at the configured corner with ``margin_px`` of
    clearance. The composited result is labelled ``output_label``.

    Raises:
        ValueError: if ``width``/``height`` is not positive or the position is
            unknown.
    """
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    scaled_width = max(1, round(width * watermark.scale))
    scaled_label = f"{output_label}_src"
    xy = _position_xy(watermark.position, watermark.margin_px)
    alpha = _format_number(watermark.opacity)
    return (
        f"[{input_label}]format=rgba,colorchannelmixer=aa={alpha},scale={scaled_width}:-1[{scaled_label}];"
        f"[0:v][{scaled_label}]overlay={xy}[{output_label}]"
    )


def ffmpeg_args(watermark: Watermark, width: int, height: int) -> list[str]:
    """Return the ``-i`` / ``-filter_complex`` / ``-map`` arguments for ``watermark``.

    Add these after the program input so the watermark lands on input ``1``,
    matching the default ``input_label`` used by :func:`overlay_filter`.
    """
    return [
        "-i",
        watermark.image_path,
        "-filter_complex",
        overlay_filter(watermark, width, height),
        "-map",
        "[wm]",
    ]
