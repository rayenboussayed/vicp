"""Number lines (Manim's ``NumberLine``) as a layer.

A horizontal line spanning ``[start, end]`` with evenly spaced ticks and numeric
labels, plus optional dot markers (and their labels) above the line. Rendering
is plain Pillow and deterministic; the compositor caches it per spec.
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import find_font, load_font
from .schemas import NumberLineSource


def nice_step(start: float, end: float, target: int = 10) -> float:
    """A 1/2/5 x 10^k tick step giving roughly ``target`` ticks."""
    if end <= start:
        raise ValueError("end must be greater than start")
    raw = (end - start) / max(1, target)
    magnitude = float(10 ** math.floor(math.log10(raw)))
    for multiple in (1, 2, 5, 10):
        if raw <= multiple * magnitude:
            return float(multiple) * magnitude
    return 10 * magnitude  # pragma: no cover - the loop always returns


def tick_values(start: float, end: float, step: float) -> list[float]:
    """Every multiple of ``step`` in ``[start, end]`` (inclusive, float-safe)."""
    first = math.ceil(start / step - 1e-9)
    last = math.floor(end / step + 1e-9)
    return [round(index * step, 10) for index in range(first, last + 1)]


def _label(value: float) -> str:
    return f"{value:g}"


def render_number_line(spec: NumberLineSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    if spec.end <= spec.start:
        raise ValueError("end must be greater than start")
    step = nice_step(spec.start, spec.end) if spec.step is None else spec.step
    if step <= 0:
        raise ValueError("step must be positive")
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    line_y = height / 2
    left, right = (width - spec.width * width) / 2, (width + spec.width * width) / 2
    color = rgba(spec.color)
    marker_color = rgba(spec.marker_color)
    font_path = find_font("".join(_label(value) for value in tick_values(spec.start, spec.end, step)) or "0")
    font = load_font(font_path, max(4, round(spec.size * height)))
    draw.line((left, line_y, right, line_y), fill=color, width=max(1, round(height * 0.004)))

    def project(value: float) -> float:
        return left + (value - spec.start) / (spec.end - spec.start) * (right - left)

    tick_half = max(2.0, height * 0.015)
    for value in tick_values(spec.start, spec.end, step):
        x = project(value)
        draw.line((x, line_y - tick_half, x, line_y + tick_half), fill=color, width=1)
        label = _label(value)
        draw.text((x, line_y + tick_half + 2), label, font=font, fill=(255, 255, 255, 200), anchor="ma")
    dot_r = max(2.0, height * 0.012)
    for index, marker in enumerate(spec.markers):
        if not spec.start <= marker <= spec.end:
            continue
        x = project(marker)
        draw.ellipse((x - dot_r, line_y - dot_r, x + dot_r, line_y + dot_r), fill=marker_color)
        label = spec.marker_labels[index] if index < len(spec.marker_labels) else _label(marker)
        draw.text((x, line_y - dot_r - 2), label, font=font, fill=marker_color, anchor="mb")
    return img
