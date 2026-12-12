"""Bar charts (Manim's ``BarChart``) as a layer.

Values map to bars around a zero baseline (negative values grow downward), with
an optional axis line, category labels under each slot and value labels above
(or below) the bars. Rendering is plain Pillow and deterministic: the same spec
always yields the same image, and the whole thing is cached per spec by the
compositor.
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import find_font, load_font
from .schemas import ChartSource

# A calm default palette; ``ChartSource.colors`` overrides it per bar.
_PALETTE = ("#7aa2ff", "#64d8cb", "#ffd866", "#ff6e9c", "#bd93f9", "#8dff8d", "#ffb86c", "#8be9fd")


def _bar_color(spec: ChartSource, index: int) -> tuple[int, int, int, int]:
    colors = spec.colors or list(_PALETTE)
    return rgba(colors[index % len(colors)])


def render_chart(spec: ChartSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    values = spec.values
    vmax = max(0.0, *values)
    vmin = min(0.0, *values)
    span = vmax - vmin
    if span <= 0:
        span = 1.0
    area_w, area_h = spec.width * width, spec.height * height
    left = (width - area_w) / 2
    top = (height - area_h) / 2
    # Zero baseline: the fraction of the area above it is vmax / span.
    zero_y = top + area_h * (vmax / span)

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.line((left, zero_y, left + area_w, zero_y), fill=(255, 255, 255, 90), width=1)

    label_size = max(4, round(spec.size * height))
    font_path = find_font("".join(spec.labels) or "0")
    font = load_font(font_path, label_size)
    slot = area_w / len(values)
    bar_w = slot * 0.7
    for index, value in enumerate(values):
        x0 = left + index * slot + (slot - bar_w) / 2
        bar_h = abs(value) / span * area_h
        y0 = zero_y - bar_h if value >= 0 else zero_y
        draw.rectangle((x0, y0, x0 + bar_w, y0 + bar_h), fill=_bar_color(spec, index))
        if index < len(spec.labels):
            draw.text(
                (x0 + bar_w / 2, top + area_h + label_size * 0.4),
                spec.labels[index],
                font=font,
                fill=(255, 255, 255, 220),
                anchor="ma",
            )
        if spec.show_values:
            text = f"{value:g}"
            above = value >= 0
            draw.text(
                (x0 + bar_w / 2, y0 - label_size * 0.4 if above else y0 + bar_h + label_size * 0.4),
                text,
                font=font,
                fill=(255, 255, 255, 220),
                anchor="mb" if above else "ma",
            )
    return img
