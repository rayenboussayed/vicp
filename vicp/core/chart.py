"""Bar and pie charts (Manim's ``BarChart`` and pie charts) as a layer.

Bar mode maps values to bars around a zero baseline (negative values grow
downward), with an optional axis line, category labels under each slot and
value labels above (or below) the bars. Pie mode draws proportional wedges of
the positive values with labels outside each wedge. Rendering is plain Pillow
and deterministic: the same spec always yields the same image, and the whole
thing is cached per spec by the compositor.
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import find_font, load_font
from .schemas import ChartSource

# A calm default palette; ``ChartSource.colors`` overrides it per bar.
_PALETTE = ("#7aa2ff", "#64d8cb", "#ffd866", "#ff6e9c", "#bd93f9", "#8dff8d", "#ffb86c", "#8be9fd")


def _bar_color(spec: ChartSource, index: int) -> tuple[int, int, int, int]:
    colors = spec.colors or list(_PALETTE)
    return rgba(colors[index % len(colors)])


def _render_pie(spec: ChartSource, width: int, height: int) -> Image.Image:
    """Proportional wedges of the positive values, labelled outside each one."""
    values = [max(0.0, value) for value in spec.values]
    total = sum(values)
    if total <= 0:
        raise ValueError("pie chart needs at least one positive value")
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    box = (
        (width - spec.width * width) / 2,
        (height - spec.height * height) / 2,
        (width + spec.width * width) / 2,
        (height + spec.height * height) / 2,
    )
    radius = min(box[2] - box[0], box[3] - box[1]) / 2
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    font = load_font(find_font("".join(spec.labels) or "0"), max(4, round(spec.size * height)))
    angle = -90.0  # start at 12 o'clock
    for index, value in enumerate(values):
        if value <= 0:
            continue
        sweep = 360.0 * value / total
        draw.pieslice(box, start=angle, end=angle + sweep, fill=_bar_color(spec, index))
        if index < len(spec.labels):
            mid = math.radians(angle + sweep / 2)
            draw.text(
                (cx + radius * 1.15 * math.cos(mid), cy + radius * 1.15 * math.sin(mid)),
                spec.labels[index],
                font=font,
                fill=(255, 255, 255, 220),
                anchor="mm",
            )
        angle += sweep
    return img


def interpolate_values(spec: ChartSource, progress: float) -> list[float]:
    """Bar values at ``progress`` in [0, 1], from ``from_values`` to ``values``.

    This is Manim's ``BarChart.change_bar_values``: with no ``from_values``
    the chart is static and the target values are returned unchanged.
    """
    if not spec.from_values:
        return list(spec.values)
    t = min(1.0, max(0.0, progress))
    return [start + (end - start) * t for start, end in zip(spec.from_values, spec.values, strict=True)]


def render_chart(spec: ChartSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    if spec.mode == "pie":
        return _render_pie(spec, width, height)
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
    label_size = max(4, round(spec.size * height))
    font_path = find_font("".join(spec.labels) or "0")
    font = load_font(font_path, label_size)
    if spec.horizontal:
        # Sideways bars: rows instead of columns, the zero baseline is vertical.
        zero_x = left + (0.0 - vmin) / span * area_w
        draw.line((zero_x, top, zero_x, top + area_h), fill=(255, 255, 255, 90), width=1)
        slot = area_h / len(values)
        bar_h = slot * 0.7
        for index, value in enumerate(values):
            y0 = top + index * slot + (slot - bar_h) / 2
            bar_w = abs(value) / span * area_w
            x0 = zero_x - bar_w if value < 0 else zero_x
            draw.rectangle((x0, y0, x0 + bar_w, y0 + bar_h), fill=_bar_color(spec, index))
            if index < len(spec.labels):
                draw.text(
                    (left - 2, y0 + bar_h / 2), spec.labels[index], font=font, fill=(255, 255, 255, 220), anchor="rm"
                )
            if spec.show_values:
                end = x0 if value < 0 else x0 + bar_w
                draw.text(
                    (end + (4 if value >= 0 else -4), y0 + bar_h / 2),
                    f"{value:g}",
                    font=font,
                    fill=(255, 255, 255, 220),
                    anchor="lm" if value >= 0 else "rm",
                )
        return img
    draw.line((left, zero_y, left + area_w, zero_y), fill=(255, 255, 255, 90), width=1)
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
