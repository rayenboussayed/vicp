"""Angle markers (Manim's ``Angle``) as a layer.

Draws two rays from a shared vertex, an arc between them and an optional label
(``"90°"`` by default when ``label`` is empty and ``show_value`` is set). The
angle is symmetric around the horizontal axis pointing right, measured in
degrees counter-clockwise in mathematical orientation (the y axis is flipped
for screen coordinates).
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import find_font, load_font
from .schemas import AngleSource


def render_angle(spec: AngleSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    if not 0 < spec.degrees < 360:
        raise ValueError("degrees must be in (0, 360)")
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = rgba(spec.color)
    vertex = (width / 2, height / 2)
    radius = spec.radius * height
    arm = radius * 2.2
    half = math.radians(spec.degrees) / 2
    # Screen y grows downward, so negate the sine to keep counter-clockwise.
    start, end = -half, half
    for angle in (start, end):
        draw.line(
            (vertex, (vertex[0] + arm * math.cos(angle), vertex[1] - arm * math.sin(angle))),
            fill=color,
            width=spec.line_width,
        )
    if spec.marker == "square":
        # Manim RightAngle: a square at the vertex instead of an arc (a rhombus for other
        # angles), built from the two ray points so it follows the arms exactly.
        first = (vertex[0] + radius * math.cos(start), vertex[1] - radius * math.sin(start))
        second = (vertex[0] + radius * math.cos(end), vertex[1] - radius * math.sin(end))
        corner = (first[0] + second[0] - vertex[0], first[1] + second[1] - vertex[1])
        draw.line((first, corner, second), fill=color, width=spec.line_width)
    else:
        arc_box = (vertex[0] - radius, vertex[1] - radius, vertex[0] + radius, vertex[1] + radius)
        # Pillow angles run clockwise from 3 o'clock, matching screen coordinates.
        draw.arc(arc_box, start=-math.degrees(end), end=-math.degrees(start), fill=color, width=spec.line_width)

    label = spec.label or (f"{spec.degrees:g}°" if spec.show_value else "")
    if label:
        mid = (start + end) / 2
        label_pos = (vertex[0] + radius * 1.25 * math.cos(mid), vertex[1] - radius * 1.25 * math.sin(mid))
        font = load_font(find_font(label), max(4, round(spec.size * height)))
        draw.text(label_pos, label, font=font, fill=color, anchor="mm")
    return img
