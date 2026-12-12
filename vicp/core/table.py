"""Table rendering (Manim's ``Table`` mobject) as a layer.

A table is a grid of short text cells with an optional highlighted header row,
thin grid lines and a rounded row background. Layout is deterministic: column
widths come from the widest cell in each column, the whole grid is centred in
the frame, and the font shrinks (once) when the table would not fit.

Text is drawn with the same font discovery and loading as every other vicp text
path (:mod:`vicp.core.media.text`), so CJK/Arabic cells get a covering face.
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import find_font, load_font, text_width
from .schemas import TableSource


def _column_widths(rows: list[list[str]], font_path: str, size: int, pad: int) -> list[float]:
    columns = max(len(row) for row in rows)
    return [
        max((text_width(row[index], font_path, size) for row in rows if index < len(row)), default=0.0) + 2 * pad
        for index in range(columns)
    ]


def render_table(spec: TableSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    rows = spec.rows
    joined = "".join("".join(row) for row in rows)
    if not joined.strip():
        raise ValueError("table has no text")

    size = max(4, round(spec.size * height))
    pad = max(1, round(spec.cell_padding * height))
    font_path = find_font(joined)
    widths = _column_widths(rows, font_path, size, pad)
    # One shrink pass so a wide or tall table fits the frame; cell text stays centred.
    available = width * 0.95
    width_factor = available / sum(widths) if sum(widths) > available else 1.0
    height_needed = round(size * 1.5) * len(rows)
    height_factor = height * 0.95 / height_needed if height_needed > height * 0.95 else 1.0
    factor = min(width_factor, height_factor)
    if factor < 1.0:
        size = max(4, round(size * factor))
        pad = max(1, round(pad * factor))
        widths = _column_widths(rows, font_path, size, pad)
    font = load_font(font_path, size)
    row_height = round(size * 1.5)
    total_w = sum(widths)
    total_h = row_height * len(rows)
    left = (width - total_w) / 2
    top = (height - total_h) / 2

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    text_color = rgba(spec.color)
    header_color = rgba(spec.header_color)
    grid = (255, 255, 255, 48)
    for row_index, row in enumerate(rows):
        y0 = top + row_index * row_height
        if spec.header and row_index == 0:
            # Header band: translucent accent fill behind the first row.
            draw.rectangle((left, y0, left + total_w, y0 + row_height), fill=(*header_color[:3], 60))
        x0 = left
        for column_index, cell_width in enumerate(widths):
            text = row[column_index] if column_index < len(row) else ""
            if text:
                draw.text(
                    (x0 + cell_width / 2, y0 + row_height / 2),
                    text,
                    font=font,
                    fill=header_color if spec.header and row_index == 0 else text_color,
                    anchor="mm",
                )
            if column_index:
                draw.line((x0, y0, x0, y0 + row_height), fill=grid, width=1)
            x0 += cell_width
        draw.line((left, y0, left + total_w, y0), fill=grid, width=1)
    draw.line((left, top + total_h, left + total_w, top + total_h), fill=grid, width=1)
    if spec.matrix:
        # Matrix brackets: a vertical rule with short serifs on each side.
        bracket = rgba(spec.color)
        arm = max(2.0, row_height * 0.2)
        stroke = max(2, round(size * 0.08))
        for x_edge, inward in ((left, 1), (left + total_w, -1)):
            draw.line((x_edge, top, x_edge, top + total_h), fill=bracket, width=stroke)
            draw.line((x_edge, top, x_edge + inward * arm, top), fill=bracket, width=stroke)
            draw.line((x_edge, top + total_h, x_edge + inward * arm, top + total_h), fill=bracket, width=stroke)
    return img
