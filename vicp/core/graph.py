"""Node-link graph diagrams (Manim's ``Graph`` / ``DiGraph``) as a layer.

Nodes are placed on a circle (or a near-square grid inside the diagram area),
edges run between node borders so they never cover a label, and directed edges
get a triangular arrowhead. Node labels are drawn centered in each node. The
rendering is plain Pillow and deterministic: the same spec always yields the
same image, and the compositor caches it per spec.
"""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import FontType, find_font, load_font
from .schemas import GraphSource


def _positions(spec: GraphSource, width: int, height: int) -> tuple[dict[str, tuple[float, float]], float]:
    """Node centers in the diagram area plus the closest distance between two centers.

    The spacing lets the renderer shrink nodes on a dense layout instead of
    letting them swallow every edge.
    """
    area_w, area_h = spec.width * width, spec.height * height
    left, top = (width - area_w) / 2, (height - area_h) / 2
    radius = max(1.0, spec.node_size * height)
    cx, cy = left + area_w / 2, top + area_h / 2
    count = len(spec.nodes)
    if spec.layout == "grid":
        columns = math.ceil(math.sqrt(count))
        rows = math.ceil(count / columns)
        step_x = area_w / columns
        step_y = area_h / rows
        positions = {
            name: (left + step_x * (index % columns + 0.5), top + step_y * (index // columns + 0.5))
            for index, name in enumerate(spec.nodes)
        }
        return positions, (min(step_x, step_y) if count > 1 else math.inf)
    # Keep the ring inside the area: leave room for the node radius on each side.
    ring = max(radius + 1.0, min(area_w, area_h) / 2 - radius)
    positions = {
        name: (
            cx + ring * math.cos(2 * math.pi * index / count - math.pi / 2),
            cy + ring * math.sin(2 * math.pi * index / count - math.pi / 2),
        )
        for index, name in enumerate(spec.nodes)
    }
    # Chord between neighbouring ring nodes.
    spacing = 2 * ring * math.sin(math.pi / count) if count > 1 else math.inf
    return positions, spacing


def label_color(node: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Dark label on a light node, light label on a dark one (perceived luminance)."""
    luma = 0.299 * node[0] + 0.587 * node[1] + 0.114 * node[2]
    return (20, 20, 28, 255) if luma > 140 else (245, 245, 250, 255)


def fit_label(label: str, font: FontType, max_width: float) -> str:
    """Shortest prefix of ``label`` that fits ``max_width`` with an ellipsis.

    Empty when not even the ellipsis fits, so a tiny node never draws a label
    wider than itself.
    """
    if font.getlength(label) <= max_width:
        return label
    while label and font.getlength(f"{label}\u2026") > max_width:
        label = label[:-1]
    return f"{label}\u2026" if label else ""


def _arrowhead(
    draw: ImageDraw.ImageDraw,
    tip: tuple[float, float],
    direction: tuple[float, float],
    size: float,
    fill: tuple[int, int, int, int],
) -> None:
    """Filled triangle at ``tip`` pointing along the unit ``direction``."""
    ux, uy = direction
    base = (tip[0] - ux * size, tip[1] - uy * size)
    perp = (-uy * size * 0.45, ux * size * 0.45)
    draw.polygon([tip, (base[0] + perp[0], base[1] + perp[1]), (base[0] - perp[0], base[1] - perp[1])], fill=fill)


def _self_loop(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    radius: float,
    fill: tuple[int, int, int, int],
    stroke: int,
    directed: bool,
) -> None:
    """A small loop above the node for a self-edge; directed loops get an arrowhead."""
    x, y = center
    loop_r = max(2.0, radius * 0.8)
    draw.ellipse((x - loop_r, y - radius - 2 * loop_r, x + loop_r, y - radius), outline=fill, width=stroke)
    if directed:
        _arrowhead(draw, (x, y - radius), (0.0, 1.0), max(3.0, radius * 0.6), fill)


def render_graph(spec: GraphSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    positions, spacing = _positions(spec, width, height)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Dense layouts shrink the nodes (never below a pixel) so edges stay visible.
    base_radius = max(1.0, spec.node_size * height)
    radius = min(base_radius, spacing / 2.5) if math.isfinite(spacing) else base_radius
    radius = max(1.0, radius)
    edge_color = rgba(spec.edge_color)
    node_color = rgba(spec.color)
    stroke = max(1, round(radius * 0.15))
    for tail, head in spec.edges:
        (x0, y0), (x1, y1) = positions[tail], positions[head]
        if tail == head:
            _self_loop(draw, (x0, y0), radius, edge_color, stroke, spec.directed)
            continue
        dx, dy = x1 - x0, y1 - y0
        distance = math.hypot(dx, dy)
        ux, uy = dx / distance, dy / distance
        start = (x0 + ux * radius, y0 + uy * radius)
        end = (x1 - ux * radius, y1 - uy * radius)
        draw.line((start, end), fill=edge_color, width=stroke)
        if spec.directed:
            _arrowhead(draw, end, (ux, uy), max(3.0, radius * 0.6), edge_color)
    font = load_font(find_font("".join(spec.nodes)), max(4, round(spec.label_size * height)))
    for name, (x, y) in positions.items():
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=node_color)
        label = fit_label(name, font, 2 * radius - 2)
        if label:
            draw.text((x, y), label, font=font, fill=label_color(node_color), anchor="mm")
    return img
