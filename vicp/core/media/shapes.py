"""Shape geometry helpers: outline polylines and dashed strokes.

`shape_paths` returns the outline of every :class:`~vicp.core.schemas.ShapeSource`
shape as one or more polylines. The compositor uses it for dashed strokes
(Manim's `DashedLine`/`DashedVMobject` style) while solid fills keep their
native Pillow drawing. Coordinates are in the (already supersampled) box.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

from ..schemas import ShapeSource

Point = tuple[float, float]
_ELLIPSE_STEPS = 64
_ARC_STEPS = 32


def ellipse_points(cx: float, cy: float, rx: float, ry: float, steps: int = _ELLIPSE_STEPS) -> list[Point]:
    """Closed ellipse polyline."""
    points = [
        (cx + rx * math.cos(2 * math.pi * i / steps), cy + ry * math.sin(2 * math.pi * i / steps)) for i in range(steps)
    ]
    return [*points, points[0]]


def rounded_rect_points(width: float, height: float, radius: float) -> list[Point]:
    """Closed rounded-rectangle polyline (quarter arcs joined by straight sides)."""
    radius = max(0.0, min(radius, width / 2, height / 2))
    points: list[Point] = []
    corners = (
        (width - radius, height - radius, 0),
        (radius, height - radius, 90),
        (radius, radius, 180),
        (width - radius, radius, 270),
    )
    for cx, cy, start in corners:
        for step in range(9):
            angle = math.radians(start + 90 * step / 8)
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return [*points, points[0]]


def brace_points(width: float, height: float) -> list[Point]:
    """Polyline for a curly brace (Manim Brace).

    Tips and the centre point sit on the baseline (``height``); the long arms
    run at half height, joined by quarter-arc-ish quadratic curves.
    """
    radius = min(height, width / 8)
    mid = height
    points: list[Point] = []

    def quad(p0: Point, p1: Point, p2: Point) -> None:
        for step in range(13):
            t = step / 12
            points.append(
                (
                    (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                    (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1],
                )
            )

    half = width / 2
    quad((0, mid), (0, mid / 2), (radius, mid / 2))
    points.append((half - radius, mid / 2))
    quad((half - radius, mid / 2), (half, mid / 2), (half, mid))
    quad((half, mid), (half, mid / 2), (half + radius, mid / 2))
    points.append((width - radius, mid / 2))
    quad((width - radius, mid / 2), (width, mid / 2), (width, mid))
    return points


def _star_points(cx: float, cy: float, outer: float, points: int) -> list[Point]:
    result = [
        (
            cx + (outer if index % 2 == 0 else outer * 0.45) * math.sin(math.pi * index / points),
            cy - (outer if index % 2 == 0 else outer * 0.45) * math.cos(math.pi * index / points),
        )
        for index in range(2 * points)
    ]
    return [*result, result[0]]


def _arrow_points(width: float, height: float) -> list[Point]:
    cy = height / 2
    shaft, head = height * 0.36, width * 0.62
    points = [
        (0, cy - shaft / 2),
        (head, cy - shaft / 2),
        (head, 0),
        (width, cy),
        (head, height),
        (head, cy + shaft / 2),
        (0, cy + shaft / 2),
    ]
    return [*points, points[0]]


def _arc_points(width: float, height: float, start_angle: float, sweep: float) -> list[Point]:
    """Points of an arc from ``start_angle`` sweeping clockwise on screen (y grows down)."""
    cx, cy, rx, ry = width / 2, height / 2, width / 2, height / 2
    points = []
    for step in range(_ARC_STEPS + 1):
        angle = math.radians(start_angle + sweep * step / _ARC_STEPS)
        points.append((cx + rx * math.cos(angle), cy + ry * math.sin(angle)))
    return points


def annulus_hole(width: float, height: float, radius: float) -> tuple[float, float, float, float]:
    """Hole ellipse (cx, cy, rx, ry) of an annulus: the outer ellipse scaled by 2*radius.

    Shared by the solid and dashed renderers so the two can never drift; the
    scale is capped just below 1 so a maximal radius keeps a hairline ring.
    """
    k = min(0.99, 2 * radius)
    return width / 2, height / 2, width / 2 * k, height / 2 * k


def shape_paths(spec: ShapeSource, width: float, height: float) -> list[list[Point]]:
    """Outline polylines for ``spec`` in a ``width`` x ``height`` box.

    One path for open/closed single outlines (rect, rounded, circle, ellipse,
    ring, triangle, star, arrow, line, brace, arc, polygon) and one path per
    stroked line for grid and cross.
    """
    cx, cy, radius = width / 2, height / 2, min(width, height) / 2
    shape = spec.shape
    if shape == "rect":
        return [[(0, 0), (width, 0), (width, height), (0, height), (0, 0)]]
    if shape == "rounded":
        return [rounded_rect_points(width, height, spec.radius * min(width, height))]
    if shape == "circle":
        return [ellipse_points(cx, cy, radius, radius)]
    if shape in ("ellipse", "ring"):
        return [ellipse_points(cx, cy, width / 2, height / 2)]
    if shape == "triangle":
        return [[(cx, 0), (width, height), (0, height), (cx, 0)]]
    if shape == "star":
        return [_star_points(cx, cy, radius, spec.points)]
    if shape == "arrow":
        return [_arrow_points(width, height)]
    if shape == "line":
        return [[(0, cy), (width, cy)]]
    if shape == "brace":
        return [brace_points(width, height)]
    if shape == "arc":
        return [_arc_points(width, height, spec.start_angle, spec.sweep)]
    if shape == "polygon":
        points = [
            (
                cx + radius * math.sin(2 * math.pi * index / spec.points),
                cy - radius * math.cos(2 * math.pi * index / spec.points),
            )
            for index in range(spec.points)
        ]
        return [[*points, points[0]]]
    if shape == "grid":
        cells = max(1, spec.points)
        paths: list[list[Point]] = []
        for index in range(cells + 1):
            # Each axis is spaced by its own extent, like the solid renderer.
            pos_x = index * (width - 1) / cells
            pos_y = index * (height - 1) / cells
            paths.append([(pos_x, 0), (pos_x, height - 1)])
            paths.append([(0, pos_y), (width - 1, pos_y)])
        return paths
    if shape == "annulus":
        # Ring outline: the outer ellipse plus the hole (same geometry as the solid path).
        hole_cx, hole_cy, hole_rx, hole_ry = annulus_hole(width, height, spec.radius)
        return [ellipse_points(cx, cy, width / 2, height / 2), ellipse_points(hole_cx, hole_cy, hole_rx, hole_ry)]
    if shape == "sector":
        # Pie outline: the arc plus the two radii back to the center. Manim angles are
        # counter-clockwise in y-up space, which is clockwise on screen.
        sweep = math.radians(spec.angle)
        arc = [
            (
                cx + width / 2 * math.cos(-sweep * step / _ARC_STEPS),
                cy + height / 2 * math.sin(-sweep * step / _ARC_STEPS),
            )
            for step in range(_ARC_STEPS + 1)
        ]
        return [[(cx, cy), *arc, (cx, cy)]]
    if shape == "polar_grid":
        # PolarPlane: concentric ellipses plus radial spokes, centered inside the pixel bounds.
        pcx, pcy = (width - 1) / 2, (height - 1) / 2
        rings = spec.points
        paths = []
        for index in range(1, rings + 1):
            k = index / rings
            paths.append(ellipse_points(pcx, pcy, pcx * k, pcy * k))
        for index in range(2 * rings):
            angle = math.pi * index / rings
            paths.append([(pcx, pcy), (pcx + pcx * math.cos(angle), pcy + pcy * math.sin(angle))])
        return paths
    if shape == "polyline":
        # Manim Polyline (open) / Polygon(*vertices) (closed): explicit box points.
        points = [(x * (width - 1), y * (height - 1)) for x, y in spec.vertices]
        return [[*points, points[0]] if spec.closed and len(points) > 2 else points]
    if shape == "double_arrow":
        # Manim DoubleArrow: a shaft with a head outline at each end.
        head = min(height / 2, width * 0.2)
        return [
            [(head, cy), (width - 1 - head, cy)],
            [(0, cy), (head, cy - head), (head, cy + head), (0, cy)],
            [(width - 1, cy), (width - 1 - head, cy - head), (width - 1 - head, cy + head), (width - 1, cy)],
        ]
    if shape == "elbow":
        # Right-angle connector (Manim Elbow): down the left edge, then across.
        return [[(0, 0), (0, height - 1), (width - 1, height - 1)]]
    if shape == "polygram":
        # Connect every ``step``-th vertex; a non-coprime step yields several loops.
        n = spec.points
        vertices = [
            (cx + radius * math.sin(2 * math.pi * index / n), cy - radius * math.cos(2 * math.pi * index / n))
            for index in range(n)
        ]
        loops: list[list[Point]] = []
        seen: set[int] = set()
        for start in range(n):
            if start in seen:
                continue
            loop: list[Point] = []
            index = start
            while index not in seen:
                seen.add(index)
                loop.append(vertices[index])
                index = (index + spec.step) % n
            loops.append([*loop, loop[0]])
        return loops
    # cross
    return [[(0, 0), (width - 1, height - 1)], [(width - 1, 0), (0, height - 1)]]


def dashed_paths(draw: Any, paths: list[list[Point]], fill: Any, width: int, dash: float) -> None:
    """Stroke ``paths`` with dashes of length ``dash`` (pixels) and 0.6x gaps."""
    if dash <= 0:
        return
    # Sub-pixel dashes are invisible anyway, and a dash below one ulp makes the
    # advance loop stop making progress (an infinite loop).
    dash = max(dash, 1.0)
    gap = dash * 0.6
    for points in paths:
        drawing, remaining = True, dash
        for (x0, y0), (x1, y1) in itertools.pairwise(points):
            length = math.hypot(x1 - x0, y1 - y0)
            if length <= 0:
                continue
            travelled = 0.0
            while travelled < length:
                step = min(remaining, length - travelled)
                if drawing:
                    t0, t1 = travelled / length, (travelled + step) / length
                    draw.line(
                        (
                            (x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0),
                            (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1),
                        ),
                        fill=fill,
                        width=width,
                    )
                travelled += step
                remaining -= step
                if remaining <= 1e-9:
                    drawing = not drawing
                    remaining = dash if drawing else gap
