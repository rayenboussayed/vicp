"""Pillow rasteriser for the SVG subset emitted by :mod:`vicp.core.svg_scene`.

The compositor prefers Skia for SVG scene trees when the optional ``skia`` package
imports; this module is the fallback for every other host. It understands exactly the
element vocabulary of the scene-tree factories - ``svg``, ``g``, ``rect``, ``circle``,
``text`` and ``path`` - and ignores everything else. Shapes are drawn on a supersampled
canvas and downsampled, so edges stay smooth without a vector engine.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import NamedTuple

from PIL import Image, ImageColor, ImageDraw

from .text import find_font, load_font

# Affine matrix (a, b, c, d, e, f): x' = a*x + c*y + e, y' = b*x + d*y + f.
Matrix = tuple[float, float, float, float, float, float]
Point = tuple[float, float]
Box = tuple[float, float, float, float]
Color = tuple[int, int, int, int]
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

_NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
_NUMBERS = re.compile(_NUMBER)
_TOKEN = re.compile(rf"[MmLlHhVvCcQqZz]|{_NUMBER}")
_TRANSFORM = re.compile(r"(\w+)\s*\(([^)]*)\)")
_LENGTH = re.compile(rf"({_NUMBER})\s*(?:px)?$")
_SUPERSAMPLE = 2
_CURVE_STEPS = 16
_ANCHORS = {"start": "ls", "middle": "ms", "end": "rs"}


class _Paint(NamedTuple):
    """Colours and stroke width of one element, in device units."""

    fill: Color | None
    stroke: Color | None
    width: float


# -------------------------------------------------------------------------------------------- geometry
def _multiply(m: Matrix, n: Matrix) -> Matrix:
    """Matrix of applying ``n`` first and then ``m``."""
    a1, b1, c1, d1, e1, f1 = m
    a2, b2, c2, d2, e2, f2 = n
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply(m: Matrix, point: Point) -> Point:
    """Transform ``point`` by ``m``."""
    x, y = point
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _box(points: list[Point], pad: float = 0.0) -> Box:
    """Bounding box of ``points`` grown by ``pad`` on every side."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def _parse_transform(value: str) -> Matrix:
    """Affine matrix of an SVG ``transform`` list (translate, scale, rotate, matrix)."""
    matrix = IDENTITY
    for name, args in _TRANSFORM.findall(value):
        numbers = [float(v) for v in _NUMBERS.findall(args)]
        match name:
            case "translate":
                step: Matrix = (1, 0, 0, 1, numbers[0], numbers[1] if len(numbers) > 1 else 0.0)
            case "scale":
                step = (numbers[0], 0, 0, numbers[1] if len(numbers) > 1 else numbers[0], 0, 0)
            case "rotate":
                angle = math.radians(numbers[0])
                cos, sin = math.cos(angle), math.sin(angle)
                step = (cos, sin, -sin, cos, 0, 0)
                if len(numbers) == 3:  # rotate(angle cx cy) turns about (cx, cy)
                    cx, cy = numbers[1], numbers[2]
                    step = _multiply(_multiply((1, 0, 0, 1, cx, cy), step), (1, 0, 0, 1, -cx, -cy))
            case "matrix":
                step = (numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], numbers[5])
            case _:
                continue
        matrix = _multiply(matrix, step)
    return matrix


def _cubic(start: Point, c1: Point, c2: Point, end: Point) -> list[Point]:
    """Sample a cubic Bezier after ``start`` (exclusive), ``_CURVE_STEPS`` points."""
    points = []
    for step in range(1, _CURVE_STEPS + 1):
        t = step / _CURVE_STEPS
        u = 1 - t
        points.append(
            (
                u**3 * start[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t**3 * end[0],
                u**3 * start[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t**3 * end[1],
            )
        )
    return points


def _quadratic(start: Point, control: Point, end: Point) -> list[Point]:
    """Sample a quadratic Bezier after ``start`` (exclusive), ``_CURVE_STEPS`` points."""
    points = []
    for step in range(1, _CURVE_STEPS + 1):
        t = step / _CURVE_STEPS
        u = 1 - t
        points.append(
            (
                u * u * start[0] + 2 * u * t * control[0] + t * t * end[0],
                u * u * start[1] + 2 * u * t * control[1] + t * t * end[1],
            )
        )
    return points


def _flatten_path(data: str) -> list[tuple[list[Point], bool]]:
    """Path data as subpaths of polyline points, each flagged closed; curves are sampled."""
    tokens = _TOKEN.findall(data)
    subpaths: list[tuple[list[Point], bool]] = []
    points: list[Point] = []
    pos: Point = (0.0, 0.0)
    start: Point = (0.0, 0.0)
    cmd = ""
    i = 0

    def take(count: int) -> list[float]:
        nonlocal i
        values = [float(token) for token in tokens[i : i + count]]
        i += count
        return values

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in "Zz":
                if points:
                    subpaths.append((points, True))
                points, pos = [], start
                continue
        relative = cmd.islower()
        upper = cmd.upper()
        if upper == "M":
            x, y = take(2)
            pos = (pos[0] + x, pos[1] + y) if relative else (x, y)
            start = pos
            if points:
                subpaths.append((points, False))
            points = [pos]
            cmd = "l" if relative else "L"  # a moveto followed by pairs is an implicit lineto
        elif upper == "L":
            x, y = take(2)
            pos = (pos[0] + x, pos[1] + y) if relative else (x, y)
            points.append(pos)
        elif upper == "H":
            (x,) = take(1)
            pos = (pos[0] + x, pos[1]) if relative else (x, pos[1])
            points.append(pos)
        elif upper == "V":
            (y,) = take(1)
            pos = (pos[0], pos[1] + y) if relative else (pos[0], y)
            points.append(pos)
        elif upper == "C":
            x1, y1, x2, y2, x, y = take(6)
            first = (pos[0] + x1, pos[1] + y1) if relative else (x1, y1)
            second = (pos[0] + x2, pos[1] + y2) if relative else (x2, y2)
            end = (pos[0] + x, pos[1] + y) if relative else (x, y)
            points.extend(_cubic(pos, first, second, end))
            pos = end
        elif upper == "Q":
            x1, y1, x, y = take(4)
            control = (pos[0] + x1, pos[1] + y1) if relative else (x1, y1)
            end = (pos[0] + x, pos[1] + y) if relative else (x, y)
            points.extend(_quadratic(pos, control, end))
            pos = end
        else:  # a number with no command yet: nothing sensible to draw
            i += 1
    if points:
        subpaths.append((points, False))
    return subpaths


# --------------------------------------------------------------------------------------------- styles
def _color(value: str | None, opacity: float) -> Color | None:
    """RGBA of a CSS colour attribute with ``opacity`` folded into alpha; None for none/absent."""
    if value is None or value.strip() in ("", "none"):
        return None
    channels = ImageColor.getrgb(value.strip())
    r, g, b = channels[:3]
    alpha = channels[3] if len(channels) > 3 else 255
    return (r, g, b, round(alpha * opacity))


def _length(value: str | None, default: float = 0.0) -> float:
    """Numeric attribute value, tolerating a ``px`` suffix; ``default`` when absent or malformed."""
    if value is None:
        return default
    match = _LENGTH.match(value.strip())
    return float(match.group(1)) if match else default


def _paint(elem: ET.Element, opacity: float, scale: float) -> _Paint:
    """Fill/stroke colours (element opacity folded in) and device-space stroke width of ``elem``."""
    return _Paint(
        fill=_color(elem.get("fill", "#000"), opacity),
        stroke=_color(elem.get("stroke"), opacity),
        width=_length(elem.get("stroke-width"), 1.0) * scale,
    )


# -------------------------------------------------------------------------------------------- raster
class _Raster:
    """Supersampled RGBA canvas that composites every element from its own tile."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.width = size[0] * _SUPERSAMPLE
        self.height = size[1] * _SUPERSAMPLE
        self.image = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))

    def result(self, size: tuple[int, int]) -> Image.Image:
        """The canvas downsampled to ``size``; LANCZOS keeps the supersampled edges clean."""
        return self.image.resize(size, Image.Resampling.LANCZOS)

    def _composite(self, box: Box, draw: Callable[[ImageDraw.ImageDraw, int, int], None]) -> None:
        """Run ``draw`` on a transparent tile covering ``box``, then alpha-composite it in.

        Drawing into a tile (instead of straight onto the canvas) makes overlapping
        semi-transparent elements blend correctly, and keeps the work proportional
        to the element's bounds rather than the frame.
        """
        x0 = max(0, math.floor(box[0]))
        y0 = max(0, math.floor(box[1]))
        x1 = min(self.width, math.ceil(box[2]))
        y1 = min(self.height, math.ceil(box[3]))
        if x1 <= x0 or y1 <= y0:
            return
        tile = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        draw(ImageDraw.Draw(tile), x0, y0)
        self.image.alpha_composite(tile, (x0, y0))

    def polygon(self, points: list[Point], paint: _Paint) -> None:
        """Fill (implicitly closing) and stroke one closed point list."""
        if len(points) < 2:
            return

        def draw(d: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
            local = [(x - ox, y - oy) for x, y in points]
            if paint.fill is not None:
                d.polygon(local, fill=paint.fill)
            if paint.stroke is not None and paint.width > 0:
                d.line([*local, local[0]], fill=paint.stroke, width=max(1, round(paint.width)), joint="curve")

        self._composite(_box(points, paint.width / 2 + 1), draw)

    def polyline(self, points: list[Point], paint: _Paint) -> None:
        """Stroke an open point list (no fill)."""
        if len(points) < 2 or paint.stroke is None or paint.width <= 0:
            return

        def draw(d: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
            local = [(x - ox, y - oy) for x, y in points]
            d.line(local, fill=paint.stroke, width=max(1, round(paint.width)), joint="curve")

        self._composite(_box(points, paint.width / 2 + 1), draw)

    def ellipse(self, box: Box, paint: _Paint) -> None:
        """Fill and stroke an axis-aligned ellipse inside ``box``."""

        def draw(d: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
            local = (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy)
            d.ellipse(
                local,
                fill=paint.fill,
                outline=paint.stroke,
                width=max(1, round(paint.width)) if paint.stroke is not None else 1,
            )

        self._composite(_box([(box[0], box[1]), (box[2], box[3])], paint.width / 2 + 1), draw)

    def rounded_box(self, box: Box, radius: float, paint: _Paint) -> None:
        """Fill and stroke an axis-aligned rounded rectangle inside ``box``."""

        def draw(d: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
            local = (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy)
            d.rounded_rectangle(
                local,
                radius=radius,
                fill=paint.fill,
                outline=paint.stroke,
                width=max(1, round(paint.width)) if paint.stroke is not None else 1,
            )

        self._composite(_box([(box[0], box[1]), (box[2], box[3])], paint.width / 2 + 1), draw)

    def text(self, content: str, origin: Point, size: float, paint: _Paint, anchor: str) -> None:
        """Draw one text run whose baseline starts at ``origin`` (device pixels)."""
        if paint.fill is None:
            return
        font = load_font(find_font(content), max(1, round(size)))
        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        left, top, right, bottom = probe.textbbox((0, 0), content, font=font, anchor=anchor)

        def draw(d: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
            d.text((origin[0] - ox, origin[1] - oy), content, font=font, fill=paint.fill, anchor=anchor)

        self._composite(
            (origin[0] + left - 1, origin[1] + top - 1, origin[0] + right + 1, origin[1] + bottom + 1), draw
        )

    # ------------------------------------------------------------------------------------ elements
    def walk(self, elem: ET.Element, matrix: Matrix, opacity: float) -> None:
        """Draw ``elem`` and its descendants with cumulative transform and opacity."""
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag in ("svg", "g"):
            inner = _multiply(matrix, _parse_transform(elem.get("transform", "")))
            alpha = opacity * _length(elem.get("opacity"), 1.0)
            for child in elem:
                self.walk(child, inner, alpha)
        elif tag == "rect":
            self._rect(elem, matrix, opacity)
        elif tag == "circle":
            self._circle(elem, matrix, opacity)
        elif tag == "text":
            self._text(elem, matrix, opacity)
        elif tag == "path":
            self._path(elem, matrix, opacity)

    def _rect(self, elem: ET.Element, matrix: Matrix, opacity: float) -> None:
        x, y = _length(elem.get("x")), _length(elem.get("y"))
        w, h = _length(elem.get("width")), _length(elem.get("height"))
        if w <= 0 or h <= 0:
            return
        paint = _paint(elem, opacity, math.hypot(matrix[0], matrix[1]))
        corners = [_apply(matrix, p) for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
        rx = _length(elem.get("rx"))
        if rx > 0 and matrix[1] == 0 and matrix[2] == 0:  # unrotated: keep the rounded corners
            box = _box(corners)
            self.rounded_box(box, rx * abs(matrix[0]), paint)
        else:
            self.polygon(corners, paint)

    def _circle(self, elem: ET.Element, matrix: Matrix, opacity: float) -> None:
        cx, cy, r = _length(elem.get("cx")), _length(elem.get("cy")), _length(elem.get("r"))
        if r <= 0:
            return
        paint = _paint(elem, opacity, math.hypot(matrix[0], matrix[1]))
        center = _apply(matrix, (cx, cy))
        if matrix[1] == 0 and matrix[2] == 0:  # unrotated: a plain ellipse
            rx, ry = r * abs(matrix[0]), r * abs(matrix[3])
            self.ellipse((center[0] - rx, center[1] - ry, center[0] + rx, center[1] + ry), paint)
        else:  # rotated/skewed: sample the transformed circle
            self.polygon([_apply(matrix, (cx + r * math.cos(a), cy + r * math.sin(a))) for a in _angles()], paint)

    def _text(self, elem: ET.Element, matrix: Matrix, opacity: float) -> None:
        content = elem.text or ""
        if not content.strip():
            return
        size = _length(elem.get("font-size"), 16.0) * math.hypot(matrix[2], matrix[3])
        origin = _apply(matrix, (_length(elem.get("x")), _length(elem.get("y"))))
        anchor = _ANCHORS.get(elem.get("text-anchor", "start"), "ls")
        self.text(content, origin, size, _paint(elem, opacity, 1.0), anchor)

    def _path(self, elem: ET.Element, matrix: Matrix, opacity: float) -> None:
        paint = _paint(elem, opacity, math.hypot(matrix[0], matrix[1]))
        try:
            subpaths = _flatten_path(elem.get("d", ""))
        except (ValueError, IndexError):  # malformed path data draws nothing rather than failing the frame
            return
        for points, closed in subpaths:
            device = [_apply(matrix, p) for p in points]
            if paint.fill is not None:
                self.polygon(device, _Paint(paint.fill, None, 0.0))
            if paint.stroke is not None and paint.width > 0:
                self.polyline([*device, device[0]] if closed else device, paint)


def _angles() -> list[float]:
    """Angles sampling a full circle for the transformed-circle fallback."""
    return [2 * math.pi * step / 64 for step in range(65)]


def _fit(root: ET.Element, width: int, height: int) -> Matrix:
    """Matrix fitting the root's ``viewBox`` into a ``width`` x ``height`` box, centred.

    Mirrors SVG's default ``preserveAspectRatio="xMidYMid meet"``: uniform scale,
    centred, never cropped. Without a ``viewBox`` the root's own size is the viewport.
    """
    view = root.get("viewBox")
    if view:
        vx, vy, vw, vh = (float(v) for v in _NUMBERS.findall(view)[:4])
    else:
        vx, vy = 0.0, 0.0
        vw, vh = _length(root.get("width"), width), _length(root.get("height"), height)
    scale = min(width / vw, height / vh) if vw > 0 and vh > 0 else 1.0
    return (
        scale,
        0.0,
        0.0,
        scale,
        (width - vw * scale) / 2 - vx * scale,
        (height - vh * scale) / 2 - vy * scale,
    )


def rasterize_svg(markup: str, size: tuple[int, int]) -> Image.Image:
    """Rasterise an SVG document to an RGBA image of ``size`` with Pillow.

    The document's ``viewBox`` (or its ``width``/``height``) is fitted into ``size``
    preserving aspect ratio and centred, like SVG's default ``xMidYMid meet``. The
    supported element vocabulary is the one of :mod:`vicp.core.svg_scene`; unknown
    elements are ignored.

    Args:
        markup: A complete SVG document, e.g. from :func:`vicp.core.svg_scene.render`.
        size: Output width and height in pixels.

    Returns:
        The rendered frame as an RGBA image of exactly ``size``.
    """
    root = ET.fromstring(markup)  # noqa: S314 - markup is generated by SvgNode serialisation
    supersampled = (size[0] * _SUPERSAMPLE, size[1] * _SUPERSAMPLE)
    raster = _Raster(size)
    raster.walk(root, _fit(root, *supersampled), 1.0)
    return raster.result(size)
