"""Arbitrary vector paths (Manim's ``VMobject``) from SVG-style path data.

Only absolute commands are accepted - ``M``/``L``/``H``/``V``/``Q``/``C``/``Z`` -
so the input is unambiguous. Curves are sampled into polylines (quadratics and
cubics at a fixed resolution), every subpath keeps its own run (``M`` starts a
new one and ``Z`` closes it), and the whole drawing is fitted into the layer box
preserving its aspect ratio. Rendering is plain Pillow and deterministic.
"""

from __future__ import annotations

import math
import re

from PIL import Image, ImageDraw

from .media.colors import rgba
from .schemas import PathSource

Point = tuple[float, float]

# Commands and their argument counts (Z takes none).
_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "Q": 4, "C": 6, "Z": 0}
_TOKEN = re.compile(r"[MLHVCQZ]|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_QUAD_STEPS = 16
_CUBIC_STEPS = 24


def _tokens(d: str) -> list[str]:
    tokens = _TOKEN.findall(d)
    if "".join(tokens) != re.sub(r"[\s,]+", "", d):
        raise ValueError("path data may only contain commands and numbers")
    return tokens


def _quad(p0: Point, control: Point, p1: Point, steps: int) -> list[Point]:
    return [
        (
            (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * control[0] + t**2 * p1[0],
            (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * control[1] + t**2 * p1[1],
        )
        for t in (index / steps for index in range(1, steps + 1))
    ]


def _cubic(p0: Point, c1: Point, c2: Point, p1: Point, steps: int) -> list[Point]:
    return [
        (
            (1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * c1[0] + 3 * (1 - t) * t**2 * c2[0] + t**3 * p1[0],
            (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * c1[1] + 3 * (1 - t) * t**2 * c2[1] + t**3 * p1[1],
        )
        for t in (index / steps for index in range(1, steps + 1))
    ]


def parse_path(d: str) -> list[list[Point]]:
    """Polylines of an absolute SVG-style path (one per subpath, closed by ``Z``)."""
    tokens = _tokens(d)
    if not tokens:
        raise ValueError("path data is empty")
    subpaths: list[list[Point]] = []
    current: list[Point] = []
    cursor: Point = (0.0, 0.0)
    index = 0
    while index < len(tokens):
        command = tokens[index]
        if command not in _ARITY:
            raise ValueError(f"expected a command, got {command!r}")
        index += 1
        arity = _ARITY[command]
        args: list[float] = []
        for _ in range(arity):
            if index >= len(tokens) or tokens[index] in _ARITY:
                raise ValueError(f"command {command} needs {arity} numbers")
            value = float(tokens[index])
            if not math.isfinite(value):
                raise ValueError(f"coordinate out of range: {tokens[index]}")
            args.append(value)
            index += 1
        if command == "M":
            if current:
                subpaths.append(current)
            cursor = (args[0], args[1])
            current = [cursor]
        elif command == "Z":
            if len(current) > 1:
                cursor = current[0]
                current.append(cursor)
                subpaths.append(current)
            # SVG continues from the closed subpath's initial point.
            current = [cursor]
        elif not current:
            raise ValueError(f"{command} before a moveto (M)")
        elif command == "L":
            cursor = (args[0], args[1])
            current.append(cursor)
        elif command == "H":
            cursor = (args[0], cursor[1])
            current.append(cursor)
        elif command == "V":
            cursor = (cursor[0], args[0])
            current.append(cursor)
        elif command == "Q":
            current.extend(_quad(cursor, (args[0], args[1]), (args[2], args[3]), _QUAD_STEPS))
            cursor = (args[2], args[3])
        else:  # C
            current.extend(_cubic(cursor, (args[0], args[1]), (args[2], args[3]), (args[4], args[5]), _CUBIC_STEPS))
            cursor = (args[4], args[5])
    if len(current) > 1:
        subpaths.append(current)
    return subpaths


def _fit(subpaths: list[list[Point]], width: float, height: float) -> list[list[Point]]:
    """Map drawn path coordinates into the box, preserving aspect and centering."""
    drawn = [path for path in subpaths if len(path) > 1]
    if not drawn:
        return []  # nothing drawable (a bare moveto or an empty path)
    xs = [x for path in drawn for x, _ in path]
    ys = [y for path in drawn for _, y in path]
    min_x, min_y = min(xs), min(ys)
    span_x, span_y = max(xs) - min_x, max(ys) - min_y
    if not (math.isfinite(span_x) and math.isfinite(span_y)):
        raise ValueError("path coordinates are too large to fit")
    scale = min(width / span_x if span_x else math.inf, height / span_y if span_y else math.inf)
    if not math.isfinite(scale):
        scale = 1.0
    offset_x = (width - span_x * scale) / 2
    offset_y = (height - span_y * scale) / 2
    # Relative to the minimum first: large coordinates would cancel otherwise.
    return [[((x - min_x) * scale + offset_x, (y - min_y) * scale + offset_y) for x, y in path] for path in drawn]


def render_path(spec: PathSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` to an RGBA image of ``width`` x ``height``."""
    area_w, area_h = spec.width * width, spec.height * height
    left, top = (width - area_w) / 2, (height - area_h) / 2
    # Fit into the centered box, then place that box in the frame.
    subpaths = [[(x + left, y + top) for x, y in path] for path in _fit(parse_path(spec.d), area_w, area_h)]
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    color = rgba(spec.color)
    for path in subpaths:
        # _fit only returns drawn subpaths (at least two points).
        if spec.fill and path[0] == path[-1]:
            draw.polygon(path, fill=color)
        draw.line(path, fill=color, width=spec.line_width, joint="curve")
    return img
