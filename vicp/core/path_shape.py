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
            args.append(float(tokens[index]))
            index += 1
        if command == "M":
            if current:
                subpaths.append(current)
            cursor = (args[0], args[1])
            current = [cursor]
        elif command == "Z":
            if current:
                current.append(current[0])
                subpaths.append(current)
                current = []
                cursor = subpaths[-1][0]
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
    if current:
        subpaths.append(current)
    return subpaths


def _fit(subpaths: list[list[Point]], width: float, height: float) -> list[list[Point]]:
    """Map path coordinates into the box, preserving aspect and centering."""
    xs = [x for path in subpaths for x, _ in path]
    ys = [y for path in subpaths for _, y in path]
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    scale = min(width / span_x if span_x else math.inf, height / span_y if span_y else math.inf)
    if not math.isfinite(scale):
        scale = 1.0
    offset_x = (width - span_x * scale) / 2 - min(xs) * scale
    offset_y = (height - span_y * scale) / 2 - min(ys) * scale
    return [[(x * scale + offset_x, y * scale + offset_y) for x, y in path] for path in subpaths]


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
        if len(path) < 2:
            continue
        if spec.fill and path[0] == path[-1]:
            draw.polygon(path, fill=color)
        draw.line(path, fill=color, width=spec.line_width, joint="curve")
    return img
