"""Function plots (Manim's ``Axes.plot`` / ``FunctionGraph``) as a layer.

Expressions are a small, safe mathematical subset evaluated with a whitelisted
AST: numbers, ``x``, ``+ - * / ** %``, unary minus and the functions in
:data:`_FUNCTIONS` (plus ``pi``/``e``). Attribute access, calls to anything else,
comprehensions, lambdas and names outside the whitelist are rejected before
evaluation, so a timeline expression can never reach the interpreter's
builtins.

Rendering is plain Pillow: sample the curve, map it into a plot area, draw the
axes (optional) and the polyline. Non-finite samples (division by zero, log of
a negative number) break the curve into separate segments instead of failing.
"""

from __future__ import annotations

import ast
import math
from typing import Any

from PIL import Image, ImageDraw

from .media.colors import rgba
from .schemas import PlotSource

_FUNCTIONS: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}
_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Call,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
)


def _validate(expression: str) -> ast.Expression:
    """Parse and whitelist ``expression``; raises ValueError with the offending node."""
    if not expression.strip():
        raise ValueError("expression must be non-empty")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {exc.msg}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"disallowed expression element: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in ("x", *_FUNCTIONS, *_CONSTANTS):
            raise ValueError(f"unknown name: {node.id}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS):
            raise ValueError("only the whitelisted math functions may be called")
        if isinstance(node, ast.Constant) and not isinstance(node.value, int | float):
            raise ValueError("only numeric constants are allowed")
    return tree


def evaluate(expression: str, x: float) -> float:
    """Value of ``expression`` at ``x`` (may be NaN/inf for a math domain error)."""
    tree = _validate(expression)
    namespace = {"x": x, **_FUNCTIONS, **_CONSTANTS}
    try:
        return float(eval(compile(tree, "<plot>", "eval"), {"__builtins__": {}}, namespace))  # noqa: S307
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan


def _sample(expression: str, x_range: tuple[float, float], samples: int) -> list[tuple[float, float]]:
    lo, hi = x_range
    if hi <= lo:
        raise ValueError("x_range must be increasing")
    step = (hi - lo) / max(1, samples - 1)
    return [(lo + step * index, evaluate(expression, lo + step * index)) for index in range(samples)]


def render_plot(spec: PlotSource, width: int, height: int) -> Image.Image:
    """Render a function plot to an RGBA image of ``width`` x ``height``."""
    points = _sample(spec.expression, spec.x_range, spec.samples)
    finite = [y for _x, y in points if math.isfinite(y)]
    if not finite:
        raise ValueError(f"expression {spec.expression!r} produced no finite values")
    y_lo, y_hi = spec.y_range if spec.y_range is not None else (min(finite), max(finite))
    if y_hi <= y_lo:  # constant function: pad so the curve sits mid-frame
        y_lo, y_hi = y_lo - 0.5, y_hi + 0.5

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    area_w, area_h = spec.width * width, spec.height * height
    left, top = (width - area_w) / 2, (height - area_h) / 2

    def px(x: float) -> float:
        return left + (x - spec.x_range[0]) / (spec.x_range[1] - spec.x_range[0]) * area_w

    def py(y: float) -> float:
        return top + area_h - (y - y_lo) / (y_hi - y_lo) * area_h

    if spec.axes:
        axis_color = (255, 255, 255, 90)
        draw.line((left, py(0), left + area_w, py(0)), fill=axis_color, width=1)
        draw.line((px(0), top, px(0), top + area_h), fill=axis_color, width=1)

    color = rgba(spec.color)
    segment: list[tuple[float, float]] = []
    for x, y in points:
        if math.isfinite(y):
            segment.append((px(x), py(y)))
            continue
        # A gap (domain error): flush the current run, drop a lone point.
        if len(segment) > 1:
            draw.line(segment, fill=color, width=spec.line_width)
        segment = []
    if len(segment) > 1:
        draw.line(segment, fill=color, width=spec.line_width)
    return img
