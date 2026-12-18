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
import functools
import math
import operator
from collections.abc import Callable
from typing import Any

from PIL import Image, ImageDraw

from .media.colors import rgba
from .media.text import FontType, find_font, load_font
from .schemas import PlotSource


def _round(value: float, ndigits: int | None = None) -> float:
    """round() with ndigits bounded: an int input with a huge negative ndigits is a DoS."""
    if ndigits is not None and not -100 <= ndigits <= 100:
        raise ValueError("round ndigits must be within [-100, 100]")
    return round(value, ndigits) if ndigits is not None else round(value)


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
    "round": _round,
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
        if isinstance(node, ast.Name) and node.id not in ("x", "t", *_FUNCTIONS, *_CONSTANTS):
            raise ValueError(f"unknown name: {node.id}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS):
            raise ValueError("only the whitelisted math functions may be called")
        if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
            raise ValueError("only numeric constants are allowed")
    return tree


def _pow(base: float, exponent: float) -> float:
    """Guarded ``**``: bounded integer powers, float math otherwise.

    Integer exponentiation is the one cheap DoS in a math expression
    (``9**9**9`` is minutes of CPU and hundreds of MB), so integer operands are
    size-limited and the result is capped; everything else uses ``math.pow``,
    which raises ValueError/OverflowError (caught by :func:`_evaluate_code`)
    instead of producing complex numbers.
    """
    if isinstance(base, int) and isinstance(exponent, int):
        if exponent < 0 or exponent > 64 or base.bit_length() > 64:
            raise ValueError("power operands too large")
        result = base**exponent
        if result.bit_length() > 1024:  # fits a float without overflow
            raise ValueError("power result too large")
        return float(result)
    return math.pow(base, exponent)


_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: _pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node: ast.expr, values: dict[str, float]) -> float:
    """Evaluate one validated node; the whitelisted AST is the only program that ever runs."""
    if isinstance(node, ast.Constant):
        assert isinstance(node.value, (int, float))  # _validate admits numeric constants only
        return node.value  # keep int-ness: the power guard depends on int operands
    if isinstance(node, ast.Name):
        return float(values[node.id])  # a bare function name is not a number: TypeError -> NaN
    if isinstance(node, ast.BinOp):
        binary = _BINOPS.get(type(node.op))
        if binary is None:
            raise ValueError(f"cannot evaluate operator {type(node.op).__name__}")
        return binary(_eval_node(node.left, values), _eval_node(node.right, values))
    if isinstance(node, ast.UnaryOp):
        unary = _UNARY_OPS.get(type(node.op))
        if unary is None:
            raise ValueError(f"cannot evaluate operator {type(node.op).__name__}")
        return unary(_eval_node(node.operand, values))
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)  # _validate only admits whitelisted function names
        result: float = _FUNCTIONS[node.func.id](*[_eval_node(arg, values) for arg in node.args])
        return result  # no float() cast: floor/round keep int-ness for the power guard
    raise ValueError(f"cannot evaluate {type(node).__name__}")


@functools.lru_cache(maxsize=128)
def _parsed(expression: str) -> ast.Expression:
    """Validate and cache ``expression``'s tree once (per string)."""
    return _validate(expression)


def _evaluate_tree(tree: ast.Expression, x: float, t: float = 0.0) -> float:
    # The cached tree is shared: callers must treat it as read-only.
    try:
        return float(_eval_node(tree.body, {"x": x, "t": t, **_FUNCTIONS, **_CONSTANTS}))
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
        return math.nan


def evaluate(expression: str, x: float, t: float = 0.0) -> float:
    """Value of ``expression`` at ``x`` (may be NaN/inf for a math domain error); ``t`` is the tracker value."""
    return _evaluate_tree(_parsed(expression), x, t)


def _sample(expression: str, x_range: tuple[float, float], samples: int, t: float = 0.0) -> list[tuple[float, float]]:
    lo, hi = x_range
    if hi <= lo:
        raise ValueError("x_range must be increasing")
    tree = _parsed(expression)
    step = (hi - lo) / max(1, samples - 1)
    return [(lo + step * index, _evaluate_tree(tree, lo + step * index, t)) for index in range(samples)]


def _label_image(text: str, font: Any, fill: tuple[int, int, int, int]) -> Image.Image:
    """Text drawn on a transparent strip, for rotating the y-axis label."""
    width = round(font.getlength(text)) + 8
    surface = Image.new("RGBA", (width, font.size + 8), (0, 0, 0, 0))
    ImageDraw.Draw(surface).text((4, surface.height // 2), text, font=font, fill=fill, anchor="lm")
    return surface


def _draw_tangent(
    draw: ImageDraw.ImageDraw,
    spec: PlotSource,
    x0: float,
    px: Callable[[float], float],
    py: Callable[[float], float],
    y_range: tuple[float, float],
    t: float = 0.0,
) -> None:
    """Draw the tangent line at ``tangent_at``, clipped to the plot rectangle.

    The slope is a central difference (the numeric derivative of the same
    safe evaluator), and the infinite line is clipped by intersecting it with
    the rectangle's four edges, keeping the points that fall inside.
    """
    x_lo, x_hi = spec.x_range
    # A step for a numeric derivative, independent of the curve sampling.
    step = max(1e-6, math.sqrt(math.ulp(1.0)) * max(1.0, abs(x0)))
    y0 = evaluate(spec.expression, x0, t)
    ahead, behind = evaluate(spec.expression, x0 + step, t), evaluate(spec.expression, x0 - step, t)
    if math.isfinite(ahead) and math.isfinite(behind):
        slope = (ahead - behind) / (2 * step)
    elif math.isfinite(ahead) and math.isfinite(y0):
        slope = (ahead - y0) / step  # domain boundary: one-sided
    elif math.isfinite(behind) and math.isfinite(y0):
        slope = (y0 - behind) / step
    else:
        return  # no honest tangent at a domain error
    if not (math.isfinite(y0) and math.isfinite(slope)):
        return
    y_lo, y_hi = y_range
    candidates = [(x, y0 + slope * (x - x0)) for x in (x_lo, x_hi)]
    if abs(slope) > 1e-12:
        candidates += [(x0 + (y - y0) / slope, y) for y in (y_lo, y_hi)]
    inside = [(x, y) for x, y in candidates if x_lo - 1e-9 <= x <= x_hi + 1e-9 and y_lo - 1e-9 <= y <= y_hi + 1e-9]
    if len(inside) < 2:
        return  # the line misses the plot area entirely
    (x1, y1), (x2, y2) = inside[0], inside[-1]
    draw.line((px(x1), py(y1), px(x2), py(y2)), fill=rgba(spec.tangent_color), width=max(1, spec.line_width // 2))


_MAX_GRID_LINES = 100


def grid_units(lo: float, hi: float, limit: int = _MAX_GRID_LINES) -> list[float]:
    """Multiples of one unit in [lo, hi], widening the stride so there are at most ``limit``."""
    stride = max(1.0, (hi - lo) / limit)
    unit = math.ceil(lo / stride) * stride
    units: list[float] = []
    while unit <= hi:
        units.append(unit)
        unit += stride
    return units


def snap_zero(value: float, span: float) -> float:
    """Snap floating-point noise around the origin to exactly zero."""
    return 0.0 if abs(value) <= 1e-9 * span else value


def tick_label(value: float, imaginary: bool = False) -> str:
    """Tick text for a real or imaginary axis; the shared origin is left unlabelled."""
    if value == 0:
        return ""
    if not imaginary:
        return f"{value:.3g}"
    body = f"{abs(value):.3g}"
    body = "" if body == "1" else body
    return f"{'-' if value < 0 else ''}{body}i"


def label_placement(axis_y: float, font: FontType, height: int) -> tuple[float, str]:
    """Y and anchor of the x-axis label: under the axis when it fits, else above it.

    When neither side fits, the label is clamped into the frame (below the axis
    when the label is no taller than the frame, top-aligned otherwise) so it
    stays at least partially visible instead of being drawn off-frame.
    """
    ascent, descent = font.getmetrics()
    total = ascent + descent
    if axis_y + 6 + total <= height:
        return axis_y + 6, "ra"
    if axis_y - 6 - total >= 0:
        return axis_y - 6, "rd"
    if total <= height:
        return min(axis_y + 6, height - total), "ra"
    return 0.0, "ra"


def rotated_label_placement(
    axis_x: float, top: float, area_h: float, size: tuple[int, int], width: int, height: int
) -> tuple[int, int]:
    """Top-left corner of the rotated y-axis label, centered on the axis and kept inside the frame."""
    label_w, label_h = max(0, size[0]), max(0, size[1])
    x = axis_x - label_w - 4
    if x < 0:  # the axis sits on the left edge: put the label inside
        x = axis_x + 4
    x = min(max(x, 0.0), max(0.0, width - label_w))
    y = min(max(0.0, top + (area_h - label_h) / 2), max(0.0, height - label_h))
    return round(x), round(y)


def render_plot(spec: PlotSource, width: int, height: int, t: float = 0.0) -> Image.Image:
    """Render a function plot to an RGBA image of ``width`` x ``height`` at tracker value ``t``."""
    points = _sample(spec.expression, spec.x_range, spec.samples, t)
    finite = [y for _x, y in points if math.isfinite(y)]
    if not finite:
        raise ValueError(f"expression {spec.expression!r} produced no finite values")
    y_lo, y_hi = spec.y_range if spec.y_range is not None else (min(finite), max(finite))
    if y_hi <= y_lo:  # constant function: pad so the curve sits mid-frame
        # Scale the pad to the magnitude: a fixed 0.5 vanishes next to 1e17.
        pad = max(0.5, abs(y_lo) * 1e-3)
        y_lo, y_hi = y_lo - pad, y_hi + pad

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    area_w, area_h = spec.width * width, spec.height * height
    left, top = (width - area_w) / 2, (height - area_h) / 2

    def px(x: float) -> float:
        return left + (x - spec.x_range[0]) / (spec.x_range[1] - spec.x_range[0]) * area_w

    def py(y: float) -> float:
        return top + area_h - (y - y_lo) / (y_hi - y_lo) * area_h

    if spec.unit_grid:
        # Manim NumberPlane: a light grid at each integer unit, bounded so a
        # huge range widens the stride instead of looping forever.
        grid_color = (255, 255, 255, 40)
        for unit in grid_units(spec.x_range[0], spec.x_range[1]):
            draw.line((px(unit), top, px(unit), top + area_h), fill=grid_color, width=1)
        for unit in grid_units(y_lo, y_hi):
            draw.line((left, py(unit), left + area_w, py(unit)), fill=grid_color, width=1)

    if spec.axes:
        axis_color = (255, 255, 255, 90)
        # Zero may lie outside the plotted range: pin the axis to the border.
        axis_y = min(max(py(0), top), top + area_h)
        axis_x = min(max(px(0), left), left + area_w)
        draw.line((left, axis_y, left + area_w, axis_y), fill=axis_color, width=1)
        draw.line((axis_x, top, axis_x, top + area_h), fill=axis_color, width=1)
        if spec.ticks:
            # Evenly spaced ticks with compact numeric labels on both axes.
            label_color = (255, 255, 255, 170)
            font_path = find_font("0123456789.-e")
            font = load_font(font_path, max(6, round(height * 0.018)))
            x_step = (spec.x_range[1] - spec.x_range[0]) / spec.ticks
            for index in range(spec.ticks + 1):
                value = snap_zero(spec.x_range[0] + index * x_step, spec.x_range[1] - spec.x_range[0])
                sx = px(value)
                draw.line((sx, axis_y - 3, sx, axis_y + 3), fill=axis_color, width=1)
                # The x axis is the real axis, even on a complex plane.
                if label := tick_label(value):
                    draw.text((sx, axis_y + 4), label, font=font, fill=label_color, anchor="ma")
            y_step = (y_hi - y_lo) / spec.ticks
            for index in range(spec.ticks + 1):
                value = snap_zero(y_lo + index * y_step, y_hi - y_lo)
                sy = py(value)
                draw.line((axis_x - 3, sy, axis_x + 3, sy), fill=axis_color, width=1)
                if label := tick_label(value, imaginary=spec.complex_axis):
                    draw.text((axis_x + 5, sy), label, font=font, fill=label_color, anchor="lm")
        x_label = spec.x_label or ("Re" if spec.complex_axis else "")
        y_label = spec.y_label or ("Im" if spec.complex_axis else "")
        if x_label or y_label:
            # Axis labels (Manim Axes.get_axis_labels): the y one is rotated to
            # read bottom-to-top along the vertical axis.
            label_font = load_font(find_font(f"{x_label}{y_label}xy"), max(8, round(height * 0.03)))
            label_color = (255, 255, 255, 200)
            if x_label:
                label_y, anchor = label_placement(axis_y, label_font, height)
                draw.text((left + area_w, label_y), x_label, font=label_font, fill=label_color, anchor=anchor)
            if y_label:
                rotated = _label_image(y_label, label_font, label_color).rotate(90, expand=True)
                img.alpha_composite(rotated, rotated_label_placement(axis_x, top, area_h, rotated.size, width, height))

    # Curve, markers and tangent share a clipped overlay: values outside the plot
    # range (or overflowing the pixel mapping) must never bleed into the margins.
    content = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    content_draw = ImageDraw.Draw(content)
    if spec.curve:
        color = rgba(spec.color)
        segment: list[tuple[float, float]] = []
        for x, y in points:
            screen_y = py(y) if math.isfinite(y) else math.inf
            if math.isfinite(screen_y):
                segment.append((px(x), screen_y))
                continue
            # A gap (domain error or overflow): flush the current run, drop a lone point.
            if len(segment) > 1:
                content_draw.line(segment, fill=color, width=spec.line_width)
            segment = []
        if len(segment) > 1:
            content_draw.line(segment, fill=color, width=spec.line_width)
    for mark_x, mark_y in spec.marker_points:
        if not (math.isfinite(mark_x) and math.isfinite(mark_y)):
            continue  # nothing to draw for a non-finite data point
        mx, my = px(mark_x), py(mark_y)
        if not (math.isfinite(mx) and math.isfinite(my)):
            continue
        content_draw.ellipse(
            (mx - spec.marker_size, my - spec.marker_size, mx + spec.marker_size, my + spec.marker_size),
            fill=rgba(spec.marker_color),
        )
    if spec.tangent_at is not None:
        # On top of the curve so a horizontal tangent at a flat point stays visible.
        _draw_tangent(content_draw, spec, spec.tangent_at, px, py, (y_lo, y_hi), t)
    plot_box = (round(left), round(top), round(left + area_w), round(top + area_h))
    img.alpha_composite(content.crop(plot_box), (plot_box[0], plot_box[1]))
    return img
