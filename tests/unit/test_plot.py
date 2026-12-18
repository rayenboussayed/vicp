"""Function plots: safe expression evaluation and Pillow rendering."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vicp.core.plot import evaluate, render_plot
from vicp.core.schemas import PlotSource


def test_evaluate_math_subset() -> None:
    assert evaluate("x * 2 + 1", 3) == pytest.approx(7)
    assert evaluate("sin(pi / 2)", 0) == pytest.approx(1)
    assert evaluate("sqrt(abs(x))", -9) == pytest.approx(3)
    assert evaluate("2 ** 3 % 5", 0) == pytest.approx(3)
    assert evaluate("-x", 4) == pytest.approx(-4)
    assert math.isnan(evaluate("log(x)", -1))  # domain error -> NaN, never raises
    assert math.isnan(evaluate("1 / x", 0))


def test_evaluate_with_tracker_value() -> None:
    assert evaluate("sin(x) * t", math.pi / 2, t=2.0) == pytest.approx(2.0)
    assert evaluate("sin(x) * t", math.pi / 2) == pytest.approx(0.0)  # default t = 0
    assert evaluate("x + t", 1.0, t=5.0) == pytest.approx(6.0)


def test_plot_tracker_validation_and_render() -> None:
    with pytest.raises(ValueError, match="t_start must be finite"):
        PlotSource(expression="x", t_start=math.inf)
    with pytest.raises(ValueError, match="t_end must be finite"):
        PlotSource(expression="x", t_start=0.0, t_end=math.nan)
    spec = PlotSource(expression="sin(x) * t", y_range=(-2.0, 2.0), width=0.5, height=0.5)
    start = np.asarray(render_plot(spec, 200, 100, t=0.0))
    end = np.asarray(render_plot(spec, 200, 100, t=2.0))
    assert not np.array_equal(start, end)  # the tracker value changes the curve
    tangent = np.asarray(
        render_plot(
            PlotSource(expression="x * x * t", x_range=(-2.0, 2.0), width=0.5, height=0.5, tangent_at=1.0),
            200,
            120,
            t=2.0,
        )
    )
    assert _has_color(tangent, (255, 204, 0))  # tangent uses the same tracker value


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("", "non-empty"),
        ("x +", "invalid expression"),
        ("__import__('os')", "disallowed|unknown name|whitelisted"),
        ("open('x')", "disallowed|unknown name|whitelisted"),
        ("[x for x in (1, 2)]", "disallowed"),
        ("x.real", "disallowed"),
        ("lambda: 1", "disallowed"),
        ("'text'", "numeric constants"),
        ("y + 1", "unknown name"),
        ("max(x, 1)", "whitelisted"),
    ],
)
def test_expression_whitelist(expression: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate(expression, 1.0)


def test_render_plot_draws_curve_and_axes() -> None:
    img = render_plot(PlotSource(expression="sin(x)", width=0.5, height=0.5), 200, 100)
    assert img.size == (200, 100) and img.mode == "RGBA"
    arr = np.asarray(img)
    assert arr[..., 3].any()  # curve and axes drew something
    no_axes = np.asarray(render_plot(PlotSource(expression="sin(x)", axes=False, width=0.5, height=0.5), 200, 100))
    assert int(no_axes[..., 3].astype(int).sum()) < int(arr[..., 3].astype(int).sum())


def test_render_plot_constant_and_y_range() -> None:
    flat = render_plot(PlotSource(expression="3", height=0.5, width=0.5), 100, 100)
    assert np.asarray(flat)[..., 3].any()  # padded constant range, no division by zero
    fixed = render_plot(PlotSource(expression="x", y_range=(-1.0, 1.0), width=0.5, height=0.5), 100, 100)
    assert np.asarray(fixed)[..., 3].any()


def test_render_plot_validates() -> None:
    with pytest.raises(ValueError, match="increasing"):
        render_plot(PlotSource(expression="x", x_range=(1.0, 1.0)), 100, 100)
    with pytest.raises(ValueError, match="no finite values"):
        render_plot(PlotSource(expression="log(x)", x_range=(-5.0, -1.0)), 100, 100)


def _has_color(arr: np.ndarray, rgb: tuple[int, int, int]) -> bool:
    return bool(((arr[..., 0] == rgb[0]) & (arr[..., 1] == rgb[1]) & (arr[..., 2] == rgb[2]) & (arr[..., 3] > 0)).any())


def test_tangent_line_draws_and_clips() -> None:
    tangent = np.asarray(
        render_plot(
            PlotSource(expression="x*x", x_range=(-2.0, 2.0), width=0.5, height=0.5, tangent_at=1.0),
            200,
            120,
        )
    )
    assert _has_color(tangent, (255, 204, 0))  # default tangent color
    # Constant function inside the range: zero slope still draws a horizontal tangent.
    flat = np.asarray(render_plot(PlotSource(expression="1", y_range=(0.0, 2.0), tangent_at=0.5), 100, 100))
    assert _has_color(flat, (255, 204, 0))
    # The line misses the plot box entirely when the constant sits outside a fixed y_range.
    miss = np.asarray(
        render_plot(PlotSource(expression="5", x_range=(0.0, 1.0), y_range=(0.0, 1.0), tangent_at=0.5), 100, 100)
    )
    assert not _has_color(miss, (255, 204, 0))
    # A domain error at the tangent point draws nothing extra and does not raise.
    broken = np.asarray(render_plot(PlotSource(expression="log(x)", x_range=(0.0, 2.0), tangent_at=0.0), 100, 100))
    assert not _has_color(broken, (255, 204, 0))


def test_axis_labels() -> None:
    plain = np.asarray(render_plot(PlotSource(expression="x", width=0.5, height=0.5), 200, 120))
    x_only = np.asarray(render_plot(PlotSource(expression="x", width=0.5, height=0.5, x_label="time"), 200, 120))
    y_only = np.asarray(render_plot(PlotSource(expression="x", width=0.5, height=0.5, y_label="value"), 200, 120))
    both = np.asarray(
        render_plot(PlotSource(expression="x", width=0.5, height=0.5, x_label="time", y_label="value"), 200, 120)
    )
    assert int(x_only[..., 3].sum()) > int(plain[..., 3].sum())  # x label adds ink
    assert int(y_only[..., 3].sum()) > int(plain[..., 3].sum())  # rotated y label adds ink
    assert int(both[..., 3].sum()) > int(x_only[..., 3].sum())


def test_marker_points_add_ink_and_skip_non_finite() -> None:
    plain = np.asarray(render_plot(PlotSource(expression="x", width=0.5, height=0.5), 200, 120))
    marked = np.asarray(
        render_plot(PlotSource(expression="x", width=0.5, height=0.5, marker_points=[(0.0, 0.0)]), 200, 120)
    )
    assert int(marked[..., 3].sum()) > int(plain[..., 3].sum())
    # A finite data point whose pixel mapping overflows is skipped too.
    overflow = np.asarray(
        render_plot(PlotSource(expression="x", width=0.5, height=0.5, marker_points=[(1e308, 0.0)]), 200, 120)
    )
    assert int(overflow[..., 3].sum()) == int(plain[..., 3].sum())
    # A non-finite point draws nothing (and must not crash on nan coordinates).
    skipped = np.asarray(
        render_plot(PlotSource(expression="x", width=0.5, height=0.5, marker_points=[(float("nan"), 0.0)]), 200, 120)
    )
    assert int(skipped[..., 3].sum()) == int(plain[..., 3].sum())


def test_ticks_skip_the_origin_label(monkeypatch: pytest.MonkeyPatch) -> None:
    # A symmetric range puts a tick exactly on 0 on both axes: no label is drawn
    # there, and on a complex plane the x ticks are still labelled as reals.
    from vicp.core import plot as plot_mod

    calls: list[tuple[float, bool]] = []
    real = plot_mod.tick_label

    def spy(value: float, imaginary: bool = False) -> str:
        calls.append((value, imaginary))
        return real(value, imaginary)

    monkeypatch.setattr(plot_mod, "tick_label", spy)
    render_plot(
        PlotSource(expression="x", x_range=(-2.0, 2.0), y_range=(-2.0, 2.0), ticks=2, complex_axis=True), 200, 120
    )
    x_calls = [value for value, imaginary in calls if not imaginary]
    y_calls = [value for value, imaginary in calls if imaginary]
    assert x_calls and y_calls  # x is the real axis even on a complex plane
    assert any(abs(value) < 1e-12 for value in x_calls)  # the origin reaches tick_label as exactly 0


def test_axis_label_placement() -> None:
    from vicp.core.media.text import find_font, load_font
    from vicp.core.plot import label_placement, rotated_label_placement

    font = load_font(find_font("xy"), 12)
    assert label_placement(50.0, font, 120) == (56.0, "ra")  # room below: under the axis
    assert label_placement(115.0, font, 120)[1] == "rd"  # no room: above it
    # The rotated label is centered on the axis and kept inside the frame.
    assert rotated_label_placement(100.0, 10.0, 100.0, (20, 60), 320, 100) == (76, 30)
    assert rotated_label_placement(0.0, 10.0, 100.0, (20, 60), 320, 100)[0] == 4  # left-edge axis: inside
    assert rotated_label_placement(100.0, 0.0, 1.0, (20, 60), 320, 100)[1] == 0  # clamped to the top
    assert rotated_label_placement(100.0, 95.0, 5.0, (20, 60), 320, 100)[1] == 40  # clamped to the bottom
    # A label larger than the frame clamps to the origin instead of going negative.
    assert rotated_label_placement(100.0, 10.0, 100.0, (400, 60), 320, 100)[0] == 0
    assert rotated_label_placement(100.0, 10.0, 100.0, (20, 200), 320, 100)[1] == 0
    assert rotated_label_placement(100.0, 10.0, 100.0, (-400, -60), 320, 100) == (96, 60)  # nonsense size: 0
    # Neither side fits: clamp into the frame rather than drawing off-frame.
    ascent, descent = font.getmetrics()
    total = ascent + descent
    assert label_placement(8.0, font, total + 4) == (4.0, "ra")  # label fits the frame, axis does not
    assert label_placement(6.0, font, total - 1) == (0.0, "ra")  # label taller than the frame: top-aligned


def test_tick_label_complex() -> None:
    from vicp.core.plot import tick_label

    assert tick_label(2.0) == "2"
    assert tick_label(0.0) == ""  # the shared origin is unlabelled
    assert tick_label(1.0, imaginary=True) == "i"
    assert tick_label(-1.0, imaginary=True) == "-i"
    assert tick_label(2.5, imaginary=True) == "2.5i"
    assert tick_label(-2.0, imaginary=True) == "-2i"


def test_curve_toggle_and_complex_axis() -> None:
    curve = np.asarray(render_plot(PlotSource(expression="sin(x)", width=0.5, height=0.5), 200, 120))
    bare = np.asarray(render_plot(PlotSource(expression="sin(x)", width=0.5, height=0.5, curve=False), 200, 120))
    assert int(bare[..., 3].sum()) < int(curve[..., 3].sum())  # the curve is not drawn
    assert int(bare[..., 3].sum()) > 0  # the axes remain
    plane = np.asarray(
        render_plot(
            PlotSource(expression="x", curve=False, unit_grid=True, complex_axis=True, y_range=(-1.0, 1.0), ticks=1),
            200,
            120,
        )
    )
    assert int(plane[..., 3].sum()) > int(bare[..., 3].sum())  # grid and complex labels add ink
    # An explicit label wins over the complex default.
    overridden = np.asarray(
        render_plot(PlotSource(expression="x", complex_axis=True, x_label="time", ticks=1), 200, 120)
    )
    assert int(overridden[..., 3].sum()) > 0


def test_plot_content_is_clipped_to_the_box() -> None:
    spec = PlotSource(
        expression="x",
        width=0.5,
        height=0.5,
        x_range=(-1.0, 1.0),
        y_range=(-1.0, 1.0),
        marker_points=[(50.0, 50.0)],  # far outside the plot range
    )
    arr = np.asarray(render_plot(spec, 200, 120))
    ys, xs = np.nonzero(arr[..., 3])
    # The box is x 50..150, y 30..90: the far marker must be clipped away.
    assert xs.size and xs.min() >= 50 and xs.max() <= 150
    assert ys.min() >= 30 and ys.max() <= 90


def test_unit_grid_adds_ink() -> None:
    plain = np.asarray(render_plot(PlotSource(expression="x", width=0.5, height=0.5, axes=False), 200, 120))
    grid = np.asarray(
        render_plot(PlotSource(expression="x", width=0.5, height=0.5, axes=False, unit_grid=True), 200, 120)
    )
    assert int(grid[..., 3].sum()) > int(plain[..., 3].sum())  # the integer-unit grid adds ink


def test_tangent_at_a_domain_boundary() -> None:
    # sqrt(x) at 0: only the forward difference is valid, and the tangent is drawn.
    forward = np.asarray(render_plot(PlotSource(expression="sqrt(x)", x_range=(0.0, 4.0), tangent_at=0.0), 200, 120))
    assert _has_color(forward, (255, 204, 0))
    # sqrt(5-x) at 5: only the backward difference is valid.
    backward = np.asarray(render_plot(PlotSource(expression="sqrt(5-x)", x_range=(0.0, 5.0), tangent_at=5.0), 200, 120))
    assert _has_color(backward, (255, 204, 0))


def test_tangent_at_a_pole_draws_nothing() -> None:
    # y0 is undefined at the pole even though both difference points are finite.
    pole = np.asarray(render_plot(PlotSource(expression="1/x", x_range=(-2.0, 2.0), tangent_at=0.0), 200, 120))
    assert not _has_color(pole, (255, 204, 0))


def test_tangent_range_validates() -> None:
    with pytest.raises(ValueError, match="tangent_at"):
        PlotSource(expression="x", x_range=(0.0, 1.0), tangent_at=2.0)


def test_plot_layer_in_compositor() -> None:
    from vicp.core.media.compositor import Compositor
    from vicp.core.schemas import Timeline

    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 10,
            "layers": [{"id": "fn", "start_f": 0, "end_f": 10, "source": {"kind": "plot", "expression": "sin(x)"}}],
        }
    )
    frame = Compositor(timeline, lambda _r: None).frame(3)
    assert frame.shape == (90, 160, 3) and frame.any()


@pytest.mark.parametrize(
    ("expression", "x_range", "samples"),
    [("sqrt(x)", (-1.0, 1.0), 10), ("1 / x", (-1.0, 1.0), 11), ("sqrt(x) + sqrt(-x)", (-1.0, 1.0), 11)],
)
def test_render_plot_domain_gaps(expression: str, x_range: tuple[float, float], samples: int) -> None:
    # NaN runs at the start, in the middle and at the end exercise every
    # segment-flush path (empty, lone point, long run, final short run).
    img = render_plot(PlotSource(expression=expression, x_range=x_range, samples=samples, axes=False), 100, 100)
    assert img.size == (100, 100)


def test_pow_guard_prevents_dos() -> None:
    import time

    started = time.monotonic()
    assert math.isnan(evaluate("9 ** 9 ** 8", 0))  # guarded: rejected fast, never minutes
    assert time.monotonic() - started < 2.0
    assert evaluate("2 ** 10", 0) == pytest.approx(1024)
    assert math.isnan(evaluate("2 ** -1", 0))  # negative integer exponent rejected
    assert math.isnan(evaluate("floor(x) ** floor(x)", 100))  # x-derived exponent > 64 is guarded too


def test_complex_and_type_errors_become_nan() -> None:
    assert math.isnan(evaluate("x ** 0.5", -4.0))  # math.pow: negative base -> ValueError
    assert math.isnan(evaluate("sin(x ** 0.5)", -4.0))
    assert math.isnan(evaluate("round(1.5, x)", 0.5))


def test_boolean_constants_rejected() -> None:
    with pytest.raises(ValueError, match="numeric constants"):
        evaluate("True + 1", 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x_range": (float("nan"), 5.0)},
        {"x_range": (0.0, float("inf"))},
        {"x_range": (1.0, 1.0)},
        {"y_range": (-float("inf"), 1.0)},
        {"y_range": (1.0, -1.0)},
    ],
)
def test_plot_source_rejects_bad_ranges(kwargs: dict[str, object]) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PlotSource(expression="x", **kwargs)  # type: ignore[arg-type]


def test_plot_source_equal_y_range_is_allowed() -> None:
    assert PlotSource(expression="3", y_range=(1.0, 1.0)).y_range == (1.0, 1.0)


def test_pow_guard_result_too_large() -> None:
    # 64-bit base ** 17 = 1088-bit result: operands pass, the result is capped.
    assert math.isnan(evaluate("9223372036854775808 ** 17", 0))


def test_sample_rejects_equal_range_directly() -> None:
    from vicp.core.plot import _sample

    with pytest.raises(ValueError, match="increasing"):
        _sample("x", (1.0, 1.0), 10)


def test_render_plot_ticks_add_labels() -> None:
    plain = np.asarray(render_plot(PlotSource(expression="x", width=0.5, height=0.5), 200, 100))
    with_ticks = np.asarray(render_plot(PlotSource(expression="x", ticks=5, width=0.5, height=0.5), 200, 100))
    assert int(with_ticks[..., 3].astype(int).sum()) > int(plain[..., 3].astype(int).sum())


def test_render_plot_ticks_bounds() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PlotSource(expression="x", ticks=21)


def test_eval_node_rejects_unvalidated_nodes() -> None:
    import ast

    from vicp.core.plot import _eval_node

    # The interpreter only ever sees validated trees; a node type outside the
    # whitelist is refused rather than silently mis-evaluated.
    with pytest.raises(ValueError, match="cannot evaluate Attribute"):
        _eval_node(ast.parse("a.b", mode="eval").body, {})


def test_bare_function_name_is_nan_like_eval() -> None:
    assert math.isnan(evaluate("sin", 0))  # a function is not a number
    assert math.isnan(evaluate("+sin", 0))


def test_round_ndigits_is_bounded() -> None:
    import time

    started = time.monotonic()
    assert math.isnan(evaluate("round(1, -1000000000)", 0))  # rejected fast, never minutes
    assert time.monotonic() - started < 2.0
    assert evaluate("round(1.234, 2)", 0) == pytest.approx(1.23)


def test_deep_expression_is_nan_not_a_crash() -> None:
    assert math.isnan(evaluate("1+" * 1200 + "1", 0))  # RecursionError caught at the boundary


def test_unvalidated_operator_nodes_raise_value_error() -> None:
    import ast

    from vicp.core.plot import _eval_node

    with pytest.raises(ValueError, match="cannot evaluate operator FloorDiv"):
        _eval_node(ast.parse("x // 2", mode="eval").body, {"x": 1.0})
    with pytest.raises(ValueError, match="cannot evaluate operator Not"):
        _eval_node(ast.parse("not x", mode="eval").body, {"x": 1.0})
