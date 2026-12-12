"""Shape geometry helpers: outline paths and dashed strokes."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vicp.core.media.shapes import brace_points, dashed_paths, ellipse_points, rounded_rect_points, shape_paths
from vicp.core.schemas import ShapeSource

SHAPES = [
    "rect",
    "rounded",
    "circle",
    "ellipse",
    "triangle",
    "star",
    "arrow",
    "line",
    "ring",
    "brace",
    "arc",
    "polygon",
    "grid",
    "cross",
    "annulus",
    "sector",
    "polar_grid",
    "elbow",
    "polygram",
    "double_arrow",
]


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_has_outline_paths(shape: str) -> None:
    paths = shape_paths(ShapeSource(shape=shape), 100.0, 60.0)
    assert paths and all(len(path) >= 2 for path in paths)


@pytest.mark.parametrize("shape", SHAPES)
def test_dashed_paths_draws_ink(shape: str) -> None:
    img = Image.new("RGBA", (100, 60), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    dashed_paths(draw, shape_paths(ShapeSource(shape=shape), 100.0, 60.0), (255, 255, 255, 255), 1, dash=8.0)
    assert np.asarray(img)[..., 3].any()


def test_new_shape_geometry() -> None:
    from vicp.core.media.shapes import annulus_hole

    assert annulus_hole(100.0, 60.0, 0.25) == (50.0, 30.0, 25.0, 15.0)  # hole = outer scaled by 2*radius
    assert annulus_hole(100.0, 60.0, 0.5)[2] == pytest.approx(49.5)  # capped so a hairline ring remains
    annulus = shape_paths(ShapeSource(shape="annulus", radius=0.25), 100.0, 60.0)
    assert len(annulus) == 2  # outer ellipse plus the hole
    assert annulus[1][0] == pytest.approx((75.0, 30.0))  # dashed hole matches the solid hole geometry
    sector = shape_paths(ShapeSource(shape="sector", angle=90), 100.0, 60.0)
    assert sector[0][0] == (50.0, 30.0) and sector[0][-1] == (50.0, 30.0)  # closes back to the center
    assert sector[0][1] == pytest.approx((100.0, 30.0))  # Manim starts at 3 o'clock...
    assert sector[0][-2] == pytest.approx((50.0, 0.0))  # ...and turns counter-clockwise (up on screen)
    elbow = shape_paths(ShapeSource(shape="elbow"), 100.0, 60.0)
    assert elbow == [[(0.0, 0.0), (0.0, 59.0), (99.0, 59.0)]]  # right-angle connector
    star = shape_paths(ShapeSource(shape="polygram", points=5, step=2), 100.0, 100.0)
    assert len(star) == 1 and len(star[0]) == 6  # one closed 5-point loop (a pentagram)
    double = shape_paths(ShapeSource(shape="polygram", points=6, step=2), 100.0, 100.0)
    assert len(double) == 2 and all(len(loop) == 4 for loop in double)  # two triangles
    double = shape_paths(ShapeSource(shape="double_arrow"), 100.0, 60.0)
    assert len(double) == 3  # shaft plus one head outline per end
    assert double[0][0] == pytest.approx((20.0, 30.0))  # head = min(height/2, width*0.2)
    polar = shape_paths(ShapeSource(shape="polar_grid", points=4), 100.0, 60.0)
    assert len(polar) == 4 + 8  # four rings plus two spokes per ring
    assert polar[3][0] == pytest.approx((99.0, 29.5))  # outermost ring stays inside the pixel bounds


def test_arc_start_and_sweep() -> None:
    arc = shape_paths(ShapeSource(shape="arc", start_angle=0.0, sweep=90.0), 100.0, 60.0)[0]
    assert len(arc) == 33
    assert arc[0] == pytest.approx((100.0, 30.0))  # 3 o'clock
    assert arc[-1] == pytest.approx((50.0, 60.0))  # swept clockwise on screen (y grows down)
    with pytest.raises(ValueError):
        ShapeSource(shape="arc", sweep=0)


def test_polyline_shape() -> None:
    vertices = [(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]
    open_paths = shape_paths(ShapeSource(shape="polyline", vertices=vertices), 100.0, 60.0)
    assert open_paths == [[(0.0, 0.0), (99.0, 0.0), (49.5, 59.0)]]
    closed = shape_paths(ShapeSource(shape="polyline", vertices=vertices, closed=True), 100.0, 60.0)
    assert closed[0][-1] == closed[0][0] and len(closed[0]) == 4
    # A two-point closed polyline stays open: there is nothing to close.
    two = shape_paths(ShapeSource(shape="polyline", vertices=[(0.0, 0.0), (1.0, 1.0)], closed=True), 100.0, 60.0)
    assert len(two[0]) == 2
    with pytest.raises(ValueError, match="two vertices"):
        ShapeSource(shape="polyline", vertices=[(0.0, 0.0)])
    img = Image.new("RGBA", (100, 60), (0, 0, 0, 0))
    dashed_paths(ImageDraw.Draw(img), open_paths, (255, 255, 255, 255), 1, dash=8.0)
    assert np.asarray(img)[..., 3].any()


def test_dashed_paths_zero_dash_is_a_no_op() -> None:
    img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    dashed_paths(ImageDraw.Draw(img), [[(0, 0), (9, 9)]], (255, 255, 255, 255), 1, dash=0.0)
    assert not np.asarray(img)[..., 3].any()


def test_geometry_helpers() -> None:
    ellipse = ellipse_points(5, 5, 4, 2, steps=8)
    assert ellipse[0] == ellipse[-1] and len(ellipse) == 9
    rounded = rounded_rect_points(20, 10, radius=2)
    assert rounded[0] == rounded[-1]
    assert rounded_rect_points(10, 10, radius=50)[0] == rounded_rect_points(10, 10, radius=50)[-1]  # clamped
    brace = brace_points(80, 20)
    assert brace[0][1] == 20 and min(point[1] for point in brace) < 12
