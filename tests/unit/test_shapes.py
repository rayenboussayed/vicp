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
