"""Arbitrary SVG-style paths: parsing, curve sampling and box fitting."""

from __future__ import annotations

import numpy as np
import pytest

from vicp.core.path_shape import parse_path, render_path
from vicp.core.schemas import PathSource


def test_parse_simple_polygon() -> None:
    paths = parse_path("M 0 0 L 10 0 L 10 5 Z")
    assert len(paths) == 1
    assert paths[0][0] == (0.0, 0.0) and paths[0][-1] == (0.0, 0.0)  # Z closes
    assert len(paths[0]) == 4


def test_parse_z_with_nothing_open_is_a_no_op() -> None:
    assert parse_path("M 0 0 Z Z") == [[(0.0, 0.0), (0.0, 0.0)]]


def test_parse_multiple_subpaths_and_hv() -> None:
    paths = parse_path("M 0 0 H 5 V 5 M 20 20 L 30 20")
    assert len(paths) == 2
    assert paths[0] == [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]
    assert paths[1] == [(20.0, 20.0), (30.0, 20.0)]


def test_parse_curves_are_sampled() -> None:
    quad = parse_path("M 0 0 Q 5 10 10 0")[0]
    cubic = parse_path("M 0 0 C 0 5 10 5 10 0")[0]
    assert len(quad) == 1 + 16 and len(cubic) == 1 + 24
    assert quad[-1] == pytest.approx((10.0, 0.0))
    assert cubic[-1] == pytest.approx((10.0, 0.0))
    assert max(y for _, y in quad) > 0  # the curve bows


def test_parse_rejects_bad_data() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_path("")
    with pytest.raises(ValueError, match="only contain"):
        parse_path("M 0 0 X 1")
    with pytest.raises(ValueError, match="expected a command"):
        parse_path("1 2")
    with pytest.raises(ValueError, match="needs 2 numbers"):
        parse_path("M 0")
    with pytest.raises(ValueError, match="before a moveto"):
        parse_path("L 1 1")


def test_render_path_fits_box_and_fills() -> None:
    spec = PathSource(d="M 0 0 L 10 0 L 10 10 L 0 10 Z", width=0.5, height=0.5, line_width=1)
    img = np.asarray(render_path(spec, 200, 100))
    ys, xs = np.nonzero(img[..., 3])
    # The 100x50 box is centered: x 75..125, y 25..75.
    assert xs.size and xs.min() >= 75 - 1 and xs.max() <= 125 + 1
    assert ys.min() >= 25 - 1 and ys.max() <= 75 + 1
    filled = np.asarray(render_path(spec.model_copy(update={"fill": True}), 200, 100))
    assert int(filled[..., 3].sum()) > int(img[..., 3].sum())  # fill adds ink
    # A moveto-only subpath has a single point and draws nothing.
    assert not np.asarray(render_path(PathSource(d="M 5 5"), 100, 100))[..., 3].any()
