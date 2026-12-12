"""Number line source: tick math, markers and schema validation."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.number_line import nice_step, render_number_line, tick_values
from vicp.core.schemas import NumberLineSource


def test_nice_step_picks_1_2_5() -> None:
    assert nice_step(0, 10) == 1.0
    assert nice_step(0, 100) == 10.0
    assert nice_step(-1, 1) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="greater"):
        nice_step(5, 5)


def test_tick_values_are_inclusive_multiples() -> None:
    assert tick_values(-1.0, 1.0, 0.5) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert tick_values(0.3, 1.7, 0.5) == [0.5, 1.0, 1.5]
    assert tick_values(0.0, 1.0, 0.25)[0] == 0.0


def test_render_number_line_draws_ticks_and_markers() -> None:
    plain = render_number_line(NumberLineSource(), 320, 180)
    marked = render_number_line(NumberLineSource(markers=[-2.0, 3.0], marker_labels=["a", "b"]), 320, 180)
    assert plain.size == (320, 180) and plain.mode == "RGBA"
    assert int(np.asarray(plain)[..., 3].sum()) > 0
    assert int(np.asarray(marked)[..., 3].sum()) > int(np.asarray(plain)[..., 3].sum())


def test_render_number_line_skips_out_of_range_markers_and_explicit_step() -> None:
    img = render_number_line(NumberLineSource(step=2.0, markers=[99.0]), 200, 100)
    assert np.asarray(img)[..., 3].any()


def test_render_number_line_validates() -> None:
    with pytest.raises(ValueError, match="greater"):
        render_number_line(NumberLineSource(start=1.0, end=1.0), 100, 100)
    with pytest.raises(ValueError, match="positive"):
        render_number_line(NumberLineSource.model_construct(start=0.0, end=1.0, step=0.0), 100, 100)
    with pytest.raises(ValidationError):
        NumberLineSource(step=0)
    with pytest.raises(ValidationError):
        NumberLineSource(width=0)


def test_number_line_layer_in_compositor() -> None:
    from vicp.core.media.compositor import Compositor
    from vicp.core.schemas import Timeline

    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 10,
            "layers": [{"id": "n", "start_f": 0, "end_f": 10, "source": {"kind": "number_line", "markers": [1.0]}}],
        }
    )
    frame = Compositor(timeline, lambda _r: None).frame(3)
    assert frame.shape == (90, 160, 3) and frame.any()
