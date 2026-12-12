"""Angle marker source: rays, arc, label and schema validation."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.angle import render_angle
from vicp.core.schemas import AngleSource


def _ink(img: object) -> int:
    return int(np.asarray(img)[..., 3].astype(int).sum())


def test_render_angle_draws_rays_and_arc() -> None:
    img = render_angle(AngleSource(), 320, 180)
    assert img.size == (320, 180) and img.mode == "RGBA"
    assert _ink(img) > 0


def test_render_angle_label_adds_ink() -> None:
    plain = render_angle(AngleSource(show_value=False), 320, 180)
    labelled = render_angle(AngleSource(), 320, 180)
    custom = render_angle(AngleSource(label="theta"), 320, 180)
    assert _ink(labelled) > _ink(plain)
    assert _ink(custom) > _ink(plain)


@pytest.mark.parametrize("degrees", [15.0, 90.0, 270.0, 359.0])
def test_render_angle_wide_ranges(degrees: float) -> None:
    assert _ink(render_angle(AngleSource(degrees=degrees), 200, 200)) > 0


def test_right_angle_marker() -> None:
    arc = render_angle(AngleSource(degrees=90), 320, 180)
    square = render_angle(AngleSource(degrees=90, marker="square"), 320, 180)
    assert _ink(square) > 0
    assert np.asarray(square).tobytes() != np.asarray(arc).tobytes()  # a square, not an arc


def test_angle_source_validates() -> None:
    with pytest.raises(ValidationError):
        AngleSource(degrees=0)
    with pytest.raises(ValidationError):
        AngleSource(degrees=360)
    with pytest.raises(ValidationError):
        AngleSource(radius=0)
    with pytest.raises(ValidationError):
        AngleSource(line_width=0)
    # The renderer keeps its own guard for callers bypassing validation.
    with pytest.raises(ValueError, match="degrees"):
        render_angle(AngleSource.model_construct(degrees=0.0), 100, 100)


def test_angle_layer_in_compositor() -> None:
    from vicp.core.media.compositor import Compositor
    from vicp.core.schemas import Timeline

    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 10,
            "layers": [{"id": "a", "start_f": 0, "end_f": 10, "source": {"kind": "angle", "degrees": 45}}],
        }
    )
    frame = Compositor(timeline, lambda _r: None).frame(3)
    assert frame.shape == (90, 160, 3) and frame.any()
