"""Chart source: bar geometry, baselines, labels and schema validation."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.chart import render_chart
from vicp.core.schemas import ChartSource


def _ink(img: object) -> int:
    return int(np.asarray(img)[..., 3].astype(int).sum())


def test_render_chart_basic() -> None:
    img = render_chart(ChartSource(values=[1, 2, 3]), 320, 180)
    assert img.size == (320, 180) and img.mode == "RGBA"
    assert _ink(img) > 0


def test_render_chart_negative_values_grow_downward() -> None:
    spec = ChartSource(values=[-2, 2], width=0.9, height=0.9, show_values=True)
    img = render_chart(spec, 200, 100)
    arr = np.asarray(img)[..., 3]
    mid = 50  # zero baseline is at the middle for symmetric values
    assert arr[:mid].any() and arr[mid:].any()


def test_render_chart_labels_and_custom_colors() -> None:
    plain = render_chart(ChartSource(values=[1, 2]), 200, 100)
    labelled = render_chart(ChartSource(values=[1, 2], labels=["a", "b"], colors=["#ff0000"]), 200, 100)
    assert _ink(labelled) > _ink(plain)


def test_render_chart_all_zero_span_does_not_divide_by_zero() -> None:
    img = render_chart(ChartSource(values=[0, 0]), 100, 100)
    assert img.size == (100, 100)


def test_chart_source_validates() -> None:
    with pytest.raises(ValidationError):
        ChartSource(values=[])
    with pytest.raises(ValidationError):
        ChartSource(values=[1], width=0)
    with pytest.raises(ValidationError):
        ChartSource(values=[1], colors=["#ffffff"] * 9)


def test_chart_layer_in_compositor() -> None:
    from vicp.core.media.compositor import Compositor
    from vicp.core.schemas import Timeline

    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 10,
            "layers": [{"id": "c", "start_f": 0, "end_f": 10, "source": {"kind": "chart", "values": [1, 4, 2]}}],
        }
    )
    frame = Compositor(timeline, lambda _r: None).frame(3)
    assert frame.shape == (90, 160, 3) and frame.any()
