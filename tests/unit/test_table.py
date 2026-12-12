"""Table source: grid rendering and schema validation."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.schemas import TableSource
from vicp.core.table import render_table


def test_render_table_basic() -> None:
    spec = TableSource(rows=[["Name", "Price"], ["Apple", "1"], ["Pear", "2"]])
    img = render_table(spec, 320, 180)
    assert img.size == (320, 180) and img.mode == "RGBA"
    assert np.asarray(img)[..., 3].any()


def test_render_table_without_header_and_ragged_rows() -> None:
    spec = TableSource(rows=[["a"], ["b", "c", "d"]], header=False)
    img = render_table(spec, 200, 100)
    assert np.asarray(img)[..., 3].any()


def test_render_table_shrinks_to_fit() -> None:
    wide = TableSource(rows=[["column " * 5, "value " * 5], ["x" * 40, "y" * 40]], size=0.3)
    img = render_table(wide, 160, 90)
    assert img.size == (160, 90)


def test_render_table_shrinks_tall_tables() -> None:
    tall = TableSource(rows=[[f"row {index}", str(index)] for index in range(40)], size=0.2)
    assert render_table(tall, 200, 100).size == (200, 100)


def test_table_validates() -> None:
    with pytest.raises(ValidationError):
        TableSource(rows=[])
    with pytest.raises(ValidationError, match="non-empty"):
        TableSource(rows=[["a"], []])
    with pytest.raises(ValidationError, match="at most 200"):
        TableSource(rows=[["x" * 201]])
    with pytest.raises(ValidationError):
        TableSource(rows=[["a"]], size=0)


def test_table_render_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="no text"):
        render_table(TableSource(rows=[["  "]]), 100, 100)
    with pytest.raises(ValidationError, match="too many columns"):
        TableSource(rows=[["x"] * 21])


def test_table_layer_in_compositor() -> None:
    from vicp.core.media.compositor import Compositor
    from vicp.core.schemas import Timeline

    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 10,
            "layers": [
                {"id": "t", "start_f": 0, "end_f": 10, "source": {"kind": "table", "rows": [["a", "b"], ["c", "d"]]}}
            ],
        }
    )
    frame = Compositor(timeline, lambda _r: None).frame(3)
    assert frame.shape == (90, 160, 3) and frame.any()


def test_matrix_brackets_add_ink() -> None:
    plain = np.asarray(render_table(TableSource(rows=[["1", "2"], ["3", "4"]], header=False), 200, 100))
    bracketed = np.asarray(
        render_table(TableSource(rows=[["1", "2"], ["3", "4"]], header=False, matrix=True), 200, 100)
    )
    assert int(bracketed[..., 3].astype(int).sum()) > int(plain[..., 3].astype(int).sum())
