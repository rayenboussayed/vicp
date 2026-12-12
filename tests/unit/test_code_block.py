"""Code block source: syntax highlighting, layout and schema validation."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.code_block import _token_color, _token_lines, render_code
from vicp.core.schemas import CodeSource

CODE = "def add(a, b):\n    return a + b\n"


def test_render_code_basic() -> None:
    img = render_code(CodeSource(code=CODE), 640, 360)
    assert img.size == (640, 360) and img.mode == "RGBA"
    assert np.asarray(img)[..., 3].any()


def test_render_code_without_line_numbers_or_background() -> None:
    img = render_code(CodeSource(code="print('hi')", line_numbers=False, background=None), 320, 180)
    assert np.asarray(img)[..., 3].any()


def test_render_code_unknown_language_falls_back_to_text() -> None:
    lines = _token_lines("just text", "not-a-real-language")
    assert lines == [[("just text", lines[0][0][1])]]


def test_render_code_trailing_newline_has_no_extra_line() -> None:
    assert len(_token_lines("a\nb\n", "python")) == 2
    assert len(_token_lines("a\nb", "python")) == 2  # no trailing newline: nothing to drop
    assert _token_lines("", "python") == [[]]


def test_render_code_shrinks_long_lines() -> None:
    long_line = "x = " + "1 + " * 200 + "1"
    img = render_code(CodeSource(code=long_line, size=0.3), 200, 100)
    assert img.size == (200, 100)


def test_token_color_fallback() -> None:
    class _Style:
        def style_for_token(self, _token: object) -> dict[str, object]:
            return {"color": None}

    assert _token_color(_Style(), object(), (1, 2, 3, 4)) == (1, 2, 3, 4)
    colored = _token_color(
        type("S", (), {"style_for_token": lambda self, _t: {"color": "ff8000"}})(), object(), (0, 0, 0, 0)
    )
    assert colored == (255, 128, 0, 255)


def test_render_code_shrinks_tall_blocks() -> None:
    tall = "\n".join(f"line {index}" for index in range(100))
    img = render_code(CodeSource(code=tall, size=0.2), 200, 100)
    assert img.size == (200, 100)


def test_code_source_validates() -> None:
    with pytest.raises(ValidationError):
        CodeSource(code="")
    with pytest.raises(ValidationError):
        CodeSource(code="x", size=0)
    assert CodeSource(code="x").language == "python"


def test_code_layer_in_compositor() -> None:
    from vicp.core.media.compositor import Compositor
    from vicp.core.schemas import Timeline

    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 10,
            "layers": [{"id": "c", "start_f": 0, "end_f": 10, "source": {"kind": "code", "code": "x = 1"}}],
        }
    )
    frame = Compositor(timeline, lambda _r: None).frame(3)
    assert frame.shape == (90, 160, 3) and frame.any()
