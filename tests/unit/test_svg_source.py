"""SVG source: Skia rasterization, fitting and error paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from vicp.core.media import skia_canvas
from vicp.core.media.skia_canvas import render_svg

SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">'
    '<rect width="100" height="50" fill="#ff0000"/></svg>'
)


def _svg(tmp_path: Path, body: str = SVG, name: str = "art.svg") -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


needs_skia = pytest.mark.skipif(not skia_canvas.skia_available(), reason="skia not importable (needs libegl1)")


@needs_skia
def test_render_svg_preserves_aspect(tmp_path: Path) -> None:
    path = _svg(tmp_path)
    exact = render_svg(str(path), 200, 100)
    assert exact.shape == (100, 200, 4)
    assert tuple(exact[10, 10]) == (255, 0, 0, 255)
    fitted = render_svg(str(path), 100, 100)  # 2:1 svg fits to 100x50
    assert fitted.shape == (50, 100, 4)


@needs_skia
def test_render_svg_without_intrinsic_size(tmp_path: Path) -> None:
    path = _svg(tmp_path, '<svg xmlns="http://www.w3.org/2000/svg"><circle cx="5" cy="5" r="4"/></svg>')
    assert render_svg(str(path), 40, 20).shape == (20, 40, 4)


@needs_skia
def test_render_svg_error_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        render_svg(str(tmp_path / "missing.svg"), 10, 10)
    with pytest.raises(ValueError, match="invalid"):
        render_svg(str(_svg(tmp_path, "not an svg", "bad.svg")), 10, 10)


def test_render_svg_without_skia(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(skia_canvas, "_SKIA_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="graphics"):
        render_svg(str(_svg(tmp_path)), 10, 10)


@needs_skia
def test_svg_layer_in_compositor(tmp_path: Path) -> None:
    from vicp.core.media.compositor import Compositor
    from vicp.core.schemas import Timeline

    path = _svg(tmp_path)
    timeline = Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 10,
            "layers": [{"id": "s", "start_f": 0, "end_f": 10, "source": {"kind": "svg", "asset": "art"}}],
        }
    )
    frame = Compositor(timeline, lambda _r: path).frame(3)
    assert frame.shape == (90, 160, 3) and frame.any()
