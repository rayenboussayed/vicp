"""CSS placement mapping for film.html clips."""

from __future__ import annotations

import pytest

from vicp.core.css_transform import CssPlacement, apply_to_clip_html, from_layer, placement, to_style, validate
from vicp.core.schemas import Layer

LAYER = {"id": "a", "start_f": 0, "end_f": 10, "source": {"kind": "color", "color": "#000000"}}


def test_placement_converts_fractions_to_pixels() -> None:
    p = placement(0.25, 0.5, 0.5, 0.25, frame_w=1920, frame_h=1080)
    assert (p.left, p.top, p.width, p.height) == ("480px", "540px", "960px", "270px")
    assert p.rotate == "0deg"
    assert (p.z, p.rx, p.ry, p.opacity) == (0.0, 0.0, 0.0, 1.0)


def test_placement_keeps_rotation_depth_and_opacity() -> None:
    p = placement(0.1, 0.2, 0.3, 0.4, frame_w=1000, frame_h=500, rotate=-15.0, z=40.0, rx=10.0, ry=-5.0, opacity=0.5)
    assert (p.left, p.top, p.width, p.height) == ("100px", "100px", "300px", "200px")
    assert p.rotate == "-15deg"
    assert (p.z, p.rx, p.ry, p.opacity) == (40.0, 10.0, -5.0, 0.5)


def test_placement_rounds_fractional_pixels() -> None:
    p = placement(1 / 3, 0.0, 1 / 3, 0.0, frame_w=100, frame_h=100)
    assert p.left == "33.333px"
    assert p.top == "0px"
    assert p.width == "33.333px"
    assert p.height == "0px"


def test_to_style_contains_every_declaration() -> None:
    p = placement(0.5, 0.5, 0.25, 0.25, frame_w=1080, frame_h=1920, rotate=45.0, z=30.0, rx=12.5, ry=-8.0, opacity=0.8)
    style = to_style(p)
    assert "left: 540px" in style
    assert "top: 960px" in style
    assert "width: 270px" in style
    assert "height: 480px" in style
    assert "transform: translateZ(30px) rotateX(12.5deg) rotateY(-8deg) rotate(45deg)" in style
    assert "transform-style: preserve-3d" in style
    assert "perspective: 1000px" in style
    assert style.endswith("opacity: 0.8")


def test_from_layer_uses_the_transform() -> None:
    layer = Layer.model_validate(
        {
            **LAYER,
            "z": 3,
            "transform": {"x": 0.25, "y": 0.75, "width": 0.5, "height": 0.5, "rotation": 30, "opacity": 0.5},
        }
    )
    p = from_layer(layer, 1000, 800)
    assert (p.left, p.top, p.width, p.height) == ("250px", "600px", "500px", "400px")
    assert p.rotate == "30deg"
    assert p.z == 3.0
    assert p.opacity == 0.5


def test_from_layer_reads_the_3d_transform() -> None:
    layer = Layer.model_validate({**LAYER, "z": 3, "transform": {"rotation_x": 10.0, "rotation_y": -5.0, "z": 40.0}})
    p = from_layer(layer, 1000, 800)
    assert (p.rx, p.ry, p.z) == (10.0, -5.0, 43.0)  # stacking z + transform z
    style = to_style(p)
    assert "transform: translateZ(43px) rotateX(10deg) rotateY(-5deg) rotate(0deg)" in style
    assert "transform-style: preserve-3d" in style and "perspective: 1000px" in style


def test_from_layer_defaults_to_the_full_frame() -> None:
    p = from_layer(Layer.model_validate(LAYER), 640, 360)
    assert (p.left, p.top, p.width, p.height) == ("320px", "180px", "640px", "360px")
    assert (p.rx, p.ry, p.z) == (0.0, 0.0, 0.0)


def test_validate_accepts_a_generated_placement() -> None:
    assert validate(placement(0.1, 0.2, 0.3, 0.4, frame_w=100, frame_h=100, opacity=0.5)) == []


def test_validate_reports_bad_px_values_and_opacity() -> None:
    p = CssPlacement(left="10", top="1px", width="2em", height="3px", rotate="0deg", z=0, rx=0, ry=0, opacity=1.5)
    errors = validate(p)
    assert len(errors) == 3
    assert any("left" in error for error in errors)
    assert any("width" in error for error in errors)
    assert any("opacity" in error for error in errors)


def test_validate_rejects_negative_opacity() -> None:
    p = placement(0.0, 0.0, 1.0, 1.0, frame_w=10, frame_h=10, opacity=-0.1)
    assert validate(p) == ["opacity must be within [0, 1], got -0.1"]


def test_apply_to_clip_html_injects_a_style() -> None:
    p = placement(0.5, 0.5, 0.5, 0.5, frame_w=100, frame_h=100)
    out = apply_to_clip_html('<video src="clip.mp4" muted></video>', p)
    assert out == f'<video src="clip.mp4" muted style="{to_style(p)}"></video>'


def test_apply_to_clip_html_replaces_only_the_first_style() -> None:
    p = placement(0.1, 0.1, 0.2, 0.2, frame_w=100, frame_h=100)
    html = '<div class="clip" style="left:0px"><span style="color:red">x</span></div>'
    out = apply_to_clip_html(html, p)
    assert f'style="{to_style(p)}"' in out
    assert 'style="color:red"' in out
    assert out.count("style=") == 2
    assert "left:0px" not in out


def test_apply_to_clip_html_keeps_a_self_closing_tag() -> None:
    p = placement(0.0, 0.0, 0.5, 0.5, frame_w=100, frame_h=100)
    out = apply_to_clip_html('  <img src="a.png" />\n', p)
    assert out == f'  <img src="a.png" style="{to_style(p)}" />\n'


def test_apply_to_clip_html_handles_an_attribute_value_with_a_gt() -> None:
    p = placement(0.0, 0.0, 1.0, 1.0, frame_w=10, frame_h=10)
    out = apply_to_clip_html('<div data-note="a>b">x</div>', p)
    assert out == f'<div data-note="a>b" style="{to_style(p)}">x</div>'


def test_apply_to_clip_html_requires_an_element() -> None:
    p = placement(0.0, 0.0, 1.0, 1.0, frame_w=10, frame_h=10)
    with pytest.raises(ValueError, match="no element"):
        apply_to_clip_html("plain text", p)
