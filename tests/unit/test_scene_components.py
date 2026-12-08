"""Scene components: every builder renders valid SVG sized to its frame."""

from __future__ import annotations

import pytest

from vicp.core.scene_components import (
    bar_chart,
    caption_line,
    cinematic_bars,
    fade,
    stat_card,
    talking_head,
    text_card,
)
from vicp.core.svg_scene import SvgNode, render, validate

_FRAME_COMPONENTS = [
    (text_card("Ship faster", "One commit at a time"), 1080, 1920),
    (stat_card("Monthly users", "12,480"), 1080, 1920),
    (bar_chart([3.0, 8.0, 5.0], ["three", "eight", "five"]), 1080, 700),
    (caption_line("This is the hook"), 1080, 200),
    (talking_head(name="Ada"), 1080, 1920),
    (cinematic_bars(), 1920, 1080),
]


@pytest.mark.parametrize(("node", "width", "height"), _FRAME_COMPONENTS)
def test_frame_components_render_valid_svg(node: SvgNode, width: int, height: int) -> None:
    assert validate(node) == []
    assert node.tag == "svg"
    assert node.attrs["width"] == str(width)
    assert node.attrs["height"] == str(height)
    assert node.attrs["viewBox"] == f"0 0 {width} {height}"
    assert render(node).startswith("<svg ")


def test_fade_validates_and_wraps_in_an_opacity_group() -> None:
    inner = text_card("Faded")
    node = fade(inner, 0.5)
    assert validate(node) == []
    assert node.tag == "g"
    assert node.attrs["opacity"] == "0.5"
    assert node.children == [inner]


def test_text_card_shows_title_and_subtitle() -> None:
    markup = render(text_card("Ship faster", "One commit at a time"))
    assert ">Ship faster<" in markup
    assert ">One commit at a time<" in markup


def test_text_card_subtitle_is_optional() -> None:
    node = text_card("Only the title")
    assert sum(child.tag == "text" for child in node.children) == 1


def test_stat_card_shows_value_and_label() -> None:
    markup = render(stat_card("Monthly users", "12,480"))
    assert ">12,480<" in markup
    assert ">Monthly users<" in markup


def _bar_heights(node: SvgNode, color: str) -> list[float]:
    return [
        float(child.attrs["height"])
        for child in node.children
        if child.tag == "rect" and child.attrs.get("fill") == color
    ]


def test_bar_chart_draws_one_normalised_bar_per_value() -> None:
    heights = _bar_heights(bar_chart([1.0, 2.0, 4.0], color="#abcdef"), "#abcdef")
    assert len(heights) == 3
    assert heights[0] == pytest.approx(heights[2] / 4)
    assert heights[1] == pytest.approx(heights[2] / 2)


def test_bar_chart_all_zero_values_keeps_zero_height_bars() -> None:
    heights = _bar_heights(bar_chart([0.0, 0.0], color="#abcdef"), "#abcdef")
    assert heights == [0.0, 0.0]


def test_bar_chart_clamps_negative_values() -> None:
    heights = _bar_heights(bar_chart([-5.0, 5.0], color="#abcdef"), "#abcdef")
    assert heights == pytest.approx([0.0, 588.0])


def test_bar_chart_labels_under_each_bar() -> None:
    markup = render(bar_chart([1.0, 2.0], ["alpha", "beta"]))
    assert ">alpha<" in markup
    assert ">beta<" in markup


def test_bar_chart_trims_long_labels() -> None:
    assert ">a very long…<" in render(bar_chart([1.0], ["a very long label indeed"]))


def test_bar_chart_without_values_draws_only_the_baseline() -> None:
    node = bar_chart([])
    assert [child.tag for child in node.children] == ["rect"]
    assert validate(node) == []


def test_caption_line_is_a_rounded_box_with_centered_text() -> None:
    node = caption_line("A short hook")
    box, label = node.children
    assert box.tag == "rect"
    assert float(box.attrs["rx"]) == 62.0
    assert label.attrs["text-anchor"] == "middle"
    assert ">A short hook<" in render(node)


def test_talking_head_is_a_faceless_schematic() -> None:
    node = talking_head(name="Ada")
    assert sum(child.tag == "circle" for child in node.children) == 1
    assert any(child.tag == "path" for child in node.children)
    assert ">Ada<" in render(node)


def test_cinematic_bars_are_two_letterbox_strips() -> None:
    top, bottom = cinematic_bars(bar_ratio=0.25).children
    assert top.attrs == {"x": "0", "y": "0", "width": "1920", "height": "270", "fill": "#000000"}
    assert bottom.attrs["y"] == "810"
    assert bottom.attrs["height"] == "270"


@pytest.mark.parametrize("ratio", [-0.1, 0.5, 1.0])
def test_cinematic_bars_reject_invalid_ratios(ratio: float) -> None:
    with pytest.raises(ValueError, match="bar_ratio"):
        cinematic_bars(bar_ratio=ratio)


def test_fade_rejects_invalid_opacity() -> None:
    with pytest.raises(ValueError, match="opacity"):
        fade(text_card("Too much"), 1.5)


def test_components_accept_custom_frame_sizes() -> None:
    assert caption_line("Small", width=720, height=320, font_size=60).attrs["viewBox"] == "0 0 720 320"
    assert cinematic_bars(1280, 720, bar_ratio=0.1).attrs["viewBox"] == "0 0 1280 720"
