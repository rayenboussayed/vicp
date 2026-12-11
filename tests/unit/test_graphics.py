"""Graphics templates: layers, timing, text requirements, brand and id reuse."""

from __future__ import annotations

from itertools import pairwise

import pytest
from pydantic import ValidationError

from vicp.core.graphics import DEFAULT_BRAND, GraphicsSpec, template_layers, unique_layers
from vicp.core.schemas import TextSource


def spec(template: str, **extra: object) -> GraphicsSpec:
    return GraphicsSpec.model_validate({"template": template, "start_f": 10, "end_f": 40, **extra})


def test_spec_requires_an_ordered_window() -> None:
    with pytest.raises(ValidationError, match="end_f must be greater"):
        GraphicsSpec(template="title", start_f=5, end_f=5, title="x")


@pytest.mark.parametrize(
    ("template", "extra", "expected"),
    [
        ("title", {"title": "Hello"}, {"title-main"}),
        ("title", {"title": "Hello", "subtitle": "World"}, {"title-main", "title-sub"}),
        ("lower-third", {"name": "Ada"}, {"lower-third-bar", "lower-third-name"}),
        ("lower-third", {"name": "Ada", "subtitle": "Analyst"}, {"lower-third-role"}),
        ("chapter", {"title": "Part 2"}, {"chapter-chip", "chapter-text"}),
        ("progress", {}, {"progress-bar"}),
        ("bug", {"title": "@handle"}, {"bug-text"}),
        ("sticker", {"title": "NEW"}, {"sticker-chip", "sticker-text"}),
        ("hook", {"title": "How"}, {"hook-title", "hook-line"}),
        ("meme", {"title": "top", "subtitle": "bottom"}, {"meme-top", "meme-bottom"}),
        ("meme", {"title": "only top"}, {"meme-top"}),
    ],
)
def test_templates_build_the_expected_layers(template: str, extra: dict[str, object], expected: set[str]) -> None:
    layers = template_layers(spec(template, **extra))
    assert expected <= {layer.id for layer in layers}
    for layer in layers:
        assert (layer.start_f, layer.end_f) == (10, 40)
        assert layer.source.kind in {"text", "shape"}


def test_countdown_spans_the_window_contiguously() -> None:
    layers = template_layers(spec("countdown", count_from=3))
    texts = [layer.source.text for layer in layers if isinstance(layer.source, TextSource)]
    assert texts == ["3", "2", "1", "0"]
    assert layers[0].start_f == 10 and layers[-1].end_f == 40
    assert all(first.end_f == second.start_f for first, second in pairwise(layers))
    # A window shorter than the step count drops the numbers that would fall past its end.
    cramped = template_layers(GraphicsSpec(template="countdown", start_f=0, end_f=2, count_from=5))
    assert 0 < len(cramped) < 6


@pytest.mark.parametrize(
    ("template", "field"),
    [
        ("title", "title"),
        ("lower-third", "name"),
        ("chapter", "title"),
        ("bug", "title"),
        ("sticker", "title"),
        ("hook", "title"),
    ],
)
def test_templates_require_their_text(template: str, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        template_layers(spec(template))
    with pytest.raises(ValueError, match="meme needs"):
        template_layers(spec("meme"))


def test_short_windows_keep_strictly_increasing_keyframes() -> None:
    cases = [("title", {"title": "x"}), ("sticker", {"title": "x"}), ("lower-third", {"name": "x"})]
    for template, extra in cases:
        layers = template_layers(GraphicsSpec.model_validate({"template": template, "start_f": 0, "end_f": 2, **extra}))
        for layer in layers:
            frames = [keyframe.f for keyframe in layer.keyframes]
            assert frames == sorted(set(frames))


def test_brand_defaults_merge_and_validate() -> None:
    default = template_layers(spec("title", title="x"))
    assert isinstance(default[0].source, TextSource) and default[0].source.color == DEFAULT_BRAND["text"]
    custom = template_layers(spec("title", title="x", brand={"text": "#ff0000"}))
    assert isinstance(custom[0].source, TextSource) and custom[0].source.color == "#ff0000"
    with pytest.raises(ValueError):
        template_layers(spec("title", title="x", brand={"text": "not-a-color"}))


def test_position_moves_the_chapter_chip() -> None:
    chip = template_layers(spec("chapter", title="x", position="top-left"))[0]
    assert (chip.transform.x, chip.transform.y) == (0.06, 0.08)


def test_unique_layers_renames_collisions() -> None:
    layers = template_layers(spec("title", title="x"))
    assert unique_layers(layers, set())[0].id == "title-main"
    assert unique_layers(layers, {"title-main"})[0].id == "title-main-2"
    assert unique_layers(layers, {"title-main", "title-main-2"})[0].id == "title-main-3"
    long = layers[0].model_copy(update={"id": "x" * 64})
    renamed = unique_layers([long], {"x" * 64})[0]
    assert renamed.id != long.id and len(renamed.id) <= 64
