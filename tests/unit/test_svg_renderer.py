"""SVG renderer path: Pillow fallback rasterisation and the per-compositor subtree cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from vicp.media.compositor import Compositor

from vicp.core.svg_scene import RenderStats, SvgNode, circle, group, path, rect, render, svg, text
from vicp.schemas import Timeline

W, H = 320, 180


def tl() -> Timeline:
    return Timeline.model_validate({"width": W, "height": H, "duration_f": 10, "background": "#000000"})


def no_assets(ref: str) -> Path:
    raise KeyError(ref)


def compositor(**kwargs: Any) -> Compositor:
    return Compositor(tl(), no_assets, **kwargs)


def mixed_tree() -> SvgNode:
    return svg(
        W,
        H,
        [
            rect(0, 0, W, H, fill="#101820"),
            group(
                [circle(80, 90, 40, fill="#ff0000"), rect(180, 40, 100, 60, fill="#00ff00", rx=8)],
                transform="translate(10 5)",
            ),
            text(20, 160, "hi", size=32, fill="#ffffff"),
            path("M 10 170 L 200 170", stroke="#ffff00", stroke_width=4),
        ],
    )


def has_color(frame: np.ndarray, rgb: tuple[int, int, int]) -> bool:
    return bool(np.any(np.all(frame[..., :3] == rgb, axis=-1)))


# ----------------------------------------------------------------------------------- the render path
def test_mixed_tree_renders_a_frame_of_the_right_size() -> None:
    frame = np.asarray(compositor().svg_image(mixed_tree()))
    assert frame.shape == (H, W, 4)
    assert tuple(frame[0, 0]) == (16, 24, 32, 255)  # opaque background, drawn first
    assert tuple(frame[95, 90]) == (255, 0, 0, 255)  # circle centre after translate(10 5)
    assert tuple(frame[75, 240]) == (0, 255, 0, 255)  # inside the rounded rect
    assert has_color(frame, (255, 255, 255))  # text
    assert has_color(frame, (255, 255, 0))  # path stroke


def test_cache_hits_on_the_second_render() -> None:
    c = compositor()
    assert c.svg_cache is not None
    c.svg_image(mixed_tree())
    first = c.svg_cache.stats()
    assert first.frames == 1 and first.cache_hits == 0 and first.cache_misses == 7

    c.svg_image(mixed_tree())
    second = c.svg_cache.stats()
    assert second.frames == 2
    assert second.cache_hits == 1  # the whole static root is reused
    assert second.nodes == first.nodes + 1  # nothing below the hit root is visited again


def test_dynamic_subtrees_bypass_the_cache() -> None:
    c = compositor()
    assert c.svg_cache is not None
    tree = svg(W, H, [group([text(0, 20, "{title}", size=20)]), rect(0, 0, 10, 10)])
    c.svg_image(tree)
    c.svg_image(tree)
    # Only the rect is static: it misses once, then hits once; the marker-bearing
    # root, group and text are visited on both passes and never counted.
    assert c.svg_cache.stats() == RenderStats(frames=2, nodes=8, cache_hits=1, cache_misses=1)


def test_output_is_identical_with_and_without_the_cache() -> None:
    cached = np.asarray(compositor().svg_image(mixed_tree()))
    plain = np.asarray(compositor(svg_cache=False).svg_image(mixed_tree()))
    assert np.array_equal(cached, plain)


def test_cache_can_be_disabled_per_compositor() -> None:
    c = compositor(svg_cache=False)
    assert c.svg_cache is None
    assert c.svg_markup(mixed_tree()) == render(mixed_tree())


def test_draw_svg_composites_onto_a_canvas() -> None:
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    compositor().draw_svg(canvas, svg(W, H, [rect(0, 0, 10, 10, fill="#ff0000")]))
    assert canvas.getpixel((5, 5)) == (255, 0, 0, 255)
    assert canvas.getpixel((100, 100)) == (0, 0, 0, 0)


# ------------------------------------------------------------------------------- Pillow rasterisation
def test_viewbox_is_fitted_and_centred_into_the_frame() -> None:
    frame = np.asarray(compositor().svg_image(svg(100, 100, [rect(0, 0, 100, 100, fill="#ff0000")])))
    assert tuple(frame[90, 160]) == (255, 0, 0, 255)  # centre of the 180x180 fitted square
    assert frame[90, 10, 3] == 0  # letterboxed left edge stays transparent


def test_root_without_viewbox_uses_its_own_size() -> None:
    tree = SvgNode("svg", {"width": "100", "height": "50"}, [rect(0, 0, 100, 50, fill="#ff0000")])
    frame = np.asarray(compositor().svg_image(tree))
    assert tuple(frame[90, 160]) == (255, 0, 0, 255)
    assert frame[5, 160, 3] == 0  # 320x160 fitted area is centred vertically


@pytest.mark.parametrize("fill", ["#ffffff80", "#ffffff"])
def test_alpha_and_group_opacity_blend(fill: str) -> None:
    tree = svg(W, H, [group([rect(0, 0, W, H, fill=fill)], opacity=0.5)])
    frame = np.asarray(compositor().svg_image(tree))
    assert tuple(frame[90, 160]) == (255, 255, 255, 64 if fill == "#ffffff80" else 128)


def test_transforms_place_shapes() -> None:
    tree = svg(
        W,
        H,
        [
            group([rect(0, 0, 10, 10, fill="#ff0000")], transform="translate(20 5) scale(2)"),
            group([circle(20, 20, 10, fill="#00ff00")], transform="rotate(30 20 20)"),
            group([rect(0, 0, 10, 10, fill="#0000ff")], transform="matrix(1 0 0 1 100 100)"),
            group([circle(50, 50, 8, fill="#ffff00")], transform="rotate(30)"),
            group([rect(0, 0, 10, 10, fill="#ff00ff", stroke="#00ffff")], transform="rotate(20) skewX(5)"),
        ],
    )
    frame = np.asarray(compositor().svg_image(tree))
    assert tuple(frame[10, 25]) == (255, 0, 0, 255)  # translated and scaled rect
    assert tuple(frame[20, 20]) == (0, 255, 0, 255)  # rotated about its own centre
    assert tuple(frame[105, 105]) == (0, 0, 255, 255)  # matrix translation
    assert has_color(frame, (255, 255, 0))  # rotate() about the origin, sampled as a polygon
    assert has_color(frame, (255, 0, 255)) and has_color(frame, (0, 255, 255))  # skew is ignored, stroke kept


def test_empty_and_off_screen_elements_are_skipped() -> None:
    tree = svg(
        W,
        H,
        [
            rect(0, 0, 0, 10, fill="#ff0000"),  # zero width
            circle(10, 10, 0, fill="#ff0000"),  # zero radius
            SvgNode("text", {"x": "0", "y": "0"}),  # no text content
            text(0, 20, "invisible", fill="none"),  # nothing to paint
            rect(1000, 1000, 10, 10, fill="#ff0000"),  # fully off-screen
            SvgNode("line", {"x1": "0"}),  # unsupported element
        ],
    )
    frame = np.asarray(compositor().svg_image(tree))
    assert not frame[..., 3].any()


def test_path_edge_cases() -> None:
    tree = svg(
        W,
        H,
        [
            path("10 10", stroke="#ff0000"),  # numbers before any command
            path("Z M 0 0 L 10 10", stroke="#ff0000"),  # closepath before a subpath exists
            path("M 10 10 L 20 20 M 30 30 L 40 40", stroke="#ff0000"),  # a moveto flushes the previous one
            path("M 0 0", stroke="#ff0000"),  # one point: too short to stroke
            path("M 5 5", fill="#ff0000"),  # one point: too short to fill
            path("M 50 50 L 80 50 L 65 80", fill="#00ff00"),  # fill only, no stroke branch
            path("M 100 100 L 130 100", stroke="#0000ff", stroke_width=0),  # zero stroke width
        ],
    )
    frame = np.asarray(compositor().svg_image(tree))
    assert has_color(frame, (255, 0, 0))
    assert has_color(frame, (0, 255, 0))
    assert not has_color(frame, (0, 0, 255))


@pytest.mark.parametrize(
    "d",
    [
        "M 10 20 H 100 V 80 C 90 90 70 90 60 80 Q 40 60 20 80 Z",
        "m 10 20 h 90 v 60 c -10 10 -30 10 -40 0 q -20 -20 -40 0 z",
    ],
)
def test_path_commands_are_flattened(d: str) -> None:
    tree = svg(W, H, [path(d, fill="#0000ff", stroke="#00ff00", stroke_width=3)])
    frame = np.asarray(compositor().svg_image(tree))
    assert has_color(frame, (0, 0, 255))
    assert has_color(frame, (0, 255, 0))


@pytest.mark.parametrize("anchor", ["start", "middle", "end"])
def test_text_anchors_draw_ink(anchor: str) -> None:
    tree = svg(W, H, [text(160 if anchor == "middle" else 310, 90, "hi", size=20, anchor=anchor)])
    frame = np.asarray(compositor().svg_image(tree))
    assert has_color(frame, (0, 0, 0))


def test_malformed_path_is_skipped() -> None:
    tree = svg(W, H, [path("M 10", stroke="#ff0000"), rect(0, 0, 5, 5, fill="#00ff00")])
    frame = np.asarray(compositor().svg_image(tree))
    assert has_color(frame, (0, 255, 0))
    assert not has_color(frame, (255, 0, 0))
