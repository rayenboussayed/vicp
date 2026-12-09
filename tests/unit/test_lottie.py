"""Lottie evaluator: parsing, keyframe sampling and SvgNode frame rendering."""

from __future__ import annotations

from typing import Any

import pytest

from vicp.core.lottie import (
    LottieLayer,
    duration_s,
    keyframed,
    layer_transform,
    parse_lottie,
    render_frame,
)
from vicp.core.svg_scene import SvgNode


def _static(value: Any) -> dict[str, Any]:
    return {"a": 0, "k": value}


def _animation(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"v": "5.7.4", "fr": 30, "ip": 0, "op": 60, "w": 100, "h": 80, "layers": []}
    data.update(overrides)
    return data


def _layer(kind: int = 4, **overrides: Any) -> dict[str, Any]:
    layer: dict[str, Any] = {"ty": kind, "nm": f"layer-{kind}", "ip": 0, "op": 60, "ks": {}, "shapes": []}
    layer.update(overrides)
    return layer


def _shape_layer(*items: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    return _layer(4, shapes=[{"ty": "gr", "it": list(items)}], **overrides)


def _render(data: dict[str, Any], frame: int = 0) -> SvgNode:
    return render_frame(parse_lottie(data), frame)


# -- parse_lottie ---------------------------------------------------------


def test_parse_lottie_reads_animation_and_layers() -> None:
    anim = parse_lottie(
        _animation(layers=[_layer(4, nm="shape"), _layer(1, sw=10, sh=20, sc="#ff0000"), _layer(3, nm="null")])
    )
    assert (anim.width, anim.height, anim.fps) == (100, 80, 30.0)
    assert (anim.in_frame, anim.out_frame) == (0, 60)
    assert [layer.kind for layer in anim.layers] == [4, 1, 3]
    assert anim.layers[0].name == "shape"
    assert anim.layers[1].shapes == [{"ty": "solid", "sw": 10, "sh": 20, "sc": "#ff0000"}]


def test_parse_lottie_skips_unknown_layer_kinds() -> None:
    anim = parse_lottie(_animation(layers=[_layer(99), _layer(2), _layer(4)]))
    assert [layer.kind for layer in anim.layers] == [4]


@pytest.mark.parametrize("key", ["w", "h", "fr", "ip", "op", "layers"])
def test_parse_lottie_requires_each_key(key: str) -> None:
    data = _animation()
    del data[key]
    with pytest.raises(ValueError, match=key):
        parse_lottie(data)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "object"),
        (_animation(layers="nope"), "layers"),
        (_animation(fr=0), "frame rate"),
        (_animation(fr="fast"), "number"),
        (_animation(layers=["nope"]), "layer 0"),
    ],
)
def test_parse_lottie_rejects_malformed_input(data: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_lottie(data)


def test_parse_lottie_tolerates_sparse_layers() -> None:
    layers = [
        {"ty": True},
        {"ty": "shape"},
        {"ty": 4, "ks": "nope", "shapes": ["nope", {"ty": "rc", "p": _static([0, 0]), "s": _static([1, 1])}]},
    ]
    anim = parse_lottie(_animation(layers=layers))
    assert len(anim.layers) == 1
    layer = anim.layers[0]
    assert layer.transform == {}
    assert len(layer.shapes) == 1
    # Missing ip/op fall back to the animation range.
    assert (layer.in_frame, layer.out_frame) == (0, 60)


def test_parse_lottie_records_source_index_and_parent() -> None:
    anim = parse_lottie(_animation(layers=[_layer(99), _layer(3, parent=0), _layer(4, parent="nope")]))
    # Skipped layers keep their slot, so parent indices still point at the source order.
    assert [layer.index for layer in anim.layers] == [1, 2]
    assert [layer.parent for layer in anim.layers] == [0, None]


# -- keyframed ------------------------------------------------------------


def test_keyframed_accepts_plain_numbers_and_static_properties() -> None:
    assert keyframed(7, 0) == 7.0
    assert keyframed({"a": 0, "k": 12}, 99) == 12.0
    assert keyframed({"a": 0, "k": [5, 9]}, 0) == 5.0


def test_keyframed_interpolates_linearly_between_keyframes() -> None:
    value = {"a": 1, "k": [{"t": 0, "s": [0], "e": [100]}, {"t": 10, "s": [100]}]}
    assert [keyframed(value, frame) for frame in (0, 5, 10)] == [0.0, 50.0, 100.0]


def test_keyframed_uses_the_next_start_when_no_end_value() -> None:
    value = {"a": 1, "k": [{"t": 0, "s": [0]}, {"t": 4, "s": [8]}]}
    assert keyframed(value, 2) == 4.0


def test_keyframed_clamps_outside_the_keyframe_range() -> None:
    value = {"a": 1, "k": [{"t": 5, "s": [10], "e": [20]}, {"t": 10, "s": [20]}]}
    assert keyframed(value, 0) == 10.0
    assert keyframed(value, 99) == 20.0


def test_keyframed_honours_hold_keyframes() -> None:
    value = {"a": 1, "k": [{"t": 0, "s": [0], "e": [100], "h": 1}, {"t": 10, "s": [100]}]}
    assert keyframed(value, 5) == 0.0
    assert keyframed(value, 10) == 100.0


@pytest.mark.parametrize(
    ("value", "frame"),
    [
        ("text", 0),
        ({"k": "nope"}, 0),
        ({"k": []}, 0),
        ({"a": 1, "k": [{"t": 0}]}, 0),
        ({"a": 1, "k": [{"t": 0, "s": [0]}, {"t": 10}]}, 5),
    ],
)
def test_keyframed_rejects_malformed_properties(value: Any, frame: int) -> None:
    with pytest.raises(ValueError):
        keyframed(value, frame)


# -- layer_transform ------------------------------------------------------


def test_layer_transform_reads_every_transform_key() -> None:
    layer = LottieLayer(
        name="l",
        kind=4,
        in_frame=0,
        out_frame=10,
        transform={
            "p": _static([20, 30]),
            "s": _static([200, 50]),
            "r": _static(45),
            "o": _static(80),
            "a": _static([5, 6]),
        },
        shapes=[],
    )
    assert layer_transform(layer, 0) == {
        "x": 20.0,
        "y": 30.0,
        "scale_x": 200.0,
        "scale_y": 50.0,
        "rotation": 45.0,
        "opacity": 80.0,
        "anchor_x": 5.0,
        "anchor_y": 6.0,
    }


def test_layer_transform_defaults_and_samples_keyframes() -> None:
    position = {"a": 1, "k": [{"t": 0, "s": [0, 0], "e": [10, 20]}, {"t": 10, "s": [10, 20]}]}
    layer = LottieLayer(name="l", kind=3, in_frame=0, out_frame=10, transform={"p": position}, shapes=[])
    transform = layer_transform(layer, 5)
    assert (transform["x"], transform["y"]) == (5.0, 10.0)
    assert transform["scale_x"] == transform["scale_y"] == 100.0
    assert transform["rotation"] == 0.0
    assert transform["opacity"] == 100.0


# -- render_frame ---------------------------------------------------------


def test_render_frame_returns_an_svg_root_of_the_animation_size() -> None:
    node = _render(_animation())
    assert node.tag == "svg"
    assert node.attrs["width"] == "100"
    assert node.attrs["height"] == "80"
    assert node.attrs["viewBox"] == "0 0 100 80"


def test_render_frame_only_draws_visible_layers() -> None:
    data = _animation(layers=[_layer(4, nm="early", ip=0, op=10), _layer(4, nm="late", ip=10, op=20)])
    assert len(_render(data, 5).children) == 1
    assert len(_render(data, 10).children) == 1
    assert _render(data, 20).children == []


def test_render_frame_converts_ellipse_rect_and_path_shapes() -> None:
    path_value = {"a": 0, "k": {"i": [[0, 0]] * 3, "o": [[0, 0]] * 3, "v": [[0, 0], [10, 0], [10, 10]], "c": True}}
    data = _animation(
        layers=[
            _shape_layer(
                {"ty": "el", "p": _static([10, 20]), "s": _static([4, 4])},
                {"ty": "rc", "p": _static([30, 40]), "s": _static([10, 6]), "r": _static(2)},
                {"ty": "sh", "ks": path_value},
                {"ty": "zzz"},
                {"ty": "fl", "c": _static([1, 0.5, 0, 1])},
            )
        ]
    )
    children = _render(data).children[0].children
    assert [child.tag for child in children] == ["circle", "rect", "path"]
    assert children[0].attrs == {"cx": "10.0", "cy": "20.0", "r": "2.0", "fill": "#ff8000"}
    assert children[1].attrs["x"] == "25.0"
    assert children[1].attrs["width"] == "10.0"
    assert children[1].attrs["rx"] == "2.0"
    assert children[2].attrs["d"] == "M 0 0 C 0 0 10 0 10 0 C 10 0 10 10 10 10 C 10 10 0 0 0 0 Z"
    assert children[2].attrs["fill"] == "#ff8000"


def test_render_frame_handles_ellipses_open_paths_and_default_fill() -> None:
    data = _animation(
        layers=[
            _shape_layer(
                {"ty": "el", "p": _static([5, 6]), "s": _static([4, 2])},
                {"ty": "sh", "ks": _static({"i": [], "o": [], "v": [[0, 0], [4, 4]], "c": False})},
                {"ty": "rc", "p": _static([1, 1]), "s": _static([2, 2])},
            )
        ]
    )
    ellipse, path_node, rectangle = _render(data).children[0].children
    assert ellipse.tag == "ellipse"
    assert ellipse.attrs == {"cx": "5.0", "cy": "6.0", "rx": "2.0", "ry": "1.0", "fill": "none"}
    assert path_node.attrs["d"] == "M 0 0 C 0 0 4 4 4 4"
    assert "rx" not in rectangle.attrs


def test_render_frame_skips_empty_path_data() -> None:
    data = _animation(layers=[_shape_layer({"ty": "sh", "ks": _static({"v": [], "c": True})})])
    assert _render(data).children[0].children[0].attrs["d"] == ""


def test_render_frame_skips_invalid_path_data() -> None:
    data = _animation(layers=[_shape_layer({"ty": "sh", "ks": "nope"})])
    assert _render(data).children[0].children == []


def test_path_uses_the_covering_keyframe_without_morphing() -> None:
    first = {"i": [], "o": [], "v": [[0, 0], [1, 1]], "c": False}
    second = {"i": [], "o": [], "v": [[0, 0], [2, 2]], "c": False}
    ks = {"a": 1, "k": [{"t": 2, "s": [first]}, {"t": 10, "s": [second]}]}
    data = _animation(layers=[_shape_layer({"ty": "sh", "ks": ks})])
    assert _render(data, 0).children[0].children[0].attrs["d"] == "M 0 0 C 0 0 1 1 1 1"
    assert _render(data, 5).children[0].children[0].attrs["d"] == "M 0 0 C 0 0 1 1 1 1"
    assert _render(data, 10).children[0].children[0].attrs["d"] == "M 0 0 C 0 0 2 2 2 2"


def test_render_frame_draws_solids_as_rectangles() -> None:
    data = _animation(layers=[_layer(1, sw=32, sh=16, sc="#123456")])
    solid = _render(data).children[0].children[0]
    assert solid.tag == "rect"
    assert solid.attrs == {"x": "0", "y": "0", "width": "32.0", "height": "16.0", "fill": "#123456"}


def test_render_frame_applies_layer_transform_and_opacity() -> None:
    data = _animation(
        layers=[
            _layer(
                4,
                ks={
                    "p": _static([10, 20]),
                    "s": _static([200, 100]),
                    "r": _static(90),
                    "o": _static(50),
                    "a": _static([1, 2]),
                },
                shapes=[{"ty": "rc", "p": _static([0, 0]), "s": _static([4, 2])}],
            )
        ]
    )
    node = _render(data).children[0]
    assert node.attrs["transform"] == "translate(10 20) rotate(90) scale(2 1) translate(-1 -2)"
    assert node.attrs["opacity"] == "0.5"


def test_render_frame_paints_later_layers_below_earlier_ones() -> None:
    red = _shape_layer(
        {"ty": "rc", "p": _static([0, 0]), "s": _static([1, 1])}, {"ty": "fl", "c": _static([1, 0, 0, 1])}
    )
    blue = _shape_layer(
        {"ty": "rc", "p": _static([0, 0]), "s": _static([1, 1])}, {"ty": "fl", "c": _static([0, 0, 1, 1])}
    )
    groups = _render(_animation(layers=[red, blue])).children
    assert [item.children[0].attrs["fill"] for item in groups] == ["#0000ff", "#ff0000"]


def test_render_frame_samples_animated_shape_values() -> None:
    position = {"a": 1, "k": [{"t": 0, "s": [0, 0], "e": [10, 10]}, {"t": 10, "s": [10, 10]}]}
    data = _animation(
        layers=[
            _shape_layer(
                {"ty": "el", "p": position, "s": _static([2, 2])},
                {"ty": "fl", "c": _static([0, 0, 0, 1])},
            )
        ]
    )
    ellipse = _render(data, 5).children[0].children[0]
    assert (ellipse.attrs["cx"], ellipse.attrs["cy"]) == ("5.0", "5.0")


def test_render_frame_draws_star_shapes() -> None:
    star = {"ty": "sr", "p": _static([50, 40]), "pt": _static(5), "or": _static(10), "ir": _static(5), "r": _static(0)}
    data = _animation(layers=[_shape_layer(star, {"ty": "fl", "c": _static([0, 0, 0, 1])})])
    node = _render(data).children[0].children[0]
    assert node.tag == "path"
    assert node.attrs["fill"] == "#000000"
    assert node.attrs["d"].startswith("M 50 30 L ")  # first outer vertex above the centre
    assert node.attrs["d"].count("L") == 9  # 5 points -> 10 alternating vertices
    assert node.attrs["d"].endswith("Z")


def test_render_frame_draws_polystar_polygons_and_stars() -> None:
    polygon = {
        "ty": "sy",
        "sy": _static(2),
        "p": _static([50, 40]),
        "pt": _static(4),
        "or": _static(10),
        "r": _static(0),
    }
    star = {
        "ty": "sy",
        "sy": _static(1),
        "p": _static([50, 40]),
        "pt": _static(4),
        "or": _static(10),
        "ir": _static(4),
        "r": _static(0),
    }
    polygon_node, star_node = _render(_animation(layers=[_shape_layer(polygon, star)])).children[0].children
    assert polygon_node.attrs["d"] == "M 50 30 L 60 40 L 50 50 L 40 40 Z"
    assert star_node.attrs["d"].count("L") == 7  # 4 points -> 8 alternating vertices


def test_render_frame_samples_rectangle_radius() -> None:
    radius = {"a": 1, "k": [{"t": 0, "s": [0], "e": [4]}, {"t": 10, "s": [4]}]}
    data = _animation(layers=[_shape_layer({"ty": "rc", "p": _static([0, 0]), "s": _static([10, 10]), "r": radius})])
    assert _render(data, 5).children[0].children[0].attrs["rx"] == "2.0"


def test_gradient_fill_uses_its_first_colour_stop() -> None:
    gradient = {"ty": "gf", "t": 1, "g": {"p": 2, "k": _static([0, 1, 0, 0, 1, 0, 0, 1])}}
    data = _animation(layers=[_shape_layer({"ty": "rc", "p": _static([0, 0]), "s": _static([2, 2])}, gradient)])
    assert _render(data).children[0].children[0].attrs["fill"] == "#ff0000"


def test_stroke_item_outlines_shapes() -> None:
    path_value = _static({"i": [], "o": [], "v": [[0, 0], [4, 4]], "c": False})
    data = _animation(
        layers=[
            _shape_layer(
                {"ty": "rc", "p": _static([0, 0]), "s": _static([2, 2])},
                {"ty": "sh", "ks": path_value},
                {"ty": "st", "c": _static([0, 0, 1, 1]), "w": _static(3)},
            )
        ]
    )
    rectangle, path_node = _render(data).children[0].children
    assert (rectangle.attrs["stroke"], rectangle.attrs["stroke-width"]) == ("#0000ff", "3")
    # A stroke replaces the path's default "none" outline.
    assert (path_node.attrs["stroke"], path_node.attrs["stroke-width"]) == ("#0000ff", "3")


def test_group_transform_wraps_and_transforms_children() -> None:
    transform = {
        "ty": "tr",
        "p": _static([10, 20]),
        "s": _static([50, 50]),
        "r": _static(45),
        "o": _static(50),
        "a": _static([1, 1]),
    }
    data = _animation(layers=[_shape_layer({"ty": "rc", "p": _static([0, 0]), "s": _static([2, 2])}, transform)])
    outer = _render(data).children[0]
    assert len(outer.children) == 1
    group_node = outer.children[0]
    assert group_node.tag == "g"
    assert group_node.attrs["transform"] == "translate(10 20) rotate(45) scale(0.5 0.5) translate(-1 -1)"
    assert group_node.attrs["opacity"] == "0.5"
    assert [child.tag for child in group_node.children] == ["rect"]


def test_group_transform_malformed_is_ignored() -> None:
    data = _animation(
        layers=[_shape_layer({"ty": "rc", "p": _static([0, 0]), "s": _static([2, 2])}, {"ty": "tr", "p": "nope"})]
    )
    assert [child.tag for child in _render(data).children[0].children] == ["rect"]


def test_render_frame_composes_parent_transforms() -> None:
    parent = _layer(3, ks={"p": _static([10, 20]), "s": _static([200, 200]), "r": _static(90)})
    child = _shape_layer(
        {"ty": "rc", "p": _static([0, 0]), "s": _static([2, 2])},
        parent=0,
        ks={"p": _static([5, 0])},
    )
    children = _render(_animation(layers=[parent, child])).children
    # Parent rotate(90) scale(2) then the child's own translate(5, 0): (5, 0) -> (10, 30).
    assert children[0].attrs["transform"] == "matrix(0 2 -2 0 10 30)"
    assert children[1].attrs["transform"] == "translate(10 20) rotate(90) scale(2 2) translate(0 0)"


def test_missing_parent_is_ignored() -> None:
    child = _shape_layer({"ty": "rc", "p": _static([0, 0]), "s": _static([2, 2])}, parent=99, ks={"p": _static([5, 0])})
    node = _render(_animation(layers=[child])).children[0]
    assert node.attrs["transform"] == "translate(5 0) rotate(0) scale(1 1) translate(0 0)"


def test_parent_cycles_terminate() -> None:
    first = _layer(3, parent=1)
    second = _layer(3, parent=0)
    transforms = [child.attrs["transform"] for child in _render(_animation(layers=[first, second])).children]
    assert all(value.startswith("matrix(") for value in transforms)


def test_trim_path_is_ignored_on_strokes() -> None:
    data = _animation(
        layers=[
            _shape_layer(
                {"ty": "sh", "ks": _static({"i": [], "o": [], "v": [[0, 0], [10, 0]], "c": False})},
                {"ty": "tm", "s": _static(0), "e": _static(50), "o": _static(0), "m": 1},
                {"ty": "st", "c": _static([0, 0, 0, 1]), "w": _static(2)},
            )
        ]
    )
    node = _render(data).children[0].children[0]
    # Trim paths are a documented no-op: the stroke is drawn whole.
    assert node.attrs["d"] == "M 0 0 C 0 0 10 0 10 0"
    assert node.attrs["stroke"] == "#000000"


def test_render_frame_skips_malformed_shapes() -> None:
    data = _animation(
        layers=[
            _shape_layer(
                {"ty": "sh", "ks": "nope"},
                {"ty": "sr", "p": _static([0, 0]), "pt": "many", "or": _static(5)},
                {"ty": "gf", "g": {"k": []}},
                {"ty": "gf", "g": "nope"},
                {"ty": "fl", "c": "nope"},
                {"ty": "st", "c": "nope"},
                {"ty": "gr", "it": "nope"},
                {"ty": "el", "p": "nope", "s": _static([2, 2])},
                {"ty": "el", "p": _static([1, 1]), "s": _static([2, 2])},
            )
        ]
    )
    children = _render(data).children[0].children
    assert [child.tag for child in children] == ["circle"]
    assert children[0].attrs["fill"] == "none"  # the unreadable gradient is skipped too


# -- duration_s -----------------------------------------------------------


def test_duration_in_seconds() -> None:
    assert duration_s(parse_lottie(_animation(fr=25, ip=10, op=60))) == 2.0
