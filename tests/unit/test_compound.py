"""Tests for vicp.core.compound (nested films: flatten, map_time, validate, to_dict)."""

from __future__ import annotations

from vicp.core.compound import NestedLayer, flatten, map_time, to_dict, validate
from vicp.core.schemas import Layer, Timeline


def _layer(layer_id: str, start_f: int, end_f: int, **update: object) -> Layer:
    data: dict[str, object] = {
        "id": layer_id,
        "start_f": start_f,
        "end_f": end_f,
        "source": {"kind": "color", "color": "#000000"},
        **update,
    }
    return Layer.model_validate(data)


def _timeline(duration_f: int, *layers: Layer) -> Timeline:
    return Timeline(duration_f=duration_f, layers=list(layers))


def test_flatten_offsets_by_at_f() -> None:
    outer = _timeline(100, _layer("bg", 0, 100))
    inner = _timeline(20, _layer("title", 2, 6))
    flat = flatten(outer, [NestedLayer("intro", inner, at_f=10, duration_f=None)])
    assert [layer.id for layer in flat.layers] == ["bg", "intro/title"]
    assert (flat.layers[1].start_f, flat.layers[1].end_f) == (12, 16)


def test_flatten_trims_to_duration() -> None:
    outer = _timeline(100)
    inner = _timeline(20, _layer("a", 2, 6), _layer("late", 15, 18))
    flat = flatten(outer, [NestedLayer("intro", inner, at_f=10, duration_f=3)])
    # window 10..13: "a" is clamped to 12..13, "late" falls outside and is dropped
    assert [(layer.id, layer.start_f, layer.end_f) for layer in flat.layers] == [("intro/a", 12, 13)]


def test_flatten_clamps_to_outer_duration() -> None:
    outer = _timeline(15)
    inner = _timeline(20, _layer("a", 0, 10))
    flat = flatten(outer, [NestedLayer("c", inner, at_f=10, duration_f=None)])
    assert [(layer.start_f, layer.end_f) for layer in flat.layers] == [(10, 15)]


def test_flatten_speed_scales_layer_times() -> None:
    outer = _timeline(100)
    inner = _timeline(20, _layer("a", 4, 10))
    fast = flatten(outer, [NestedLayer("fast", inner, at_f=0, duration_f=None, speed=2.0)])
    slow = flatten(outer, [NestedLayer("slow", inner, at_f=0, duration_f=None, speed=0.5)])
    assert [(layer.start_f, layer.end_f) for layer in fast.layers] == [(2, 5)]
    assert [(layer.start_f, layer.end_f) for layer in slow.layers] == [(8, 20)]


def test_flatten_scales_keyframes_and_motion() -> None:
    outer = _timeline(100)
    inner = _timeline(20, _layer("a", 0, 10, keyframes=[{"f": 2}, {"f": 8}], enter={"type": "pop", "frames": 6}))
    flat = flatten(outer, [NestedLayer("c", inner, at_f=0, duration_f=None, speed=2.0)])
    layer = flat.layers[0]
    assert [keyframe.f for keyframe in layer.keyframes] == [1, 4]
    assert layer.enter is not None and layer.enter.frames == 3


def test_flatten_ignores_invalid_speed() -> None:
    outer = _timeline(100, _layer("bg", 0, 100))
    inner = _timeline(20, _layer("a", 0, 10))
    assert flatten(outer, [NestedLayer("c", inner, at_f=0, duration_f=None, speed=0.0)]).layers == outer.layers


def test_map_time_inside_and_outside() -> None:
    nest = NestedLayer("c", _timeline(30), at_f=10, duration_f=10, speed=2.0)
    assert map_time(nest, 9) is None
    assert map_time(nest, 10) == 0
    assert map_time(nest, 12) == 4
    assert map_time(nest, 19) == 18
    assert map_time(nest, 20) is None


def test_map_time_untrimmed_uses_inner_length_at_speed() -> None:
    nest = NestedLayer("c", _timeline(30), at_f=5, duration_f=None, speed=2.0)
    assert map_time(nest, 5) == 0
    assert map_time(nest, 19) == 28
    assert map_time(nest, 20) is None


def test_map_time_trim_past_inner_timeline_is_none() -> None:
    nest = NestedLayer("c", _timeline(5), at_f=0, duration_f=10)
    assert map_time(nest, 4) == 4
    assert map_time(nest, 5) is None


def test_map_time_invalid_speed_is_none() -> None:
    assert map_time(NestedLayer("c", _timeline(5), at_f=0, duration_f=None, speed=0.0), 0) is None


def test_validate_accepts_a_valid_nest() -> None:
    outer = _timeline(50)
    assert validate([NestedLayer("a", _timeline(10), at_f=0, duration_f=10)], outer) == []


def test_validate_reports_every_problem() -> None:
    outer = _timeline(50)
    errors = validate(
        [
            NestedLayer("a", _timeline(10), at_f=-1, duration_f=5),
            NestedLayer("a", _timeline(10), at_f=0, duration_f=5, speed=0.0),
            NestedLayer("b", _timeline(10), at_f=0, duration_f=5, speed=-1.0),
            NestedLayer("c", _timeline(100), at_f=45, duration_f=None),
            NestedLayer("d", _timeline(10), at_f=0, duration_f=0),
        ],
        outer,
    )
    assert any("duplicate outer id" in error for error in errors)
    assert any("negative frame" in error for error in errors)
    assert any("non-positive speed" in error for error in errors)
    assert any("outside the outer timeline" in error for error in errors)
    assert any("non-positive duration" in error for error in errors)


def test_validate_range_must_end_inside_outer() -> None:
    outer = _timeline(50)
    errors = validate([NestedLayer("a", _timeline(10), at_f=45, duration_f=10)], outer)
    assert len(errors) == 1
    assert "45..55" in errors[0]


def test_to_dict_serialises_timeline() -> None:
    nest = NestedLayer("nest", _timeline(10, _layer("a", 0, 5)), at_f=3, duration_f=6, speed=2.0)
    data = to_dict(nest)
    assert data["outer_id"] == "nest"
    assert data["at_f"] == 3
    assert data["duration_f"] == 6
    assert data["speed"] == 2.0
    inner = data["inner_timeline"]
    assert isinstance(inner, dict)
    assert inner["duration_f"] == 10
    assert inner["layers"][0]["id"] == "a"
