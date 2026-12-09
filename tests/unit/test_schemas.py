"""Timeline schema rules and the catalog."""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from vicp import catalog
from vicp.core.volume import VolumePoint, gain_at
from vicp.schemas import BlendMode, Timeline, Transform, VideoSource

LAYER = {"id": "a", "start_f": 0, "end_f": 5, "source": {"kind": "color", "color": "#000000"}}


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"width": 101}, "must be even"),
        ({"layers": [LAYER, LAYER]}, "unique"),
        ({"layers": [{**LAYER, "end_f": 0}]}, "greater than 0"),
        ({"layers": [{**LAYER, "start_f": 5}]}, "end_f must be greater than start_f"),
        ({"layers": [{**LAYER, "source": {"kind": "color", "color": "red"}}]}, "pattern"),
        ({"layers": [{**LAYER, "source": {"kind": "hologram"}}]}, "does not match any of the expected tags"),
    ],
)
def test_invalid_timelines_are_rejected(patch: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Timeline.model_validate({"duration_f": 10, **patch})


def test_keyframes_are_sorted_and_duration() -> None:
    tl = Timeline.model_validate(
        {"duration_f": 60, "fps": 30, "layers": [{**LAYER, "keyframes": [{"f": 4, "x": 1}, {"f": 1, "x": 0}]}]}
    )
    assert [k.f for k in tl.layers[0].keyframes] == [1, 4] and tl.duration_s == 2.0


def test_scenes_default_empty_and_valid() -> None:
    assert Timeline.model_validate({"duration_f": 100}).scenes == []
    tl = Timeline.model_validate(
        {
            "duration_f": 100,
            "scenes": [
                {"start_f": 0, "end_f": 40, "name": "intro"},
                {"start_f": 40, "end_f": 100},
            ],
        }
    )
    assert [(s.start_f, s.end_f, s.name) for s in tl.scenes] == [(0, 40, "intro"), (40, 100, "")]


@pytest.mark.parametrize(
    ("scenes", "message"),
    [
        ([{"start_f": 10, "end_f": 20}, {"start_f": 0, "end_f": 5}], "sorted"),
        ([{"start_f": 0, "end_f": 20}, {"start_f": 10, "end_f": 30}], "overlap"),
        ([{"start_f": -1, "end_f": 10}], "within"),
        ([{"start_f": 90, "end_f": 101}], "within"),
        ([{"start_f": 10, "end_f": 10}], "greater than start_f"),
    ],
)
def test_invalid_scenes_are_rejected(scenes: list[dict[str, object]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Timeline.model_validate({"duration_f": 100, "scenes": scenes})


def test_layer_enabled_and_volume_points() -> None:
    tl = Timeline.model_validate(
        {
            "duration_f": 10,
            "layers": [{**LAYER, "volume_points": [{"at_f": 0, "gain": 0.5}, {"at_f": 5, "gain": 1.5}]}],
        }
    )
    assert tl.layers[0].enabled is True
    assert [p.gain for p in tl.layers[0].volume_points] == [0.5, 1.5]
    assert tl.layers[0].volume_points[0].at_f == 0
    off = Timeline.model_validate({"duration_f": 10, "layers": [{**LAYER, "enabled": False}]})
    assert off.layers[0].enabled is False


@pytest.mark.parametrize("mode", get_args(BlendMode))
def test_layer_accepts_every_blend_mode(mode: str) -> None:
    layer = Timeline.model_validate({"duration_f": 10, "layers": [{**LAYER, "blend": mode}]}).layers[0]
    assert layer.blend == mode and layer.blend_mode == mode


def test_layer_blend_mode_alias_default_and_validation() -> None:
    aliased = Timeline.model_validate({"duration_f": 10, "layers": [{**LAYER, "blend_mode": "screen"}]})
    assert aliased.layers[0].blend == "screen"
    assert Timeline.model_validate({"duration_f": 10, "layers": [LAYER]}).layers[0].blend_mode == "normal"
    with pytest.raises(ValidationError, match="literal"):
        Timeline.model_validate({"duration_f": 10, "layers": [{**LAYER, "blend": "hologram"}]})


@pytest.mark.parametrize(
    ("points", "message"),
    [
        ([{"at_f": 5, "gain": 1}, {"at_f": 0, "gain": 1}], "sorted"),
        ([{"at_f": 0, "gain": 1}, {"at_f": 0, "gain": 2}], "sorted"),
        ([{"at_f": 0, "gain": -1}], "greater than or equal to 0"),
        ([{"at_f": -1, "gain": 1}], "greater than or equal to 0"),
    ],
)
def test_invalid_volume_points_are_rejected(points: list[dict[str, float]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Timeline.model_validate({"duration_f": 10, "layers": [{**LAYER, "volume_points": points}]})


def test_gain_at_interpolates_clamps_and_defaults() -> None:
    assert gain_at([], 3) == 1.0
    points = [VolumePoint(at_f=10, gain=0.5), VolumePoint(at_f=20, gain=1.5)]
    assert gain_at(points, 0) == 0.5  # held before the first point
    assert gain_at(points, 15) == 1.0
    assert gain_at(points, 20) == 1.5
    assert gain_at(points, 99) == 1.5  # held after the last point
    assert gain_at([VolumePoint(at_f=4, gain=0.25)], 9) == 0.25


@pytest.mark.parametrize(("speed", "valid"), [(0.09, False), (0.1, True), (100.0, True), (100.1, False)])
def test_video_source_speed_bounds(speed: float, valid: bool) -> None:
    if valid:
        assert VideoSource(asset="a.mp4", speed=speed).speed == speed
    else:
        with pytest.raises(ValidationError, match="speed"):
            VideoSource(asset="a.mp4", speed=speed)


def test_transform_3d_fields_default_to_flat() -> None:
    tr = Transform()
    assert (tr.rotation_x, tr.rotation_y, tr.z) == (0.0, 0.0, 0.0)
    tilted = Transform(rotation_x=12.5, rotation_y=-30.0, z=120.0)
    assert (tilted.rotation_x, tilted.rotation_y, tilted.z) == (12.5, -30.0, 120.0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("name", ["rotation_x", "rotation_y", "z"])
def test_transform_3d_fields_must_be_finite(name: str, value: float) -> None:
    with pytest.raises(ValidationError):
        Transform(**{name: value})


def test_catalog_sections_and_checks() -> None:
    everything = catalog.catalog()
    assert set(everything) == {
        "effects",
        "audio_effects",
        "sfx",
        "transitions",
        "motions",
        "idles",
        "eases",
        "sources",
        "function_kinds",
        "style",
    }
    assert catalog.catalog("eases") == {"eases": everything["eases"]}
    tl = Timeline.model_validate(
        {
            "duration_f": 10,
            "audio": [{"asset": "a.wav", "effects": [{"name": "gain"}]}],
            "layers": [{**LAYER, "effects": [{"name": "blur"}]}],
        }
    )
    catalog.check_timeline(tl)
    bad = Timeline.model_validate({"duration_f": 10, "audio": [{"asset": "a.wav", "effects": [{"name": "nope"}]}]})
    with pytest.raises(ValueError, match="unknown audio effect"):
        catalog.check_timeline(bad)
    assert catalog.asset_refs(tl) == {"a.wav"} and catalog.font_refs(tl) == set()
