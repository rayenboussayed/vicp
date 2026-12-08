"""Tests for the duration kinds."""

from __future__ import annotations

import pytest

from vicp.core.duration import (
    Duration,
    add,
    auto,
    frames,
    from_audio,
    from_dict,
    from_video,
    resolve,
    seconds,
    sub,
    to_dict,
    to_frames,
)


def test_seconds_constructor() -> None:
    d = seconds(2.5)
    assert d.kind == "seconds"
    assert d.value == pytest.approx(2.5)


def test_frames_constructor_converts_to_seconds() -> None:
    d = frames(60, 30)
    assert d.kind == "frames"
    assert d.value == pytest.approx(2.0)


@pytest.mark.parametrize("bad_fps", [0.0, -30.0])
def test_frames_constructor_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        frames(30, bad_fps)


def test_media_constructors() -> None:
    audio = from_audio(12.5)
    assert audio.kind == "from_audio"
    assert audio.value == pytest.approx(12.5)

    video = from_video(8.0)
    assert video.kind == "from_video"
    assert video.value == pytest.approx(8.0)

    inferred = auto()
    assert inferred.kind == "auto"
    assert inferred.value == 0.0


def test_resolve_seconds_ignores_context() -> None:
    assert resolve(seconds(1.5), fps=30) == pytest.approx(1.5)
    assert resolve(seconds(1.5), fps=24, audio_s=9.0, video_s=9.0, scene_total_s=9.0) == pytest.approx(1.5)


def test_resolve_frames_uses_fps_baked_at_construction() -> None:
    # frames(45, 30) is 1.5 s no matter which timeline fps it is resolved at.
    assert resolve(frames(45, 30), fps=60) == pytest.approx(1.5)


def test_resolve_from_audio_uses_stored_length() -> None:
    assert resolve(from_audio(4.0), fps=30) == pytest.approx(4.0)


def test_resolve_from_audio_context_overrides_stored_length() -> None:
    assert resolve(from_audio(4.0), fps=30, audio_s=5.5) == pytest.approx(5.5)


def test_resolve_from_video_stored_and_context() -> None:
    assert resolve(from_video(2.0), fps=30) == pytest.approx(2.0)
    assert resolve(from_video(2.0), fps=30, video_s=3.25) == pytest.approx(3.25)


def test_resolve_auto_uses_scene_total() -> None:
    assert resolve(auto(), fps=30, scene_total_s=12.0) == pytest.approx(12.0)


def test_resolve_auto_without_scenes_raises() -> None:
    with pytest.raises(ValueError, match="scene_total_s"):
        resolve(auto(), fps=30)


@pytest.mark.parametrize("d", [from_audio(0.0), from_video(0.0), from_audio(-2.0), from_video(-2.0)])
def test_resolve_media_without_length_raises(d: Duration) -> None:
    with pytest.raises(ValueError, match="positive"):
        resolve(d, fps=30)


@pytest.mark.parametrize("bad_fps", [0.0, -1.0])
def test_resolve_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        resolve(seconds(1.0), fps=bad_fps)


def test_resolve_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="unknown duration kind"):
        resolve(Duration(kind="weeks", value=1.0), fps=30)


def test_add_same_kind_keeps_kind() -> None:
    total = add(frames(30, 30), frames(15, 30))
    assert total.kind == "frames"
    assert total.value == pytest.approx(1.5)


def test_add_seconds() -> None:
    total = add(seconds(1.0), seconds(2.5))
    assert total.kind == "seconds"
    assert total.value == pytest.approx(3.5)


def test_add_mixed_kinds_becomes_seconds() -> None:
    total = add(frames(30, 30), seconds(0.5))
    assert total.kind == "seconds"
    assert total.value == pytest.approx(1.5)


def test_sub_same_kind_keeps_kind() -> None:
    diff = sub(from_audio(5.0), from_audio(2.0))
    assert diff.kind == "from_audio"
    assert diff.value == pytest.approx(3.0)


def test_sub_mixed_kinds_becomes_seconds() -> None:
    diff = sub(seconds(2.0), frames(30, 30))
    assert diff.kind == "seconds"
    assert diff.value == pytest.approx(1.0)


def test_to_frames_seconds() -> None:
    assert to_frames(seconds(1.0), 30) == 30
    assert to_frames(seconds(0.5), 24) == 12


def test_to_frames_rounds_to_nearest() -> None:
    assert to_frames(seconds(1.0 / 3), 30) == 10


def test_to_frames_frames_kind() -> None:
    assert to_frames(frames(7, 30), 30) == 7
    # 30 frames at 30 fps is one second, i.e. 60 frames on a 60 fps timeline.
    assert to_frames(frames(30, 30), 60) == 60


def test_to_frames_media_uses_stored_length() -> None:
    assert to_frames(from_audio(1.5), 30) == 45


def test_to_frames_auto_without_scenes_raises() -> None:
    with pytest.raises(ValueError, match="scene_total_s"):
        to_frames(auto(), 30)


@pytest.mark.parametrize("bad_fps", [0.0, -24.0])
def test_to_frames_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        to_frames(seconds(1.0), bad_fps)


@pytest.mark.parametrize("d", [seconds(1.25), frames(45, 30), from_audio(9.0), from_video(3.5), auto()])
def test_dict_round_trip(d: Duration) -> None:
    data = to_dict(d)
    assert data == {"kind": d.kind, "value": d.value}
    assert from_dict(data) == d


def test_from_dict_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown duration kind"):
        from_dict({"kind": "weeks", "value": 1.0})


@pytest.mark.parametrize("value", ["1.0", None, True, [1.0]])
def test_from_dict_rejects_non_numeric_value(value: object) -> None:
    with pytest.raises(ValueError, match="number"):
        from_dict({"kind": "seconds", "value": value})


def test_from_dict_rejects_missing_value() -> None:
    with pytest.raises(ValueError, match="number"):
        from_dict({"kind": "seconds"})
