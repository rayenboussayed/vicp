"""Playback is a thin view over the timeline schema: no playback field may exist twice."""

from __future__ import annotations

from dataclasses import fields

import pytest

from vicp.core.playback import ClipTransform
from vicp.core.schemas import VideoSource


def _source(**overrides: object) -> VideoSource:
    """A valid video source with the test's overrides applied."""
    values: dict[str, object] = {"asset": "clip.mp4"}
    values.update(overrides)
    return VideoSource.model_validate(values)


def test_from_source_to_source_round_trip() -> None:
    source = _source(start_s=1.0, end_s=5.0, speed=2.5, reverse=True, loop=True, audio=False, volume_db=-3.0)
    view = ClipTransform.from_source(source)
    assert view.to_source() == source
    assert view.speed == 2.5
    assert view.reverse is True


def test_to_source_returns_an_independent_copy() -> None:
    view = ClipTransform.from_source(_source(volume_db=-3.0))
    restored = view.to_source()
    assert restored is not view.source
    restored.volume_db = 0.0
    assert view.source.volume_db == -3.0


@pytest.mark.parametrize(
    ("speed", "reverse", "expected"),
    [
        (1.0, False, "atempo=1"),
        (2.0, False, "atempo=2"),
        (8.0, False, "atempo=2,atempo=2,atempo=2"),
        (0.25, False, "atempo=0.5,atempo=0.5"),
        (2.0, True, "areverse,atempo=2"),
    ],
)
def test_ffmpeg_atempo_chains_extremes_and_reverses(speed: float, reverse: bool, expected: str) -> None:
    view = ClipTransform.from_source(_source(speed=speed, reverse=reverse))
    assert view.ffmpeg_atempo() == expected


def test_to_dict_serializes_the_source() -> None:
    source = _source(speed=2.0, reverse=True)
    assert ClipTransform.from_source(source).to_dict() == source.model_dump()


def test_no_playback_field_exists_twice() -> None:
    stored = [f.name for f in fields(ClipTransform)]
    assert stored == ["source"]
    assert set(stored).isdisjoint(VideoSource.model_fields)
    assert isinstance(ClipTransform.speed, property)
    assert isinstance(ClipTransform.reverse, property)
