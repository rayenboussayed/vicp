"""The media-fragment out point: parsed, carried by the models, applied to durations."""

from __future__ import annotations

import pytest

from vicp.core.duration import clamp_duration, fragment_span
from vicp.core.film import parse_film, parse_fragment
from vicp.core.interchange import to_edl
from vicp.core.schemas import Layer, Timeline, VideoSource


def test_parse_fragment_fills_in_and_out() -> None:
    base, frag = parse_fragment("assets/a.mp4#t=2.5,7&track=2")
    assert base == "assets/a.mp4"
    assert (frag.start, frag.end, frag.track) == (2.5, 7.0, 2)
    assert frag.duration() == 4.5


def test_parse_fragment_start_only() -> None:
    _, frag = parse_fragment("assets/a.mp4#t=3")
    assert frag.start == 3.0
    assert frag.end is None
    assert frag.duration() is None


def test_parse_film_carries_the_out_point_into_the_clip_duration() -> None:
    html = '<section><video id="v" src="a.mp4#t=1,3" speed="2"></video></section>'
    clip = parse_film(html).tracks[0].clips[0]
    assert (clip.fragment.start, clip.fragment.end) == (1.0, 3.0)
    assert clip.duration_on_film() == 1.0  # (3 - 1) / 2


def test_inverted_fragment_is_rejected() -> None:
    _, frag = parse_fragment("a.mp4#t=5,2")
    with pytest.raises(ValueError, match="must be after its start"):
        frag.duration()
    with pytest.raises(ValueError, match="must be after its start"):
        VideoSource(asset="a.mp4", start_s=5.0, end_s=2.0).clamped_duration(10.0)


def test_video_source_round_trip() -> None:
    source = VideoSource(asset="a.mp4", start_s=1.5, end_s=4.0, speed=2.0)
    data = source.model_dump()
    assert data["end_s"] == 4.0
    assert VideoSource.model_validate(data) == source
    assert VideoSource(asset="a.mp4").end_s is None


@pytest.mark.parametrize(
    ("start", "end", "duration", "expected"),
    [
        (0.0, None, 10.0, 10.0),
        (0.0, 0.5, 10.0, 0.5),
        (2.0, 5.0, 10.0, 3.0),
        (2.0, 5.0, 1.5, 1.5),
    ],
)
def test_duration_is_clamped_to_the_out_point(
    start: float, end: float | None, duration: float, expected: float
) -> None:
    assert clamp_duration(start, end, duration) == expected
    assert VideoSource(asset="a.mp4", start_s=start, end_s=end).clamped_duration(duration) == expected


def test_fragment_span_rejects_an_inverted_range() -> None:
    assert fragment_span(1.0, 4.0) == 3.0
    with pytest.raises(ValueError, match="must be after"):
        fragment_span(4.0, 1.0)


def test_edl_source_out_is_capped_by_the_out_point() -> None:
    timeline = Timeline(
        duration_f=60,
        layers=[Layer(id="v", start_f=0, end_f=60, source=VideoSource(asset="a.mp4", start_s=1.0, end_s=2.0))],
    )
    event = next(line for line in to_edl(timeline).splitlines() if line[:3].isdigit())
    assert event.endswith("00:00:01:00 00:00:02:00 00:00:00:00 00:00:02:00")
