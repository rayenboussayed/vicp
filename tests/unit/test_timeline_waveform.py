"""Waveform overlays on the editor timeline: track mapping, master merge and SVG rows."""

from __future__ import annotations

from xml.etree import ElementTree

import pytest

from vicp.core.schemas import AudioTrack, Timeline
from vicp.core.timeline_waveform import (
    TrackWaveform,
    build_timeline_waveforms,
    from_audio_samples,
    merge,
    to_dict,
    to_svg_strip,
)
from vicp.core.waveform import from_samples

SVG_NS = "{http://www.w3.org/2000/svg}"


def _timeline(*tracks: AudioTrack) -> Timeline:
    """A minimal one-and-a-half-second timeline carrying ``tracks``."""
    return Timeline(duration_f=90, audio=list(tracks))


def test_from_audio_samples() -> None:
    samples = [0.5, -0.5, 1.0, -1.0]
    w = from_audio_samples(samples, "voice", "voice.wav", 12, buckets=2)
    assert w == TrackWaveform("voice", "voice.wav", 12, from_samples(samples, buckets=2))
    assert w.peaks.buckets == 2
    assert w.peaks.max_values == pytest.approx([0.5, 1.0])
    assert w.peaks.min_values == pytest.approx([-0.5, -1.0])


def test_from_audio_samples_scales_int16() -> None:
    w = from_audio_samples([0, 16384, -32768], "t", "a.wav", 0, buckets=3)
    assert w.peaks.max_values == pytest.approx([0.0, 0.5, -1.0])


def test_from_audio_samples_rejects_zero_buckets() -> None:
    with pytest.raises(ValueError, match="buckets"):
        from_audio_samples([0.1], "t", "a.wav", 0, buckets=0)


def test_build_timeline_waveforms_maps_tracks_and_skips_unknown_assets() -> None:
    tl = _timeline(
        AudioTrack(asset="voice.wav", start_f=10, role="voice"),
        AudioTrack(asset="missing.wav", start_f=20),
        AudioTrack(asset="music.wav", start_f=30, role="music"),
    )
    waveforms = build_timeline_waveforms(tl, {"voice.wav": [0.5, 0.5], "music.wav": [0.25, -0.25]}, buckets=2)
    assert [w.track_id for w in waveforms] == ["audio-0", "audio-2"]
    assert [w.asset for w in waveforms] == ["voice.wav", "music.wav"]
    assert [w.start_f for w in waveforms] == [10, 30]
    assert waveforms[0].peaks.max_values == pytest.approx([0.5, 0.5])
    assert waveforms[1].peaks.min_values == pytest.approx([0.25, -0.25])


def test_build_timeline_waveforms_without_tracks() -> None:
    assert build_timeline_waveforms(_timeline(), {}) == []


def test_merge_takes_the_max_abs_envelope() -> None:
    a = from_audio_samples([0.5, -1.0, 0.25], "a", "a.wav", 0, buckets=3)
    b = from_audio_samples([-0.75, 0.25], "b", "b.wav", 5, buckets=2)
    merged = merge([a, b])
    assert merged == pytest.approx([0.75, 1.0, 0.25])
    assert len(merged) == max(len(a.peaks.max_values), len(b.peaks.max_values))


def test_merge_empty() -> None:
    assert merge([]) == []


def test_to_dict() -> None:
    w = from_audio_samples([0.5, -0.5], "voice", "voice.wav", 3, buckets=2)
    data = to_dict(w)
    assert data == {
        "track_id": "voice",
        "asset": "voice.wav",
        "start_f": 3,
        "peaks": {"min_values": [0.5, -0.5], "max_values": [0.5, -0.5], "buckets": 2, "duration_s": 0.0},
    }
    peaks = data["peaks"]
    assert isinstance(peaks, dict)
    assert peaks["max_values"] is not w.peaks.max_values


def test_to_svg_strip_draws_one_rect_per_bucket_per_row() -> None:
    a = from_audio_samples([0.5, -0.5, 1.0], "a", "a.wav", 0, buckets=3)
    b = from_audio_samples([0.25, -0.25], "b", "b.wav", 0, buckets=2)
    markup = to_svg_strip([a, b], width=200, height=60)
    root = ElementTree.fromstring(markup)
    assert root.tag == f"{SVG_NS}svg"
    assert root.attrib["viewBox"] == "0 0 200 60"
    rects = root.findall(f"{SVG_NS}rect")
    assert len(rects) == 5
    colours = [r.attrib["fill"] for r in rects]
    assert colours[:3] == [colours[0]] * 3
    assert colours[3:] == [colours[3]] * 2
    assert colours[0] != colours[3]
    # rows are stacked: row 0 stays in the upper half, row 1 in the lower half
    assert all(float(r.attrib["y"]) <= 30 for r in rects[:3])
    assert all(float(r.attrib["y"]) >= 30 for r in rects[3:])
    assert markup == to_svg_strip([a, b], width=200, height=60)


def test_to_svg_strip_empty() -> None:
    root = ElementTree.fromstring(to_svg_strip([]))
    assert root.findall(f"{SVG_NS}rect") == []
