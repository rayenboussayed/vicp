"""NLE export (OpenTimelineIO / FCP7 XML) tests.

The module itself must import without the ``nle`` extra installed (the import
at the top of this file proves it in the default CI install); the conversion
tests skip themselves when OpenTimelineIO is absent.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from vicp.core.export_nle import export_fcp7_xml, export_otio_json, timeline_to_otio
from vicp.core.schemas import AudioTrack, Effect, ImageSource, Layer, TextSource, Timeline, VideoSource

OTIO_MISSING = importlib.util.find_spec("opentimelineio") is None


def _require_otio() -> None:
    pytest.importorskip("opentimelineio", reason="OpenTimelineIO not installed (vicp[nle])")


def _timeline() -> Timeline:
    return Timeline(
        fps=30,
        width=1920,
        height=1080,
        duration_f=120,
        layers=[
            Layer(id="photo", start_f=0, end_f=30, z=0, source=ImageSource(asset="photo.png")),
            Layer(
                id="clip",
                start_f=30,
                end_f=90,
                z=1,
                source=VideoSource(asset="clip.mp4", start_s=1.0, end_s=3.0),
            ),
            Layer(
                id="hidden",
                start_f=90,
                end_f=120,
                z=2,
                enabled=False,
                source=ImageSource(asset="hidden.png"),
            ),
            Layer(id="title", start_f=0, end_f=120, z=3, source=TextSource(text="Hello")),
        ],
        audio=[
            AudioTrack(
                asset="voice.wav",
                start_f=30,
                role="voice",
                volume_db=-3.0,
                trim_start_s=0.5,
                duration_s=2.0,
            )
        ],
    )


def _children_frames(track: object) -> list[int]:
    # OTIO compositions expose children by iteration/indexing, not a .children attribute.
    return [int(child.source_range.duration.value) for child in track]  # type: ignore[attr-defined]


def test_timeline_to_otio_tracks_and_gaps(tmp_path: Path) -> None:
    _require_otio()
    import opentimelineio as otio

    comp = timeline_to_otio(_timeline(), tmp_path)
    tracks = list(comp.tracks)
    video_tracks = [t for t in tracks if t.kind == otio.schema.TrackKind.Video]
    audio_tracks = [t for t in tracks if t.kind == otio.schema.TrackKind.Audio]
    # One video track per layer (z order), one audio track per AudioTrack.
    assert [t.name for t in video_tracks] == ["photo", "clip", "hidden", "title"]
    assert len(audio_tracks) == 1

    # Every track tiles the full 120f timeline (gaps pad before/after the clip).
    for track in tracks:
        assert sum(_children_frames(track)) == 120

    by_name = {t.name: t for t in video_tracks}
    # Still image: available/source range start at 0 and last the layer length.
    photo_clip = by_name["photo"][0]
    assert isinstance(photo_clip, otio.schema.Clip)
    ref = photo_clip.media_reference
    assert ref.target_url.endswith("/photo.png")
    assert ref.target_url.startswith("file://")
    assert int(ref.available_range.start_time.value) == 0
    assert int(ref.available_range.duration.value) == 30
    assert int(photo_clip.source_range.start_time.value) == 0
    assert int(photo_clip.source_range.duration.value) == 30

    # Video: source window 1.0s-3.0s at 30fps; available_range spans the file
    # from 0 to the window end, source_range carries the trim.
    clip_track = by_name["clip"]
    assert isinstance(clip_track[0], otio.schema.Gap)
    assert int(clip_track[0].source_range.duration.value) == 30
    video_clip = clip_track[1]
    assert isinstance(video_clip, otio.schema.Clip)
    assert int(video_clip.media_reference.available_range.start_time.value) == 0
    assert int(video_clip.media_reference.available_range.duration.value) == 90
    assert int(video_clip.source_range.start_time.value) == 30
    assert int(video_clip.source_range.duration.value) == 60

    # Disabled layer: gap of the layer duration, no media reference.
    hidden_track = by_name["hidden"]
    assert isinstance(hidden_track[1], otio.schema.Gap)
    assert int(hidden_track[1].source_range.duration.value) == 30

    # Generator layer: media-less clip (MissingReference) carrying the source kind.
    title_clip = by_name["title"][0]
    assert isinstance(title_clip, otio.schema.Clip)
    assert isinstance(title_clip.media_reference, otio.schema.MissingReference)
    assert title_clip.metadata["vicp"]["source_kind"] == "text"

    # Audio: trim and duration in frames, gain kept in metadata.
    audio_clip = audio_tracks[0][1]
    assert isinstance(audio_clip, otio.schema.Clip)
    assert int(audio_clip.source_range.start_time.value) == 15
    assert int(audio_clip.source_range.duration.value) == 60
    assert audio_clip.metadata["vicp"]["gain_db"] == -3.0


def test_timeline_to_otio_sections_become_markers(tmp_path: Path) -> None:
    from vicp.core.schemas import Section

    tl = _timeline().model_copy(
        update={"sections": [Section(name="intro", start_f=0), Section(name="outro", start_f=20)]}
    )
    comp = timeline_to_otio(tl, tmp_path)
    markers = list(comp.tracks.markers)
    assert [marker.name for marker in markers] == ["intro", "outro"]
    assert markers[1].marked_range.start_time.to_frames() == 20
    assert markers[0].marked_range.duration.to_frames() == 20  # runs until the next section
    assert markers[1].marked_range.duration.to_frames() == tl.duration_f - 20
    assert comp.metadata["vicp"]["sections"][0]["name"] == "intro"


def test_export_otio_json(tmp_path: Path) -> None:
    _require_otio()

    out = export_otio_json(_timeline(), tmp_path / "edit.otio", tmp_path)
    assert out == tmp_path / "edit.otio"
    import json

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["OTIO_SCHEMA"] == "Timeline.1"
    # OTIO JSON keeps the vicp metadata the FCP7 adapter would drop.
    assert data["metadata"]["vicp"]["fps"] == 30


def test_export_fcp7_xml(tmp_path: Path) -> None:
    _require_otio()
    pytest.importorskip("otio_fcp_adapter", reason="FCP7 adapter plugin not installed (vicp[nle])")

    out = export_fcp7_xml(_timeline(), tmp_path / "edit.xml", tmp_path)
    assert out == tmp_path / "edit.xml"
    text = out.read_text(encoding="utf-8")
    assert "<xmeml" in text
    assert "photo.png" in text
    assert "clip.mp4" in text
    assert "photo" in text
    assert "clip" in text


@pytest.mark.skipif(not OTIO_MISSING, reason="OpenTimelineIO is installed")
def test_exports_carry_section_markers(tmp_path: Path) -> None:
    from vicp.core.schemas import Section

    tl = _timeline().model_copy(
        update={"sections": [Section(name="intro", start_f=0), Section(name="outro", start_f=20)]}
    )
    otio_path = export_otio_json(tl, tmp_path / "m.otio")
    assert "intro" in otio_path.read_text() and "outro" in otio_path.read_text()
    xml_path = export_fcp7_xml(tl, tmp_path / "m.xml")
    assert "intro" in xml_path.read_text() and "outro" in xml_path.read_text()


def test_missing_otio_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    # Force the import to fail whether or not the nle extra is installed.
    monkeypatch.setitem(sys.modules, "opentimelineio", None)
    with pytest.raises(RuntimeError, match=r"vicp\[nle\]"):
        timeline_to_otio(_timeline(), tmp_path)
    with pytest.raises(RuntimeError, match=r"vicp\[nle\]"):
        export_fcp7_xml(_timeline(), tmp_path / "edit.xml", tmp_path)


def test_layer_metadata_effects_blend_and_audio_open_ended(tmp_path: Path) -> None:
    _require_otio()
    import opentimelineio as otio

    tl = Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=120,
        layers=[
            Layer(
                id="fx",
                start_f=0,
                end_f=60,
                blend="multiply",
                effects=[Effect(name="blur")],
                source=ImageSource(asset="a.png"),
            )
        ],
        audio=[AudioTrack(asset="bed.wav", start_f=0, role="music")],
    )
    comp = timeline_to_otio(tl, tmp_path)
    video_track = next(t for t in comp.tracks if t.kind == otio.schema.TrackKind.Video)
    meta = video_track[0].metadata["vicp"]
    assert meta["blend"] == "multiply"
    assert meta["effects"][0]["name"] == "blur"
    # Open-ended audio at frame 0: no pre/post gaps, clip spans the timeline.
    audio_track = next(t for t in comp.tracks if t.kind == otio.schema.TrackKind.Audio)
    assert len(audio_track) == 1
    assert int(audio_track[0].source_range.duration.value) == 120


def test_export_fcp7_xml_adapter_not_registered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _require_otio()
    import opentimelineio as otio

    def no_adapter(_name: str) -> None:
        raise RuntimeError("nope")

    monkeypatch.setattr(otio.adapters, "from_name", no_adapter)
    with pytest.raises(RuntimeError, match="not registered"):
        export_fcp7_xml(_timeline(), tmp_path / "edit.xml", tmp_path)


def test_module_importable() -> None:
    # Reaching this test at all proves the top-level import above works without
    # the nle extra; the entry points are simply present.
    assert callable(timeline_to_otio)
    assert callable(export_fcp7_xml)
    assert callable(export_otio_json)
