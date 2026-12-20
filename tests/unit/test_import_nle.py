"""Round-trip tests for the OTIO import mapping (the inverse of export_nle)."""

from __future__ import annotations

import importlib.util

import pytest

from vicp.core.schemas import (
    AudioTrack,
    ImageSource,
    Layer,
    Section,
    TextSource,
    Timeline,
    Transition,
    VideoSource,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("opentimelineio") is None,
    reason="OpenTimelineIO not installed (vicp[nle])",
)


def _timeline() -> Timeline:
    return Timeline(
        fps=30,
        width=1280,
        height=720,
        duration_f=120,
        layers=[
            Layer(id="photo", start_f=0, end_f=30, z=0, source=ImageSource(asset="photo.png")),
            Layer(id="clip", start_f=30, end_f=90, z=1, source=VideoSource(asset="clip.mp4", start_s=1.0, end_s=3.0)),
            Layer(id="hidden", start_f=90, end_f=120, z=2, enabled=False, source=ImageSource(asset="hidden.png")),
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
        transitions=[Transition(at_f=30, type="fade_black", frames=4)],
        sections=[Section(name="intro", start_f=0), Section(name="main", start_f=30)],
    )


def test_round_trip_composition() -> None:
    from vicp.core.export_nle import timeline_to_otio
    from vicp.core.import_nle import otio_to_timeline

    original = _timeline()
    back = otio_to_timeline(timeline_to_otio(original))
    assert back.fps == 30 and (back.width, back.height) == (1280, 720) and back.duration_f == 120
    by_id = {layer.id: layer for layer in back.layers}
    # The disabled layer travelled as a gap and cannot be restored.
    assert set(by_id) == {"photo", "clip", "title"}
    assert by_id["photo"].source == ImageSource(asset="photo.png")
    assert by_id["clip"].source == VideoSource(asset="clip.mp4", start_s=1.0, end_s=3.0)
    assert by_id["title"].source == TextSource(text="Hello")
    spans = {(layer.id, layer.start_f, layer.end_f, layer.z) for layer in back.layers}
    assert spans == {("photo", 0, 30, 0), ("clip", 30, 90, 1), ("title", 0, 120, 3)}
    voice = back.audio[0]
    assert (voice.asset, voice.start_f, voice.role) == ("voice.wav", 30, "voice")
    assert voice.volume_db == -3.0 and voice.trim_start_s == 0.5 and voice.duration_s == 2.0
    assert [section.name for section in back.sections] == ["intro", "main"]
    assert back.transitions == original.transitions


def test_import_otio_json_file(tmp_path: object) -> None:
    from pathlib import Path

    from vicp.core.export_nle import export_otio_json
    from vicp.core.import_nle import import_otio_json

    out = export_otio_json(_timeline(), Path(str(tmp_path)) / "edit.otio")
    back = import_otio_json(out)
    assert back.fps == 30 and len(back.layers) == 3 and len(back.audio) == 1


def test_stack_input_arg_fps_and_empty() -> None:
    import opentimelineio as otio

    from vicp.core.export_nle import timeline_to_otio
    from vicp.core.import_nle import otio_to_timeline

    stack = timeline_to_otio(_timeline()).tracks
    back = otio_to_timeline(stack, fps=25)
    # A bare stack carries no vicp metadata: defaults apply, frames follow 25 fps.
    assert back.fps == 25 and back.width == 1920
    assert {layer.id for layer in back.layers} == {"photo", "clip", "title"}
    assert otio_to_timeline(otio.schema.Stack()).duration_f == 1


def test_clip_without_media_or_metadata_is_skipped() -> None:
    import opentimelineio as otio

    from vicp.core.import_nle import otio_to_timeline

    bare = otio.schema.Clip(name="bare")
    track = otio.schema.Track(children=[bare])
    audio_track = otio.schema.Track(children=[otio.schema.Clip(name="bare-audio")], kind=otio.schema.TrackKind.Audio)
    stack = otio.schema.Stack(children=[track, audio_track])
    back = otio_to_timeline(stack)
    assert back.layers == [] and back.audio == []


def test_first_clip_skips_non_clip_items() -> None:
    import opentimelineio as otio

    from vicp.core.import_nle import otio_to_timeline

    clip = otio.schema.Clip(
        name="x",
        media_reference=otio.schema.ExternalReference(target_url="/media/a.mp4"),
        source_range=otio.opentime.TimeRange(
            otio.opentime.RationalTime(0, 24), otio.opentime.RationalTime(12, 24)
        ),
    )
    track = otio.schema.Track(children=[otio.schema.Transition(name="t"), clip])
    back = otio_to_timeline(otio.schema.Stack(children=[track]))
    assert [layer.id for layer in back.layers] == ["x"]
