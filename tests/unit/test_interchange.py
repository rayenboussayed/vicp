"""Timeline interchange: timecode, rationals, EDL and FCPXML import/export and validation."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from vicp.core.interchange import (
    frames_to_rational,
    from_edl,
    from_fcpxml,
    timecode,
    to_edl,
    to_fcpxml,
    validate_export,
)
from vicp.schemas import Timeline, VideoSource


def _layer(
    layer_id: str,
    start: int,
    end: int,
    *,
    z: int = 0,
    source: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "id": layer_id,
        "start_f": start,
        "end_f": end,
        "z": z,
        "source": source or {"kind": "color", "color": "#101018"},
    }


def _timeline(*layers: dict[str, object], duration: int = 120) -> Timeline:
    return Timeline.model_validate(
        {"fps": 30, "width": 1920, "height": 1080, "duration_f": duration, "layers": list(layers)}
    )


def _xml(text: str) -> ET.Element:
    return ET.fromstring(text)


def _comments(edl: str) -> list[str]:
    prefix = "* FROM CLIP NAME: "
    return [line.removeprefix(prefix) for line in edl.splitlines() if line.startswith(prefix)]


@pytest.mark.parametrize(
    ("frame", "fps", "expected"),
    [
        (0, 30, "00:00:00:00"),
        (29, 30, "00:00:00:29"),
        (30, 30, "00:00:01:00"),
        (1837, 30, "00:01:01:07"),
        (108000, 30, "01:00:00:00"),
        (25, 25, "00:00:01:00"),
        (30, 29.97, "00:00:01:00"),
    ],
)
def test_timecode_counts_frames_at_the_rate(frame: int, fps: float, expected: str) -> None:
    assert timecode(frame, fps) == expected


def test_timecode_rejects_negative_frames_and_bad_rates() -> None:
    with pytest.raises(ValueError, match="frame"):
        timecode(-1, 30)
    with pytest.raises(ValueError, match="fps"):
        timecode(0, 0)


def test_frames_to_rational_uses_hundredths_of_a_frame() -> None:
    assert frames_to_rational(0, 30) == "0s"
    assert frames_to_rational(1, 30) == "100/3000s"
    assert frames_to_rational(90, 30) == "9000/3000s"
    assert frames_to_rational(1, 24) == "100/2400s"


def test_frames_to_rational_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="frame"):
        frames_to_rational(-1, 30)
    with pytest.raises(ValueError, match="fps"):
        frames_to_rational(1, -30)


def test_edl_headers_events_and_timeline_order() -> None:
    edl = to_edl(
        _timeline(
            _layer("late", 60, 90),
            _layer("early", 0, 30, source={"kind": "video", "asset": "b-roll.mp4"}),
        )
    )
    lines = edl.splitlines()
    assert lines[0] == "TITLE: vicp"
    assert lines[1] == "FCM: NON-DROP FRAME"
    events = [line for line in lines if line[:3].isdigit()]
    assert len(events) == 2
    assert events[0].startswith("001") and events[1].startswith("002")
    assert events[0].endswith("00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00")
    assert events[1].endswith("00:00:00:00 00:00:01:00 00:00:02:00 00:00:03:00")


def test_edl_orders_equal_starts_by_stacking_then_id() -> None:
    edl = to_edl(
        _timeline(
            _layer("b", 0, 10, z=1, source={"kind": "video", "asset": "b.mp4"}),
            _layer("a", 0, 10, z=1, source={"kind": "video", "asset": "a.mp4"}),
            _layer("top", 0, 10, z=5, source={"kind": "video", "asset": "top.mp4"}),
        )
    )
    assert _comments(edl) == ["a.mp4", "b.mp4", "top.mp4"]


def test_edl_source_in_honours_a_video_trim() -> None:
    edl = to_edl(_timeline(_layer("v", 30, 60, source={"kind": "video", "asset": "a.mp4", "start_s": 2.0})))
    event = next(line for line in edl.splitlines() if line[:3].isdigit())
    assert event.endswith("00:00:02:00 00:00:03:00 00:00:01:00 00:00:02:00")


def test_edl_clip_names_prefer_the_media_name() -> None:
    edl = to_edl(
        _timeline(
            _layer("t", 0, 10, source={"kind": "text", "text": "  hello \n world  "}),
            _layer("v", 10, 20, source={"kind": "video", "asset": "clip.mp4"}),
        )
    )
    assert _comments(edl) == ["hello world", "clip.mp4"]


def test_edl_text_clip_name_is_capped() -> None:
    edl = to_edl(_timeline(_layer("t", 0, 10, source={"kind": "text", "text": "x" * 200})))
    name = _comments(edl)[0]
    assert len(name) == 63
    assert name.endswith("...")


def test_edl_title_and_reel_are_configurable() -> None:
    lines = to_edl(_timeline(_layer("a", 0, 10)), title="my cut", reel="ABCDEFGHIJ").splitlines()
    assert lines[0] == "TITLE: my cut"
    assert lines[3].startswith("001  ABCDEFGH V")


def test_fcpxml_document_structure() -> None:
    root = _xml(
        to_fcpxml(
            _timeline(
                _layer("b", 60, 90, z=2),
                _layer("a", 0, 30, source={"kind": "video", "asset": "a.mp4", "start_s": 1.0}),
            ),
            project_name="demo",
        )
    )
    assert root.tag == "fcpxml"
    assert root.get("version") == "1.10"
    resources = root.find("resources")
    assert resources is not None
    fmt = resources.find("format")
    assert fmt is not None
    assert fmt.get("frameDuration") == "100/3000s"
    assert (fmt.get("width"), fmt.get("height")) == ("1920", "1080")
    assets = resources.findall("asset")
    assert len(assets) == 2
    sequence = root.find("./library/event/project/sequence")
    assert sequence is not None
    assert sequence.get("duration") == frames_to_rational(120, 30)
    clips = sequence.findall("./spine/asset-clip")
    assert len(clips) == 2
    assert [clip.get("offset") for clip in clips] == ["0s", "6000/3000s"]
    assert [clip.get("duration") for clip in clips] == ["3000/3000s", "3000/3000s"]
    assert [clip.get("start") for clip in clips] == ["3000/3000s", "0s"]
    assert clips[0].get("ref") == assets[0].get("id")
    assert root.find("./library/event").get("name") == "demo"
    assert root.find("./library/event/project").get("name") == "demo"


def test_fcpxml_asset_duration_covers_the_trim() -> None:
    root = _xml(to_fcpxml(_timeline(_layer("v", 0, 30, source={"kind": "video", "asset": "a.mp4", "start_s": 1.0}))))
    asset = root.find("./resources/asset")
    assert asset is not None
    assert asset.get("duration") == frames_to_rational(60, 30)


def test_fcpxml_empty_timeline_has_an_empty_spine() -> None:
    spine = _xml(to_fcpxml(_timeline())).find("./library/event/project/sequence/spine")
    assert spine is not None
    assert len(spine) == 0


def test_validate_export_accepts_both_formats() -> None:
    timeline = _timeline(_layer("a", 0, 30))
    assert validate_export(to_edl(timeline)) == []
    assert validate_export(to_fcpxml(timeline)) == []


def test_validate_export_reports_empty_output() -> None:
    assert validate_export("") == ["export is empty"]
    assert validate_export("  \n") == ["export is empty"]


def test_validate_export_reports_missing_edl_headers() -> None:
    assert validate_export("001  AX       V     C\n") == [
        "EDL is missing the TITLE: header",
        "EDL is missing the FCM: header",
    ]
    assert validate_export("TITLE: x\nFCM: NON-DROP FRAME\n") == []
    assert validate_export("TITLE: x\n") == ["EDL is missing the FCM: header"]


def test_validate_export_reports_missing_fcpxml_parts() -> None:
    assert validate_export('<fcpxml version="1.10"></fcpxml>') == [
        "FCPXML is missing the <resources> element",
        "FCPXML is missing the <sequence> element",
    ]
    assert validate_export("<fcpxml><resources/><sequence/></fcpxml>") == ['FCPXML is missing version="1.10"']


EDL_TWO_EVENTS = """TITLE: demo
FCM: NON-DROP FRAME
* SOURCE FILE: /tmp/demo.mov

001  AX       V     C        00:00:02:00 00:00:04:00 00:00:00:00 00:00:02:00
* FROM CLIP NAME: intro.mp4
002  AX       V     C        00:00:01:00 00:00:02:00 00:00:02:00 00:00:03:00
* FROM CLIP NAME: outro.mp4
"""

FCPXML_TWO_CLIPS = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="FFVideoFormat1080p30" frameDuration="100/3000s" width="1920" height="1080"/>
    <asset id="r2" name="intro.mp4" start="0s" duration="6000/3000s" hasVideo="1" format="r1"/>
    <asset id="r3" name="outro.mp4" start="0s" duration="3000/3000s" hasVideo="1" format="r1">
      <media-rep kind="original-media" src="file:///media/outro.mp4"/>
    </asset>
  </resources>
  <library>
    <event name="demo">
      <project name="demo">
        <sequence format="r1" duration="9000/3000s" tcStart="0s" tcFormat="NDF">
          <spine>
            <asset-clip ref="r2" offset="0s" start="0s" duration="3000/3000s" name="intro.mp4"/>
            <asset-clip ref="r3" offset="3000/3000s" start="1500/3000s" duration="3000/3000s" name="outro.mp4"/>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""


def _video_sources(timeline: Timeline) -> list[VideoSource]:
    return [layer.source for layer in timeline.layers if isinstance(layer.source, VideoSource)]


def test_from_edl_parses_events_comments_and_source_in() -> None:
    timeline = from_edl(EDL_TWO_EVENTS)
    assert (timeline.fps, timeline.width, timeline.height) == (30, 1920, 1080)
    assert timeline.duration_f == 90
    assert [(layer.id, layer.start_f, layer.end_f) for layer in timeline.layers] == [
        ("intro.mp4", 0, 60),
        ("outro.mp4", 60, 90),
    ]
    assert [(source.asset, source.start_s, source.end_s) for source in _video_sources(timeline)] == [
        ("intro.mp4", 2.0, 4.0),
        ("outro.mp4", 1.0, 2.0),
    ]


def test_from_edl_falls_back_to_the_reel_and_dedupes_ids() -> None:
    edl = (
        "TITLE: x\nFCM: NON-DROP FRAME\n"
        "001  REEL1    V     C        00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00\n"
        "002  REEL1    V     C        00:00:00:00 00:00:01:00 00:00:01:00 00:00:02:00\n"
    )
    timeline = from_edl(edl)
    assert [layer.id for layer in timeline.layers] == ["REEL1", "REEL1-2"]
    assert [source.asset for source in _video_sources(timeline)] == ["REEL1", "REEL1"]


def test_from_edl_keeps_a_freeze_frame_without_an_out_point() -> None:
    edl = "TITLE: x\nFCM: NON-DROP FRAME\n001  AX  V  C  00:00:01:00 00:00:01:00 00:00:00:00 00:00:02:00\n"
    (source,) = _video_sources(from_edl(edl))
    assert (source.start_s, source.end_s) == (1.0, None)


def test_from_edl_rejects_malformed_documents() -> None:
    with pytest.raises(ValueError, match="empty"):
        from_edl("  \n")
    with pytest.raises(ValueError, match="TITLE"):
        from_edl("FCM: NON-DROP FRAME\n")
    with pytest.raises(ValueError, match="FCM"):
        from_edl("TITLE: x\n")
    with pytest.raises(ValueError, match="4 timecodes"):
        from_edl("TITLE: x\nFCM: NON-DROP FRAME\n001  AX  V  C  00:00:00:00 00:00:02:00 00:00:00:00\n")
    with pytest.raises(ValueError, match="timecode"):
        from_edl("TITLE: x\nFCM: NON-DROP FRAME\n001  AX  V  C  00:00:00:00 00:00:02:00 00:00:00:00 00:00:00:31\n")
    with pytest.raises(ValueError, match="record out"):
        from_edl("TITLE: x\nFCM: NON-DROP FRAME\n001  AX  V  C  00:00:00:00 00:00:02:00 00:00:02:00 00:00:02:00\n")
    with pytest.raises(ValueError, match="source out"):
        from_edl("TITLE: x\nFCM: NON-DROP FRAME\n001  AX  V  C  00:00:02:00 00:00:01:00 00:00:00:00 00:00:02:00\n")
    with pytest.raises(ValueError, match="fps"):
        from_edl(EDL_TWO_EVENTS, fps=0)
    with pytest.raises(ValueError, match=r"1\.\.120"):
        from_edl(EDL_TWO_EVENTS, fps=240)
    with pytest.raises(ValueError, match="size"):
        from_edl(EDL_TWO_EVENTS, width=1001)


def test_from_fcpxml_parses_two_clips() -> None:
    timeline = from_fcpxml(FCPXML_TWO_CLIPS)
    assert (timeline.fps, timeline.width, timeline.height, timeline.duration_f) == (30, 1920, 1080, 90)
    assert [(layer.id, layer.start_f, layer.end_f) for layer in timeline.layers] == [
        ("intro.mp4", 0, 30),
        ("outro.mp4", 30, 60),
    ]
    assert [(source.asset, source.start_s, source.end_s) for source in _video_sources(timeline)] == [
        ("intro.mp4", 0.0, 1.0),
        ("file:///media/outro.mp4", 0.5, 1.5),
    ]


def test_from_fcpxml_clip_without_a_resource_ref_uses_its_name() -> None:
    document = FCPXML_TWO_CLIPS.replace('<asset-clip ref="r2"', "<asset-clip", 1)
    first = _video_sources(from_fcpxml(document))[0]
    assert first.asset == "intro.mp4"


def test_from_fcpxml_rejects_malformed_documents() -> None:
    with pytest.raises(ValueError, match="well-formed"):
        from_fcpxml("<fcpxml>")
    with pytest.raises(ValueError, match="entities"):
        from_fcpxml('<!DOCTYPE fcpxml [<!ENTITY x "boom">]><fcpxml version="1.10"/>')
    with pytest.raises(ValueError, match="root element"):
        from_fcpxml('<xmeml version="4"/>')
    with pytest.raises(ValueError, match="version"):
        from_fcpxml("<fcpxml/>")
    with pytest.raises(ValueError, match="resources"):
        from_fcpxml('<fcpxml version="1.10"/>')
    with pytest.raises(ValueError, match="sequence"):
        from_fcpxml('<fcpxml version="1.10"><resources/></fcpxml>')
    with pytest.raises(ValueError, match="rational"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace('duration="9000/3000s"', 'duration="soon"'))
    with pytest.raises(ValueError, match="missing duration"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace(' duration="3000/3000s" name="intro.mp4"', ' name="intro.mp4"'))


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (FCPXML_TWO_CLIPS.replace('duration="9000/3000s"', 'duration="1/0s"'), "zero denominator"),
        (FCPXML_TWO_CLIPS.replace('width="1920"', 'width="wide"'), "not an integer"),
        (FCPXML_TWO_CLIPS.replace('width="1920"', 'width="1919"'), "size"),
    ],
)
def test_from_fcpxml_rejects_invalid_documents(document: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        from_fcpxml(document)


def test_from_fcpxml_rejects_invalid_formats_and_times() -> None:
    format_line = '<format id="r1" name="FFVideoFormat1080p30" frameDuration="100/3000s" width="1920" height="1080"/>'
    with pytest.raises(ValueError, match="missing a <format>"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace(format_line, ""))
    with pytest.raises(ValueError, match="missing frameDuration"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace(' frameDuration="100/3000s"', ""))
    with pytest.raises(ValueError, match="must be positive"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace('frameDuration="100/3000s"', 'frameDuration="0s"'))
    with pytest.raises(ValueError, match="outside"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace('frameDuration="100/3000s"', 'frameDuration="1/1000s"'))
    with pytest.raises(ValueError, match="must not be negative"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace('duration="9000/3000s"', 'duration="-9000/3000s"'))
    with pytest.raises(ValueError, match="spine"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace("<spine>", "").replace("</spine>", ""))
    with pytest.raises(ValueError, match="offset must not be negative"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace('offset="0s"', 'offset="-100/3000s"'))
    with pytest.raises(ValueError, match="start must not be negative"):
        from_fcpxml(FCPXML_TWO_CLIPS.replace('start="0s"', 'start="-100/3000s"'))
    short = FCPXML_TWO_CLIPS.replace('duration="3000/3000s" name="intro.mp4"', 'duration="1/3000s" name="intro.mp4"')
    with pytest.raises(ValueError, match="at least one frame"):
        from_fcpxml(short)


def test_edl_round_trip_keeps_layers_and_ranges() -> None:
    timeline = _timeline(
        _layer("intro.mp4", 0, 30, source={"kind": "video", "asset": "intro.mp4"}),
        _layer("outro.mp4", 60, 90, source={"kind": "video", "asset": "outro.mp4", "start_s": 1.0}),
        duration=120,
    )
    restored = from_edl(to_edl(timeline))
    assert len(restored.layers) == len(timeline.layers)
    by_id = {layer.id: layer for layer in restored.layers}
    for layer in timeline.layers:
        # CMX3600 carries clip names rather than layer ids; here the asset names are the ids.
        assert layer.id in by_id
        assert abs(by_id[layer.id].start_f - layer.start_f) <= 1
        assert abs(by_id[layer.id].end_f - layer.end_f) <= 1


def test_fcpxml_round_trip_keeps_ids_and_ranges() -> None:
    timeline = _timeline(
        _layer("intro.mp4", 0, 30, source={"kind": "video", "asset": "intro.mp4"}),
        _layer("outro.mp4", 60, 90, source={"kind": "video", "asset": "outro.mp4", "start_s": 1.0}),
        duration=120,
    )
    restored = from_fcpxml(to_fcpxml(timeline))
    assert restored.duration_f == timeline.duration_f
    assert [layer.id for layer in restored.layers] == [layer.id for layer in timeline.layers]
    for original, layer in zip(timeline.layers, restored.layers, strict=True):
        assert abs(layer.start_f - original.start_f) <= 1
        assert abs(layer.end_f - original.end_f) <= 1


def test_import_empty_documents() -> None:
    edl = from_edl("TITLE: empty\nFCM: NON-DROP FRAME\n")
    assert edl.layers == []
    assert edl.duration_f == 1
    template = (
        '<fcpxml version="1.10"><resources><format id="r1" frameDuration="100/3000s"/>'
        '<format frameDuration="100/3000s"/><asset name="orphan.mp4"/></resources>'
        "<library><event><project><sequence {duration}><spine/></sequence></project></event></library></fcpxml>"
    )
    for document in (template.format(duration='duration="0s"'), template.format(duration="")):
        timeline = from_fcpxml(document)
        assert timeline.layers == []
        assert timeline.duration_f == 1
        assert (timeline.fps, timeline.width, timeline.height) == (30, 1920, 1080)
