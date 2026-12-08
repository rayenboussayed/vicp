"""Timeline interchange export: timecode, rationals, EDL, FCPXML and validation."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from vicp.core.interchange import frames_to_rational, timecode, to_edl, to_fcpxml, validate_export
from vicp.schemas import Timeline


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
