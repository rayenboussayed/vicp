"""Frame inspection: strip/onion planning, probe, frame pull, contact sheet, ebur128 parsing, gaps, SVG."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from vicp.core import fonts, frame_inspect
from vicp.core.frame_inspect import (
    FrameSpec,
    InspectIssue,
    audio_analyze,
    contact_sheet,
    exit_code,
    extract_frame,
    frame_to_svg,
    inspect_frame_gaps,
    onion_blend,
    onion_times,
    pops,
    probe,
    strip_times,
)
from vicp.core.svg_scene import render, validate


def _completed(cmd: object, code: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, code, stdout, stderr)


def _probe_json(avg_rate: str = "30000/1001", duration: str | None = "2.5") -> str:
    video: dict[str, object] = {
        "codec_type": "video",
        "width": 1920,
        "height": 1080,
        "avg_frame_rate": avg_rate,
        "r_frame_rate": "30/1",
    }
    data: dict[str, object] = {"streams": [{"codec_type": "audio"}, video], "format": {}}
    if duration is not None:
        data["format"] = {"duration": duration}
    return json.dumps(data)


def test_strip_times_evenly_spaced_interior() -> None:
    assert strip_times(10.0, 4) == pytest.approx([2.0, 4.0, 6.0, 8.0])
    assert strip_times(10.0, 1) == pytest.approx([5.0])
    assert strip_times(1.0, 2) == pytest.approx([1 / 3, 2 / 3])
    assert strip_times(9.0, 3) == pytest.approx([2.25, 4.5, 6.75])


def test_strip_times_empty_for_non_positive() -> None:
    assert strip_times(0.0, 5) == []
    assert strip_times(-1.0, 5) == []
    assert strip_times(10.0, 0) == []
    assert strip_times(10.0, -3) == []


def test_onion_times_centred() -> None:
    assert onion_times(5.0, 10.0, n=5, step_s=0.1) == pytest.approx([4.8, 4.9, 5.0, 5.1, 5.2])
    assert onion_times(5.0, 10.0) == pytest.approx([4.8, 4.9, 5.0, 5.1, 5.2])


def test_onion_times_even_count_straddles_centre() -> None:
    assert onion_times(5.0, 10.0, n=4, step_s=1.0) == pytest.approx([3.5, 4.5, 5.5, 6.5])


def test_onion_times_clamps_to_bounds() -> None:
    assert onion_times(0.05, 10.0, n=5, step_s=0.1) == pytest.approx([0.0, 0.0, 0.05, 0.15, 0.25])
    assert onion_times(9.98, 10.0, n=5, step_s=0.1) == pytest.approx([9.78, 9.88, 9.98, 10.0, 10.0])
    assert onion_times(-5.0, 2.0, n=3, step_s=1.0) == pytest.approx([0.0, 0.0, 0.0])


def test_onion_times_empty_for_non_positive() -> None:
    assert onion_times(5.0, 0.0) == []
    assert onion_times(5.0, -1.0) == []
    assert onion_times(5.0, 10.0, n=0) == []


def test_probe_reads_video_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return _completed(cmd, stdout=_probe_json())

    monkeypatch.setattr(subprocess, "run", fake_run)
    spec = probe("clip.mp4")
    assert spec.path == "clip.mp4"
    assert (spec.width, spec.height) == (1920, 1080)
    assert spec.fps == pytest.approx(30000 / 1001)
    assert spec.duration_s == pytest.approx(2.5)
    assert calls[0][0] == "ffprobe"
    assert calls[0][-1] == "clip.mp4"


def test_probe_falls_back_to_stream_rate_and_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    video = json.dumps(
        {
            "streams": [
                {"codec_type": "video", "width": 64, "height": 36, "avg_frame_rate": "0/0", "r_frame_rate": "25/1"}
            ],
            "format": {},
        }
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stdout=video))
    spec = probe("clip.mp4")
    assert spec.fps == pytest.approx(25.0)
    assert spec.duration_s == 0.0


def test_probe_missing_ffprobe(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("no ffprobe")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="ffprobe"):
        probe("clip.mp4")


def test_probe_ffprobe_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], 1, stderr="boom"))
    with pytest.raises(RuntimeError, match="boom"):
        probe("clip.mp4")


def test_probe_rejects_bad_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stdout="not json"))
    with pytest.raises(RuntimeError, match="JSON"):
        probe("clip.mp4")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stdout='{"streams": []}'))
    with pytest.raises(RuntimeError, match="video stream"):
        probe("clip.mp4")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stdout="[1, 2]"))
    with pytest.raises(RuntimeError, match="JSON object"):
        probe("clip.mp4")


def test_probe_rejects_unusable_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = _probe_json(duration="soon")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stdout=bad))
    with pytest.raises(RuntimeError, match="metadata"):
        probe("clip.mp4")
    bad_size = json.dumps({"streams": [{"codec_type": "video", "width": "wide", "height": 10}], "format": {}})
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stdout=bad_size))
    with pytest.raises(RuntimeError, match="metadata"):
        probe("clip.mp4")


def test_extract_frame_builds_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return _completed(cmd)

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = str(tmp_path / "nested" / "frame.png")
    assert extract_frame("clip.mp4", 1.25, out, ffmpeg="my-ffmpeg") == out
    cmd = calls[0]
    assert cmd[0] == "my-ffmpeg"
    assert cmd[cmd.index("-ss") + 1] == "1.250000"
    assert cmd.index("-ss") < cmd.index("-i")
    assert cmd[cmd.index("-i") + 1] == "clip.mp4"
    assert cmd[cmd.index("-frames:v") + 1] == "1"
    assert cmd[-1] == out
    assert Path(out).parent.is_dir()


def test_extract_frame_clamps_negative_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: (calls.append(cmd), _completed(cmd))[1])
    extract_frame("clip.mp4", -2.0, str(tmp_path / "f.png"))
    assert calls[0][calls[0].index("-ss") + 1] == "0.000000"


def test_extract_frame_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("cannot exec")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="cannot exec"):
        extract_frame("clip.mp4", 0.0, str(tmp_path / "f.png"))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], 1, stderr="boom"))
    with pytest.raises(RuntimeError, match="boom"):
        extract_frame("clip.mp4", 0.0, str(tmp_path / "f.png"))


EBUR128_LOG = """
[Parsed_ebur128_0 @ 0x1] Summary:

  Integrated loudness:
    I:         -16.4 LUFS
    Threshold: -26.6 LUFS

  Loudness range:
    LRA:         5.1 LU
    Threshold: -36.5 LUFS
    LRA low:   -19.3 LUFS
    LRA high:  -14.2 LUFS

  True peak:
    Peak:       -1.2 dBFS
"""


def test_audio_analyze_parses_ebur128(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return _completed(cmd, stderr=EBUR128_LOG)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert audio_analyze("clip.mp4") == pytest.approx({"integrated_lufs": -16.4, "true_peak_dbtp": -1.2, "lra": 5.1})
    assert "ebur128=peak=true" in calls[0]
    assert calls[0][calls[0].index("-i") + 1] == "clip.mp4"


def test_audio_analyze_takes_the_summary_not_a_running_value(monkeypatch: pytest.MonkeyPatch) -> None:
    log = "I: -30.0 LUFS\nPeak: -20.0 dBFS\n" + EBUR128_LOG
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stderr=log))
    result = audio_analyze("clip.mp4")
    assert result["integrated_lufs"] == pytest.approx(-16.4)
    assert result["true_peak_dbtp"] == pytest.approx(-1.2)


def test_audio_analyze_no_lines_gives_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0]))
    assert audio_analyze("clip.mp4") == {"integrated_lufs": 0.0, "true_peak_dbtp": 0.0, "lra": 0.0}


def test_audio_analyze_infinite_values_give_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    log = "I: -inf LUFS\nPeak: -inf dBFS\nLRA: -inf LU"
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], stderr=log))
    assert audio_analyze("clip.mp4") == {"integrated_lufs": 0.0, "true_peak_dbtp": 0.0, "lra": 0.0}


def test_audio_analyze_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("no ffmpeg")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="no ffmpeg"):
        audio_analyze("clip.mp4")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _completed(args[0], 1, stderr="bad file"))
    with pytest.raises(RuntimeError, match="bad file"):
        audio_analyze("clip.mp4")


def _fake_extract(times: list[float], size: tuple[int, int] = (20, 10)) -> object:
    def fake(path: str, at_s: float, out: str, ffmpeg: str = "ffmpeg") -> str:
        times.append(at_s)
        Image.new("RGB", size, (200, 30, 30)).save(out)
        return out

    return fake


def test_contact_sheet_grid_math(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 20, 10, 10.0, 5.0))
    times: list[float] = []
    monkeypatch.setattr(frame_inspect, "extract_frame", _fake_extract(times))
    out = tmp_path / "sheet.png"
    assert contact_sheet("clip.mp4", str(out), n=5, cols=2) == str(out)
    assert times == pytest.approx(strip_times(5.0, 5))
    with Image.open(out) as sheet:
        assert sheet.size == (2 * 20, 3 * 10)


def test_contact_sheet_resizes_mismatched_tiles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 20, 10, 10.0, 4.0))
    sizes = iter([(20, 10), (40, 20), (10, 5), (8, 4)])
    frames: list[Image.Image] = []

    def fake(path: str, at_s: float, out: str, ffmpeg: str = "ffmpeg") -> str:
        img = Image.new("RGB", next(sizes), (0, 100, 200))
        frames.append(img)
        img.save(out)
        return out

    monkeypatch.setattr(frame_inspect, "extract_frame", fake)
    out = tmp_path / "sheet.png"
    contact_sheet("clip.mp4", str(out), n=4, cols=3)
    with Image.open(out) as sheet:
        assert sheet.size == (3 * 20, 2 * 10)


def test_contact_sheet_rejects_bad_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        contact_sheet("clip.mp4", str(tmp_path / "s.png"), n=0)
    with pytest.raises(ValueError, match="positive"):
        contact_sheet("clip.mp4", str(tmp_path / "s.png"), cols=0)


def test_contact_sheet_zero_duration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 20, 10, 10.0, 0.0))
    with pytest.raises(RuntimeError, match="nothing to sample"):
        contact_sheet("clip.mp4", str(tmp_path / "s.png"))


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not installed"
)
def test_real_ffmpeg_round_trip(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=10:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ],
        check=True,
    )
    spec = probe(str(clip))
    assert (spec.width, spec.height) == (64, 36)
    assert spec.fps == pytest.approx(10.0)
    assert spec.duration_s > 0
    frame = tmp_path / "frame.png"
    extract_frame(str(clip), 0.5, str(frame))
    with Image.open(frame) as img:
        assert img.size == (64, 36)
    sheet = tmp_path / "sheet.png"
    contact_sheet(str(clip), str(sheet), n=4, cols=2)
    with Image.open(sheet) as img:
        assert img.size == (2 * 64, 2 * 36)
    analysis = audio_analyze(str(clip))
    assert set(analysis) == {"integrated_lufs", "true_peak_dbtp", "lra"}
    assert -70 < analysis["integrated_lufs"] < 0


# ------------------------------------------------------------------------------------------ inspect gaps
def _frame(**overrides: object) -> dict[str, object]:
    frame: dict[str, object] = {"size": (100, 50), "elements": [_element()], "fonts": [], "media": []}
    frame.update(overrides)
    return frame


def _element(**values: object) -> dict[str, object]:
    element: dict[str, object] = {"tag": "text", "attrs": {}, "text": "hi", "x": 10, "y": 10, "w": 20, "h": 10}
    element.update(values)
    return element


def _kinds(issues: list[InspectIssue]) -> list[str]:
    return [issue.kind for issue in issues]


def test_inspect_frame_gaps_clean_frame_has_no_issues() -> None:
    assert inspect_frame_gaps(_frame()) == []


def test_inspect_frame_gaps_empty_frame_is_fatal() -> None:
    issues = inspect_frame_gaps(_frame(elements=[]))
    assert _kinds(issues) == ["empty_frame"]
    assert issues[0].fatal is True
    assert exit_code(issues) == 1


def test_inspect_frame_gaps_missing_elements_key_is_empty() -> None:
    frame: dict[str, object] = {"size": (100, 50)}
    assert _kinds(inspect_frame_gaps(frame)) == ["empty_frame"]


def test_inspect_frame_gaps_non_mapping_frame_is_empty() -> None:
    issues = inspect_frame_gaps("not a frame")
    assert _kinds(issues) == ["empty_frame"]
    assert issues[0].fatal is True
    assert "str" in issues[0].message


def test_inspect_frame_gaps_reports_missing_media(tmp_path: Path) -> None:
    present = tmp_path / "clip.mp4"
    present.write_bytes(b"x")
    gone = tmp_path / "gone.png"
    issues = inspect_frame_gaps(_frame(media=[str(present), str(gone)]))
    assert _kinds(issues) == ["missing_media"]
    assert str(gone) in issues[0].message
    assert issues[0].fatal is False
    assert exit_code(issues) == 0


def test_inspect_frame_gaps_media_dicts_and_urls(tmp_path: Path) -> None:
    gone = tmp_path / "gone.png"
    media = [{"path": str(gone)}, {"src": "https://example.com/a.png"}, {"file": "data:image/png;base64,AA"}, {}]
    issues = inspect_frame_gaps(_frame(media=media))
    assert _kinds(issues) == ["missing_media"]
    assert str(gone) in issues[0].message


def test_inspect_frame_gaps_media_must_be_a_list() -> None:
    assert inspect_frame_gaps(_frame(media="clip.mp4")) == []


def test_inspect_frame_gaps_reports_missing_fonts(tmp_path: Path) -> None:
    installed = tmp_path / "Mine.ttf"
    installed.write_bytes(b"x")
    gone = tmp_path / "Ghost.otf"
    issues = inspect_frame_gaps(_frame(fonts=[str(installed), str(gone)]))
    assert _kinds(issues) == ["missing_font"]
    assert str(gone) in issues[0].message
    assert issues[0].fatal is False


def test_inspect_frame_gaps_resolves_font_family_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    known = tmp_path / "Inter.ttf"
    known.write_bytes(b"x")
    monkeypatch.setattr(fonts, "font_index", lambda: {"inter": known})
    issues = inspect_frame_gaps(_frame(fonts=["Inter", "Nope Sans"]))
    assert _kinds(issues) == ["missing_font"]
    assert "Nope Sans" in issues[0].message


def test_inspect_frame_gaps_reports_glyphs_outside_canvas() -> None:
    inside = _element(x=10, y=10, w=20, h=10)
    past_right = _element(x=95, y=10, w=20, h=10)
    past_top = _element(x=10, y=-5, w=5, h=5)
    issues = inspect_frame_gaps(_frame(elements=[inside, past_right, past_top]))
    assert _kinds(issues) == ["glyph_outside_canvas", "glyph_outside_canvas"]
    assert "element 1" in issues[0].message
    assert "100x50 canvas" in issues[0].message


def test_inspect_frame_gaps_glyph_box_from_attrs() -> None:
    element = {"tag": "text", "attrs": {"x": "98", "y": "2", "width": "10", "height": "5"}, "text": "wide"}
    issues = inspect_frame_gaps(_frame(elements=[element]))
    assert _kinds(issues) == ["glyph_outside_canvas"]


def test_inspect_frame_gaps_ignores_non_text_and_unboxed_elements() -> None:
    no_text = _element(text=None, x=-50)
    no_box = {"tag": "text", "attrs": {"x": "left", "y": "2"}, "text": "hi"}
    bad_size = _element(x=95, y=10, w=20, h=10)
    assert inspect_frame_gaps(_frame(elements=[no_text, no_box, bad_size], size="big")) == []
    assert inspect_frame_gaps(_frame(elements=[{"tag": "rect", "x": -10, "y": -10, "w": 5, "h": 5}])) == []


def test_inspect_frame_gaps_non_numeric_geometry_is_not_boxed() -> None:
    boolean_x = _element(x=True)
    none_x = {"tag": "text", "attrs": {"x": None, "y": 2}, "text": "hi"}
    half_size = _element(x=95, y=10, w=20, h=10)
    assert inspect_frame_gaps(_frame(elements=[boolean_x, none_x])) == []
    assert inspect_frame_gaps(_frame(elements=[half_size], size=(100, "tall"))) == []


def test_inspect_frame_gaps_negative_size_is_outside() -> None:
    issues = inspect_frame_gaps(_frame(elements=[_element(w=-20)]))
    assert _kinds(issues) == ["glyph_outside_canvas"]


def test_inspect_frame_gaps_reports_non_finite_transforms() -> None:
    nan_transform = _element(attrs={"transform": "translate(nan 2)"})
    inf_attr = _element(attrs={"x": "inf"})
    good = _element(attrs={"transform": "translate(4 2)", "fill": "banana"})
    issues = inspect_frame_gaps(_frame(elements=[nan_transform, inf_attr, good]))
    assert _kinds(issues) == ["non_finite_transform", "non_finite_transform"]
    assert all(issue.fatal for issue in issues)
    assert "attrs['transform']" in issues[0].message
    assert "attrs['x']" in issues[1].message
    assert exit_code(issues) == 1


def test_inspect_frame_gaps_reports_non_finite_geometry() -> None:
    issues = inspect_frame_gaps(_frame(elements=[_element(x=float("nan"))]))
    assert _kinds(issues) == ["non_finite_transform"]
    assert issues[0].fatal is True
    issues = inspect_frame_gaps(_frame(elements=[_element(y=float("inf"), h="Infinity")]))
    assert _kinds(issues) == ["non_finite_transform"]
    assert "y" in issues[0].message and "h" in issues[0].message


def test_inspect_frame_gaps_non_finite_tolerates_other_values() -> None:
    element = _element(attrs={"x": None, "transform": True})
    assert inspect_frame_gaps(_frame(elements=[element])) == []
    assert inspect_frame_gaps(_frame(elements=["not an element"])) == []


def test_exit_code_contract() -> None:
    warning = InspectIssue("missing_font", "no font", False)
    fatal = InspectIssue("empty_frame", "nothing", True)
    assert exit_code([]) == 0
    assert exit_code([warning]) == 0
    assert exit_code([warning, fatal]) == 1
    assert exit_code([fatal, warning]) == 1


def test_pops_counts_non_fatal_issues() -> None:
    issues = [InspectIssue("a", "", False), InspectIssue("b", "", True), InspectIssue("c", "", False)]
    assert pops(issues) == 2
    assert pops([InspectIssue("b", "", True)]) == 0
    assert pops([]) == 0


# ------------------------------------------------------------------------------------------ onion blend
def _solid(tmp_path: Path, name: str, value: int, size: tuple[int, int] = (4, 4)) -> str:
    path = tmp_path / name
    Image.new("RGB", size, (value, value, value)).save(path)
    return str(path)


def test_onion_blend_equal_weights_average(tmp_path: Path) -> None:
    paths = [_solid(tmp_path, "a.png", 0), _solid(tmp_path, "b.png", 90), _solid(tmp_path, "c.png", 180)]
    blended = onion_blend(paths)
    assert blended.mode == "RGBA"
    assert blended.size == (4, 4)
    assert blended.getpixel((0, 0)) == (90, 90, 90, 255)


def test_onion_blend_single_frame_is_itself(tmp_path: Path) -> None:
    blended = onion_blend([_solid(tmp_path, "a.png", 180)])
    assert blended.getpixel((0, 0)) == (180, 180, 180, 255)


def test_onion_blend_uses_weights(tmp_path: Path) -> None:
    paths = [_solid(tmp_path, "a.png", 0), _solid(tmp_path, "b.png", 100)]
    assert onion_blend(paths, weights=[3.0, 1.0]).getpixel((0, 0)) == (25, 25, 25, 255)
    assert onion_blend(paths, weights=[0.0, 1.0]).getpixel((0, 0)) == (100, 100, 100, 255)
    assert onion_blend(paths, weights=[1.0, 0.0]).getpixel((0, 0)) == (0, 0, 0, 255)


def test_onion_blend_resizes_to_first_frame(tmp_path: Path) -> None:
    paths = [_solid(tmp_path, "a.png", 0, size=(4, 4)), _solid(tmp_path, "b.png", 80, size=(2, 2))]
    blended = onion_blend(paths)
    assert blended.size == (4, 4)
    assert blended.getpixel((0, 0)) == (40, 40, 40, 255)


def test_onion_blend_rejects_bad_input(tmp_path: Path) -> None:
    path = _solid(tmp_path, "a.png", 0)
    with pytest.raises(ValueError, match="at least one"):
        onion_blend([])
    with pytest.raises(ValueError, match="weights"):
        onion_blend([path], weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="non-negative"):
        onion_blend([path, path], weights=[1.0, -1.0])
    with pytest.raises(ValueError, match="positive"):
        onion_blend([path, path], weights=[0.0, 0.0])


# ------------------------------------------------------------------------------------------ frame to SVG
def test_frame_to_svg_embeds_png_data_uri() -> None:
    image = Image.new("RGB", (8, 4), (255, 0, 0))
    node = frame_to_svg(image)
    assert node.tag == "svg"
    assert node.attrs["width"] == "8"
    assert node.attrs["height"] == "4"
    assert node.attrs["viewBox"] == "0 0 8 4"
    (child,) = node.children
    assert child.tag == "image"
    assert child.attrs["width"] == "8"
    assert child.attrs["height"] == "4"
    prefix = "data:image/png;base64,"
    assert child.attrs["href"].startswith(prefix)
    payload = base64.b64decode(child.attrs["href"][len(prefix) :])
    with Image.open(io.BytesIO(payload)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.size == (8, 4)
        assert decoded.getpixel((0, 0)) == (255, 0, 0)


def test_frame_to_svg_renders_valid_markup() -> None:
    node = frame_to_svg(Image.new("RGBA", (3, 2), (1, 2, 3, 4)))
    markup = render(node)
    assert markup.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="3" height="2" viewBox="0 0 3 2">')
    assert "<image " in markup
    assert validate(node) == []
    payload = markup.split("base64,", 1)[1].split('"', 1)[0]
    with Image.open(io.BytesIO(base64.b64decode(payload))) as decoded:
        assert decoded.mode == "RGBA"
        assert decoded.getpixel((0, 0)) == (1, 2, 3, 4)


# ------------------------------------------------------------------------------------------ every / view / regions
def test_every_times_steps_and_limits() -> None:
    assert frame_inspect.every_times(1.0, 0.25) == [0.0, 0.25, 0.5, 0.75]
    assert frame_inspect.every_times(1.0, 0.4) == pytest.approx([0.0, 0.4, 0.8])
    assert frame_inspect.every_times(1.0, 0.4, limit=2) == pytest.approx([0.0, 0.4])
    assert frame_inspect.every_times(1.0, 2.0) == [0.0]
    assert frame_inspect.every_times(0.0, 0.5) == []
    assert frame_inspect.every_times(1.0, 0.5, limit=0) == []


def test_every_times_rejects_bad_arguments() -> None:
    for every in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="every"):
            frame_inspect.every_times(1.0, every)
    with pytest.raises(ValueError, match="limit"):
        frame_inspect.every_times(1.0, 0.5, limit=-1)


def test_crop_zoom_clamps_and_zooms() -> None:
    img = Image.new("RGB", (20, 10), (0, 0, 0))
    view, origin = frame_inspect.crop_zoom(img, None, 1.0)
    assert view.size == (20, 10) and origin == (0, 0)
    view, origin = frame_inspect.crop_zoom(img, (5, 2, 10, 6), 2.0)
    assert view.size == (5, 3) and origin == (7, 3)
    # A crop wider than the frame clamps to it; one fully outside keeps one pixel.
    view, origin = frame_inspect.crop_zoom(img, (-5, -5, 100, 100), 1.0)
    assert view.size == (20, 10) and origin == (0, 0)
    view, origin = frame_inspect.crop_zoom(img, (100, 100, 5, 5), 1.0)
    assert view.size == (1, 1) and origin == (19, 9)


def test_crop_zoom_rejects_bad_arguments() -> None:
    img = Image.new("RGB", (4, 4))
    for zoom in (0.5, 0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="zoom"):
            frame_inspect.crop_zoom(img, None, zoom)
    with pytest.raises(ValueError, match="crop"):
        frame_inspect.crop_zoom(img, (0, 0, 0, 4), 1.0)


def _blocky() -> Image.Image:
    img = Image.new("RGB", (20, 10), (255, 255, 255))
    for x in range(2, 8):
        for y in range(2, 6):
            img.putpixel((x, y), (0, 0, 0))
    for x in range(10, 16):
        for y in range(5, 10):
            img.putpixel((x, y), (0, 0, 0))
    return img


def test_region_boxes_labels_content_biggest_first() -> None:
    boxes = frame_inspect.region_boxes(_blocky())
    assert [name for name, _ in boxes] == ["r0", "r1"]
    assert boxes[0][1] == (10, 5, 16, 10)
    assert boxes[1][1] == (2, 2, 8, 6)
    assert frame_inspect.region_boxes(_blocky(), max_regions=1) == [("r0", (10, 5, 16, 10))]
    assert frame_inspect.region_boxes(_blocky(), min_area=100) == []
    assert frame_inspect.region_boxes(Image.new("RGB", (4, 4), (1, 2, 3))) == []
    assert frame_inspect.region_boxes(Image.new("RGB", (0, 0))) == []


def test_label_boxes_draws_and_shifts_by_origin() -> None:
    img = Image.new("RGB", (20, 10), (255, 255, 255))
    labelled = frame_inspect.label_boxes(img, [("r0", (2, 2, 8, 6))])
    assert labelled.size == img.size and labelled.mode == "RGBA"
    assert labelled.getpixel((2, 2)) != (255, 255, 255, 255)
    shifted = frame_inspect.label_boxes(img, [("r0", (2, 2, 8, 6))], origin=(2, 2))
    assert shifted.getpixel((0, 0)) != (255, 255, 255, 255)
    # A box completely outside the view is dropped, leaving the picture untouched.
    assert frame_inspect.label_boxes(img, [("r0", (50, 50, 60, 60))]).getpixel((0, 0)) == (255, 255, 255, 255)


def test_frame_difference_and_resize() -> None:
    assert frame_inspect.frame_difference(Image.new("L", (4, 4), 0), Image.new("L", (4, 4), 0)) == 0.0
    assert frame_inspect.frame_difference(Image.new("L", (2, 2), 0), Image.new("L", (2, 2), 100)) == 100.0
    assert frame_inspect.frame_difference(Image.new("L", (4, 4), 0), Image.new("L", (2, 2), 0)) == 0.0


def test_pop_frames_finds_a_one_frame_flash() -> None:
    black, white = Image.new("L", (8, 8), 0), Image.new("L", (8, 8), 255)
    scan = frame_inspect.pop_frames([black, black, white, black, black, black], fps=10.0)
    assert scan.frames == 6
    assert [(pop.frame, pop.t_s) for pop in scan.pops] == [(2, 0.2)]
    assert (scan.pops[0].before, scan.pops[0].after, scan.pops[0].across) == (255.0, 255.0, 0.0)
    assert scan.pops[0].score == 255.0


def test_pop_frames_ignores_steady_motion() -> None:
    frames = [Image.new("L", (8, 8), value) for value in (0, 60, 120, 180, 240)]
    assert frame_inspect.pop_frames(frames, fps=10.0).pops == []


def test_pop_frames_short_sequence_and_unknown_fps() -> None:
    black, white = Image.new("L", (4, 4), 0), Image.new("L", (4, 4), 255)
    assert frame_inspect.pop_frames([black, white], fps=0.0).pops == []
    scan = frame_inspect.pop_frames([black, black, white, black], fps=0.0)
    assert [pop.t_s for pop in scan.pops] == [0.0]


def test_detect_pops_reports_missing_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 16, 8, 10.0, 1.0))

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("cannot exec")

    monkeypatch.setattr(subprocess, "Popen", fail)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        frame_inspect.detect_pops("clip.mp4")


def test_detect_pops_reports_ffmpeg_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 16, 8, 10.0, 1.0))

    class FakeProc:
        def __init__(self, cmd: list[str], stdout: object = None, stderr: object = None) -> None:
            self.stdout = io.BytesIO(b"")
            if stderr is not None:
                stderr.write(b"boom")

        def wait(self) -> int:
            return 1

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    with pytest.raises(RuntimeError, match="boom"):
        frame_inspect.detect_pops("clip.mp4")


def test_detect_pops_rejects_a_zero_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 0, 0, 10.0, 1.0))
    with pytest.raises(RuntimeError, match="size"):
        frame_inspect.detect_pops("clip.mp4")


def test_detect_pops_rejects_a_bad_width() -> None:
    with pytest.raises(ValueError, match="width"):
        frame_inspect.detect_pops("clip.mp4", width=0)
