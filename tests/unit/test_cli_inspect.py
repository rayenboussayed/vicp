"""The ``vicp inspect`` command line: real runs on a tiny clip, option parsing with fakes."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from vicp.core import frame_inspect
from vicp.core.frame_inspect import FrameSpec
from vicp.core.svg_scene import SvgNode, rect, svg
from vicp.server.__main__ import main


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "vicp", *args], capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")
    clip = tmp_path_factory.mktemp("cli-media") / "clip.mp4"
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
    return clip


def test_info_prints_probed_geometry(tiny_clip: Path) -> None:
    done = cli("inspect", "info", str(tiny_clip))
    assert done.returncode == 0, done.stderr
    info = json.loads(done.stdout)
    assert (info["width"], info["height"]) == (64, 36)
    assert info["duration_s"] > 0


def test_strip_frame_and_onion_write_images(tiny_clip: Path, tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.png"
    done = cli("inspect", "strip", str(tiny_clip), "--out", str(sheet), "-n", "4", "--cols", "2")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(sheet)
    with Image.open(sheet) as img:
        assert img.size == (2 * 64, 2 * 36)

    frame = tmp_path / "frame.png"
    done = cli("inspect", "frame", str(tiny_clip), "0.5", "--out", str(frame))
    assert done.returncode == 0, done.stderr
    with Image.open(frame) as img:
        assert img.size == (64, 36)

    onion = tmp_path / "onion.png"
    done = cli("inspect", "onion", str(tiny_clip), "0.5", "--out", str(onion), "-n", "3")
    assert done.returncode == 0, done.stderr
    with Image.open(onion) as img:
        assert img.size == (64, 36)


def test_audio_and_svg(tiny_clip: Path, tmp_path: Path) -> None:
    done = cli("inspect", "audio", str(tiny_clip))
    assert done.returncode == 0, done.stderr
    assert set(json.loads(done.stdout)) == {"integrated_lufs", "true_peak_dbtp", "lra"}

    frame = tmp_path / "frame.png"
    assert cli("inspect", "frame", str(tiny_clip), "0.2", "--out", str(frame)).returncode == 0
    out = tmp_path / "frame.svg"
    done = cli("inspect", "svg", str(frame), "--out", str(out))
    assert done.returncode == 0, done.stderr
    markup = out.read_text()
    assert markup.startswith("<svg")
    assert "data:image/png;base64," in markup


def test_missing_file_exits_2_without_traceback(tmp_path: Path) -> None:
    done = cli("inspect", "info", str(tmp_path / "gone.mp4"))
    assert done.returncode == 2
    assert "file not found" in done.stderr
    assert "Traceback" not in done.stderr


def _file(tmp_path: Path, name: str = "clip.mp4") -> Path:
    path = tmp_path / name
    path.write_bytes(b"fake media")
    return path


def test_strip_parses_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"
    calls: list[tuple[str, str, int, int]] = []

    def fake_contact_sheet(path: str, out_path: str, n: int = 12, cols: int = 4) -> str:
        calls.append((path, out_path, n, cols))
        return out_path

    monkeypatch.setattr(frame_inspect, "contact_sheet", fake_contact_sheet)
    main(["inspect", "strip", str(clip), "--out", str(out), "-n", "5", "--cols", "2"])
    assert calls == [(str(clip), str(out), 5, 2)]
    assert capsys.readouterr().out.strip() == str(out)


def test_frame_parses_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    clip, out = _file(tmp_path), tmp_path / "frame.png"
    calls: list[tuple[str, float, str]] = []

    def fake_extract(path: str, at_s: float, out_path: str, ffmpeg: str = "ffmpeg") -> str:
        calls.append((path, at_s, out_path))
        return out_path

    monkeypatch.setattr(frame_inspect, "extract_frame", fake_extract)
    main(["inspect", "frame", str(clip), "1.25", "--out", str(out)])
    assert calls == [(str(clip), 1.25, str(out))]
    assert capsys.readouterr().out.strip() == str(out)


def test_onion_samples_around_centre(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "onion.png"
    times: list[float] = []

    def fake_probe(path: str, ffprobe: str = "ffprobe") -> FrameSpec:
        return FrameSpec(path, 4, 4, 5.0, 2.0)

    def fake_extract(path: str, at_s: float, out_path: str, ffmpeg: str = "ffmpeg") -> str:
        times.append(at_s)
        Image.new("RGB", (4, 4), (int(at_s * 100) % 255, 0, 0)).save(out_path)
        return out_path

    monkeypatch.setattr(frame_inspect, "probe", fake_probe)
    monkeypatch.setattr(frame_inspect, "extract_frame", fake_extract)
    main(["inspect", "onion", str(clip), "1.0", "--out", str(out), "-n", "3"])
    assert times == pytest.approx([0.9, 1.0, 1.1])
    with Image.open(out) as blended:
        assert blended.size == (4, 4)
    assert capsys.readouterr().out.strip() == str(out)


def test_onion_with_no_duration_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "onion.png"
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 4, 4, 5.0, 0.0))
    with pytest.raises(SystemExit) as stop:
        main(["inspect", "onion", str(clip), "1.0", "--out", str(out)])
    assert stop.value.code == 2
    assert "nothing to sample" in capsys.readouterr().err


def test_audio_prints_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    clip = _file(tmp_path)
    analysis = {"integrated_lufs": -14.0, "true_peak_dbtp": -1.0, "lra": 3.0}
    monkeypatch.setattr(frame_inspect, "audio_analyze", lambda path, ffmpeg="ffmpeg": analysis)
    main(["inspect", "audio", str(clip)])
    assert json.loads(capsys.readouterr().out) == analysis


def test_svg_embeds_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (3, 2), (1, 2, 3)).save(image)
    out = tmp_path / "frame.svg"

    def fake_frame_to_svg(img: Image.Image) -> SvgNode:
        assert img.size == (3, 2)
        return svg(3, 2, [rect(0, 0, 3, 2, fill="#010203")])

    monkeypatch.setattr(frame_inspect, "frame_to_svg", fake_frame_to_svg)
    main(["inspect", "svg", str(image), "--out", str(out)])
    markup = out.read_text()
    assert markup.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="3" height="2" viewBox="0 0 3 2">')
    assert '<rect x="0" y="0" width="3" height="2" fill="#010203"/>' in markup
    assert capsys.readouterr().out == ""


def test_info_prints_probe_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip = _file(tmp_path)
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 64, 36, 10.0, 1.0))
    main(["inspect", "info", str(clip)])
    assert json.loads(capsys.readouterr().out) == {
        "path": str(clip),
        "width": 64,
        "height": 36,
        "fps": 10.0,
        "duration_s": 1.0,
    }


def test_missing_file_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["inspect", "info", str(tmp_path / "gone.mp4")])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "file not found" in err
    assert "Traceback" not in err


def test_tool_failure_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"

    def fail(path: str, out_path: str, n: int = 12, cols: int = 4) -> str:
        raise RuntimeError("ffmpeg executable not available: 'ffmpeg'")

    monkeypatch.setattr(frame_inspect, "contact_sheet", fail)
    with pytest.raises(SystemExit) as stop:
        main(["inspect", "strip", str(clip), "--out", str(out)])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "ffmpeg executable not available" in err
    assert "Traceback" not in err


def test_unknown_subcommand_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["inspect", "bogus"])
    assert stop.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------ new flags
def _write_frame(path: Path, size: tuple[int, int] = (40, 30)) -> None:
    """A light frame with a dark 10x10 square at (10, 10), so regions are easy to find."""
    img = Image.new("RGB", size, (240, 240, 240))
    for x in range(10, 20):
        for y in range(10, 20):
            img.putpixel((x, y), (10, 10, 10))
    img.save(path)


def test_frame_applies_crop_zoom_and_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "frame.png"

    def fake_extract(path: str, at_s: float, out_path: str, ffmpeg: str = "ffmpeg") -> str:
        _write_frame(Path(out_path))
        return out_path

    monkeypatch.setattr(frame_inspect, "extract_frame", fake_extract)
    argv = ["inspect", "frame", str(clip), "0.5", "--out", str(out)]
    main([*argv, "--crop", "2,2,20,20", "--zoom", "2", "--ids", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["crop"] == [2, 2, 20, 20]
    assert payload["zoom"] == 2.0 and payload["ids"] is True
    assert [region["box"] for region in payload["regions"]] == [[3, 3, 10, 10]]
    with Image.open(out) as img:
        assert img.size == (10, 10)


def test_frame_keeps_the_old_call_shape_without_view_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "frame.png"

    def fake_extract(path: str, at_s: float, out_path: str, ffmpeg: str = "ffmpeg") -> str:
        return out_path  # writes nothing: any attempt to open it would fail

    monkeypatch.setattr(frame_inspect, "extract_frame", fake_extract)
    main(["inspect", "frame", str(clip), "0.5", "--out", str(out)])
    assert capsys.readouterr().out.strip() == str(out)


def test_frame_rejects_bad_crop_and_zoom(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clip, out = _file(tmp_path), tmp_path / "frame.png"
    for extra in (
        ["--crop", "1,2,3"],
        ["--crop", "a,b,c,d"],
        ["--crop", "1,2,0,4"],
        ["--zoom", "0.5"],
        ["--zoom", "inf"],
        ["--zoom", "wide"],
    ):
        with pytest.raises(SystemExit) as stop:
            main(["inspect", "frame", str(clip), "0", "--out", str(out), *extra])
        assert stop.value.code == 2
        capsys.readouterr()


def test_frame_crop_without_ids_skips_labelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "frame.png"

    def fake_extract(path: str, at_s: float, out_path: str, ffmpeg: str = "ffmpeg") -> str:
        _write_frame(Path(out_path))
        return out_path

    monkeypatch.setattr(frame_inspect, "extract_frame", fake_extract)
    main(["inspect", "frame", str(clip), "0", "--out", str(out), "--crop", "2,2,20,20", "--zoom", "2", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["ids"] is False
    assert payload["regions"] == []
    with Image.open(out) as img:
        assert img.size == (10, 10)


def test_strip_every_passes_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"
    calls: list[tuple[str, str, int, int, float | None]] = []

    def fake_contact_sheet(path: str, out_path: str, n: int = 12, cols: int = 4, every: float | None = None) -> str:
        calls.append((path, out_path, n, cols, every))
        return out_path

    monkeypatch.setattr(frame_inspect, "contact_sheet", fake_contact_sheet)
    main(["inspect", "strip", str(clip), "--out", str(out), "-n", "4", "--cols", "2", "--every", "0.5s"])
    assert calls == [(str(clip), str(out), 4, 2, 0.5)]
    assert capsys.readouterr().out.strip() == str(out)


def test_strip_every_must_be_positive(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"
    with pytest.raises(SystemExit) as stop:
        main(["inspect", "strip", str(clip), "--out", str(out), "--every", "0"])
    assert stop.value.code == 2
    assert "every" in capsys.readouterr().err


def test_info_every_lists_the_sampled_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip = _file(tmp_path)
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 64, 36, 10.0, 1.0))
    main(["inspect", "info", str(clip), "--every", "0.4"])
    info = json.loads(capsys.readouterr().out)
    assert info["every_s"] == 0.4
    assert info["samples"] == [{"frame": 0, "t_s": 0.0}, {"frame": 4, "t_s": 0.4}, {"frame": 8, "t_s": 0.8}]
    assert info["truncated"] is False


def test_svg_applies_crop_zoom_and_ids(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    image, out = tmp_path / "frame.png", tmp_path / "frame.svg"
    _write_frame(image)
    main(["inspect", "svg", str(image), "--out", str(out), "--crop", "0,0,20,20", "--zoom", "2", "--ids", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["crop"] == [0, 0, 20, 20] and payload["zoom"] == 2.0 and payload["ids"] is True
    assert payload["regions"]
    markup = out.read_text()
    assert markup.startswith("<svg")
    embedded = markup.split("base64,", 1)[1].split('"', 1)[0]
    with Image.open(io.BytesIO(base64.b64decode(embedded))) as decoded:
        assert decoded.size == (10, 10)


def test_onion_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    clip, out = _file(tmp_path), tmp_path / "onion.png"
    monkeypatch.setattr(frame_inspect, "probe", lambda path, ffprobe="ffprobe": FrameSpec(path, 4, 4, 5.0, 1.0))

    def fake_extract(path: str, at_s: float, out_path: str, ffmpeg: str = "ffmpeg") -> str:
        Image.new("RGB", (4, 4)).save(out_path)
        return out_path

    monkeypatch.setattr(frame_inspect, "extract_frame", fake_extract)
    main(["inspect", "onion", str(clip), "0.5", "--out", str(out), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"command": "onion", "source": str(clip), "center_s": 0.5, "out": str(out), "n": 5}


def test_pops_prints_json_and_passes_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip = _file(tmp_path)
    result = {"path": str(clip), "fps": 10.0, "frames": 5, "count": 0, "pops": []}
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_detect(path: str, **kwargs: object) -> dict[str, object]:
        calls.append((path, kwargs))
        return result

    monkeypatch.setattr(frame_inspect, "detect_pops", fake_detect)
    main(["inspect", "pops", str(clip), "--threshold", "8", "--width", "32"])
    assert json.loads(capsys.readouterr().out) == result
    assert calls == [(str(clip), {"width": 32, "threshold": 8.0})]


def test_pops_real_clip(tiny_clip: Path) -> None:
    done = cli("inspect", "pops", str(tiny_clip))
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result["frames"] >= 1
    assert result["count"] == len(result["pops"])


def _timeline_json(tmp_path: Path) -> Path:
    from vicp.core.schemas import AudioTrack, Layer, TextSource, Timeline

    tl = Timeline(
        fps=10,
        width=64,
        height=36,
        duration_f=30,
        layers=[Layer(id="title", start_f=0, end_f=20, source=TextSource(text="Hi"))],
        audio=[AudioTrack(asset="bed.wav", role="music", duration_s=2.0)],
    )
    path = tmp_path / "tl.json"
    path.write_text(json.dumps(tl.model_dump(mode="json")))
    return path


def test_timeline_prints_a_text_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["timeline", str(_timeline_json(tmp_path))])
    out = capsys.readouterr().out
    assert "64x36 @ 10 fps" in out
    assert "30 frames (3 s), 1 scene" in out
    assert "title  [0, 20)" in out
    assert "bed.wav" in out


def test_timeline_json_matches_the_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["timeline", str(_timeline_json(tmp_path)), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["fps"] == 10 and data["size"] == [64, 36]
    assert data["duration_f"] == 30 and data["duration_s"] == 3.0
    assert data["scene_count"] == 1
    assert [layer["id"] for layer in data["layers"]] == ["title"]
    assert data["audio"][0]["asset"] == "bed.wav"


def test_timeline_missing_or_invalid_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["timeline", str(tmp_path / "gone.json")])
    assert stop.value.code == 2
    assert "file not found" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(SystemExit) as stop:
        main(["timeline", str(bad)])
    assert stop.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"fps": 0}')
    with pytest.raises(SystemExit) as stop:
        main(["timeline", str(wrong)])
    assert stop.value.code == 2


# -------------------------------------------------------------------------------------- JSON events
def _events(err: str) -> list[dict[str, object]]:
    """Parse every non-empty stderr line as one JSON event (nothing else may be there)."""
    return [json.loads(line) for line in err.splitlines() if line.strip()]


def test_json_events_report_strip_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"
    monkeypatch.setattr(frame_inspect, "contact_sheet", lambda path, out_path, n=12, cols=4: out_path)
    main(["inspect", "strip", str(clip), "--out", str(out), "--json-events"])
    captured = capsys.readouterr()
    events = _events(captured.err)
    assert [event["event"] for event in events] == ["start", "progress", "done"]
    assert {event["command"] for event in events} == {"inspect strip"}
    assert [event["progress"] for event in events] == [0.0, 0.5, 1.0]
    assert captured.out.strip() == str(out)  # stdout keeps its own output, events never mix in


def test_json_events_and_json_stay_on_separate_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"
    monkeypatch.setattr(frame_inspect, "contact_sheet", lambda path, out_path, n=12, cols=4: out_path)
    main(["inspect", "strip", str(clip), "--out", str(out), "--json", "--json-events"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)  # one JSON document on stdout
    assert payload["command"] == "strip" and payload["out"] == str(out)
    assert [event["event"] for event in _events(captured.err)] == ["start", "progress", "done"]


def test_json_events_report_an_error_and_keep_exit_code_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"

    def fail(path: str, out_path: str, n: int = 12, cols: int = 4) -> str:
        raise RuntimeError("ffmpeg executable not available: 'ffmpeg'")

    monkeypatch.setattr(frame_inspect, "contact_sheet", fail)
    with pytest.raises(SystemExit) as stop:
        main(["inspect", "strip", str(clip), "--out", str(out), "--json-events"])
    assert stop.value.code == 2
    events = _events(capsys.readouterr().err)
    assert [event["event"] for event in events] == ["start", "progress", "error"]
    assert events[-1]["data"] == {"exit_code": 2}
    assert "ffmpeg executable not available" in str(events[-1]["message"])


def test_json_events_on_a_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["inspect", "info", str(tmp_path / "gone.mp4"), "--json-events"])
    assert stop.value.code == 2
    events = _events(capsys.readouterr().err)
    assert [event["event"] for event in events] == ["start", "error"]


def test_no_events_without_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clip, out = _file(tmp_path), tmp_path / "sheet.png"
    monkeypatch.setattr(frame_inspect, "contact_sheet", lambda path, out_path, n=12, cols=4: out_path)
    main(["inspect", "strip", str(clip), "--out", str(out)])
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.strip() == str(out)


def test_timeline_emits_events(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["timeline", str(_timeline_json(tmp_path)), "--json", "--json-events"])
    captured = capsys.readouterr()
    events = _events(captured.err)
    assert [event["event"] for event in events] == ["start", "progress", "done"]
    assert {event["command"] for event in events} == {"timeline"}
    assert json.loads(captured.out)["scene_count"] == 1
