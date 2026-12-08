"""The ``vicp inspect`` command line: real runs on a tiny clip, option parsing with fakes."""

from __future__ import annotations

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
