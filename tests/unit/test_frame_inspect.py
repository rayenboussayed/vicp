"""Frame inspection: strip/onion planning, probe, frame pull, contact sheet and ebur128 parsing."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from vicp.core import frame_inspect
from vicp.core.frame_inspect import (
    FrameSpec,
    audio_analyze,
    contact_sheet,
    extract_frame,
    onion_times,
    probe,
    strip_times,
)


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
