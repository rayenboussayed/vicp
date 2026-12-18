"""doctor / review_report / multicam: real-ffmpeg tests (ffmpeg-skill cluster 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import vicp.core.media.ffmpeg as ffmpeg_mod
import vicp.core.media.ffmpeg_tools as tools
from tests.conftest import FF, FP
from tests.conftest import ffmpeg as ffmpeg_run


def _info(path: Path) -> dict[str, Any]:
    return ffmpeg_mod.probe(FP, path)


def _duration(path: Path) -> float:
    return float(_info(path)["format"]["duration"])


def _has_audio(path: Path) -> bool:
    return any(s.get("codec_type") == "audio" for s in _info(path)["streams"])


def _make_clip(path: Path, *, seconds: float = 1.0, rate: int = 30) -> Path:
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=160x90:rate={rate}:duration={seconds}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={seconds}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    )
    return path


def test_doctor_reports_capabilities() -> None:
    report = tools.doctor(ffmpeg_bin=FF, ffprobe_bin=FP)
    assert report["ok"] is True and report["missing_filters"] == []
    assert report["filters"]["xfade"] is True and report["encoders"]["libx264"] is True
    assert set(report["hw_encoders"]) == set(ffmpeg_mod.HW_ENCODERS)
    assert report["ffmpeg"].startswith("ffmpeg version")


def test_doctor_missing_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg_mod, "has_filter", lambda *_a: False)
    monkeypatch.setattr(ffmpeg_mod, "has_encoder", lambda *_a: False)
    monkeypatch.setattr(ffmpeg_mod, "encoder_works", lambda *_a: False)
    report = tools.doctor(ffmpeg_bin=FF, ffprobe_bin=FP)
    assert report["ok"] is False
    assert "xfade" in report["missing_filters"]


def test_review_report_html(media: dict[str, Path]) -> None:
    html = tools.review_report(
        media["clip"],
        platform="custom",
        commands=["ffmpeg -i clip.mp4 out.mp4"],
        title="<Review & Co>",
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert html.startswith("<!doctype html>")
    assert "&lt;Review &amp; Co&gt;" in html  # escaped exactly once
    assert "Integrated:" in html and "dBTP" in html
    assert "Delivery: custom" in html and "<td>duration</td>" in html
    plain = tools.review_report(media["silent"], ffmpeg_bin=FF, ffprobe_bin=FP)
    assert "Delivery:" not in plain and "None LUFS" in plain


def test_multicam_sync_two_clips(media: dict[str, Path]) -> None:
    synced = tools.sync_cameras([media["clip"], media["clip"]], ffmpeg_bin=FF, ffprobe_bin=FP)
    assert [row["camera"] for row in synced] == [0, 1]
    assert all(abs(row["offset_s"]) < 0.01 for row in synced)
    assert all(row["confidence"] > 0.3 for row in synced)


def test_multicam_cut_switches_cameras(tmp_path: Path, media: dict[str, Path]) -> None:
    clip2 = _make_clip(tmp_path / "cam2.mp4")
    out = tools.multicam_cut(
        [media["clip"], clip2],
        [0.0, 0.0],
        [(0.0, 0.5, 0), (0.5, 1.0, 1)],
        tmp_path / "cut.mp4",
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert out["ok"] is True and out["switch_list"] == [[0.0, 0.5, 0], [0.5, 1.0, 1]]
    assert _duration(tmp_path / "cut.mp4") == pytest.approx(1.0, abs=0.15)
    assert _has_audio(tmp_path / "cut.mp4")


def test_multicam_cut_keeps_av_within_a_frame(tmp_path: Path, media: dict[str, Path]) -> None:
    clip2 = _make_clip(tmp_path / "cam2.mp4")
    switches = [(i * 0.085, (i + 1) * 0.085, i % 2) for i in range(11)]
    out = tools.multicam_cut(
        [media["clip"], clip2],
        [0.0, 0.0],
        switches,
        tmp_path / "drift.mp4",
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert out["ok"] is True
    streams = {s["codec_type"]: float(s["duration"]) for s in _info(tmp_path / "drift.mp4")["streams"]}
    # Both streams are cut on one cumulative frame grid; the residual is AAC
    # priming plus at most one frame, and must not grow with the number of cuts.
    assert abs(streams["audio"] - streams["video"]) < 0.05


def test_camera_time_and_drifted_multicam(tmp_path: Path, media: dict[str, Path]) -> None:
    # A delayed camera shows reference content later, so reference time maps forward.
    assert tools.camera_time(10.0, 2.0) == pytest.approx(12.0)
    assert tools.camera_time(10.0, 2.0, 0.001) == pytest.approx(12.01)  # a faster clock adds drift

    synced = tools.sync_cameras([media["clip"], media["clip"]], windows=0.2, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert all(abs(row["drift_slope"]) < 1e-3 for row in synced)  # identical clocks: no drift
    assert [row["drift_intercept_s"] for row in synced] == pytest.approx([row["offset_s"] for row in synced])

    clip2 = _make_clip(tmp_path / "cam2.mp4")
    out = tools.multicam_cut(
        [media["clip"], clip2],
        [0.0, 0.0],
        [(0.0, 0.5, 0), (0.5, 1.0, 1)],
        tmp_path / "drifted.mp4",
        drifts=[0.0, 0.001],
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert out["ok"] is True
    with pytest.raises(ValueError, match="greater than -1"):
        tools.multicam_cut(
            [media["clip"]],
            [0.0],
            [(0.0, 0.5, 0)],
            tmp_path / "backwards.mp4",
            drifts=[-2.0],
            ffmpeg_bin=FF,
            ffprobe_bin=FP,
        )
    with pytest.raises(ValueError, match="maps outside"):
        tools.multicam_cut(
            [media["clip"]],
            [-2.0],  # the segment starts before this camera's timeline
            [(0.0, 0.5, 0)],
            tmp_path / "outside.mp4",
            ffmpeg_bin=FF,
            ffprobe_bin=FP,
        )


def test_multicam_validation(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tmp_path / "x.mp4"
    with pytest.raises(ValueError, match="at least two cameras"):
        tools.sync_cameras([media["clip"]], ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="out of range"):
        tools.sync_cameras([media["clip"], media["clip"]], reference_index=5, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="max_offset_s"):
        tools.sync_cameras([media["clip"], media["clip"]], max_offset_s=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="windows"):
        tools.sync_cameras([media["clip"], media["clip"]], windows=-1, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="one entry per camera"):
        tools.multicam_cut([media["clip"]], [0.0], [(0.0, 0.5, 0)], out, drifts=[], ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="no audio"):
        tools.sync_cameras([media["clip"], media["silent"]], ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="at least one camera"):
        tools.multicam_cut([], [], [(0.0, 1.0, 0)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="one entry per camera"):
        tools.multicam_cut([media["clip"]], [], [(0.0, 1.0, 0)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="switch_list is empty"):
        tools.multicam_cut([media["clip"]], [0.0], [], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="invalid switch row"):
        tools.multicam_cut([media["clip"]], [0.0], [(0.5, 0.5, 0)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="sorted"):
        tools.multicam_cut([media["clip"]], [0.0], [(0.5, 0.8, 0), (0.2, 0.4, 0)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="out of range"):
        tools.multicam_cut([media["clip"]], [0.0], [(0.0, 0.5, 3)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="past its duration"):
        tools.multicam_cut([media["clip"]], [0.0], [(0.0, 9.0, 0)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    # A camera without audio gets a silent segment in the mix.
    silent_mix = tools.multicam_cut(
        [media["clip"], media["silent"]],
        [0.0, 0.0],
        [(0.0, 0.4, 0), (0.4, 0.8, 1)],
        tmp_path / "mix.mp4",
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert silent_mix["ok"] is True and _has_audio(tmp_path / "mix.mp4")


def test_multicam_cut_all_silent(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tools.multicam_cut(
        [media["silent"], media["silent"]],
        [0.0, 0.0],
        [(0.0, 0.4, 0), (0.4, 0.8, 1)],
        tmp_path / "silent.mp4",
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert out["ok"] is True
    assert not _has_audio(tmp_path / "silent.mp4")  # no audio inputs -> video-only mix


def test_encoder_names_probe_failures(tmp_path: Path) -> None:
    assert ffmpeg_mod._encoder_names(str(tmp_path / "missing-binary")) == frozenset()  # OSError
    failing = tmp_path / "failing-ffmpeg"
    failing.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    failing.chmod(0o755)
    assert ffmpeg_mod._encoder_names(str(failing)) == frozenset()  # non-zero exit


def _stream_durations(path: Path) -> dict[str, float]:
    return {s["codec_type"]: float(s["duration"]) for s in _info(path)["streams"]}


def test_multicam_mixed_fps_does_not_accumulate(tmp_path: Path, media: dict[str, Path]) -> None:
    slow = _make_clip(tmp_path / "cam24.mp4", rate=24)  # a camera on a different frame grid
    switches = [(i * 0.1, (i + 1) * 0.1, i % 2) for i in range(10)]
    out = tools.multicam_cut(
        [media["clip"], slow], [0.0, 0.0], switches, tmp_path / "mix.mp4", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert out["ok"] is True
    streams = _stream_durations(tmp_path / "mix.mp4")
    # Each segment is padded to its exact frame count, so ten cuts cannot drift.
    assert abs(streams["audio"] - streams["video"]) < 0.05


def test_multicam_sub_frame_rows_do_not_inflate(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tools.multicam_cut(
        [media["clip"]],
        [0.0],
        [(0.0, 0.01, 0), (0.01, 0.5, 0)],
        tmp_path / "sub.mp4",
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert out["ok"] is True
    streams = _stream_durations(tmp_path / "sub.mp4")
    assert streams["video"] == pytest.approx(0.5, abs=0.05)  # no min-one-frame inflation
    assert abs(streams["audio"] - streams["video"]) < 0.05
    with pytest.raises(ValueError, match="no switch row spans a whole frame"):
        tools.multicam_cut([media["clip"]], [0.0], [(0.0, 0.01, 0)], tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
