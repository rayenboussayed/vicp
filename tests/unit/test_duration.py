"""Tests for the duration kinds."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from vicp.core.duration import (
    AudioTimestamp,
    Duration,
    add,
    add_ts,
    auto,
    compare,
    duration_of_audio,
    eof,
    frame,
    frames,
    from_audio,
    from_dict,
    from_video,
    probe_duration,
    resolve,
    resolve_media,
    resolve_ts,
    second,
    seconds,
    sub,
    time,
    to_dict,
    to_frames,
)

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffprobe = pytest.mark.skipif(FFPROBE is None, reason="ffprobe not installed")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="ffmpeg/ffprobe not installed")


def _make_video(path: Path) -> None:
    assert FFMPEG is not None
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=10:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def _make_wav(path: Path, seconds: float = 1.0, rate: int = 8000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


def _facts(*, video: bool = False, audio: bool = False, duration_s: float = 2.0) -> dict[str, Any]:
    """Fake source_media.probe facts for the no-ffmpeg paths."""
    return {
        "path": "media.mp4",
        "ok": True,
        "duration_s": duration_s,
        "size_bytes": 1,
        "format": "mp4",
        "video": {"width": 2, "height": 2, "codec": "h264", "fps": "30/1"} if video else None,
        "audio": {"codec": "aac", "channels": 2, "sample_rate": 48000} if audio else None,
    }


def test_seconds_constructor() -> None:
    d = seconds(2.5)
    assert d.kind == "seconds"
    assert d.value == pytest.approx(2.5)


def test_frames_constructor_converts_to_seconds() -> None:
    d = frames(60, 30)
    assert d.kind == "frames"
    assert d.value == pytest.approx(2.0)


@pytest.mark.parametrize("bad_fps", [0.0, -30.0])
def test_frames_constructor_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        frames(30, bad_fps)


def test_media_constructors() -> None:
    audio = from_audio(12.5)
    assert audio.kind == "from_audio"
    assert audio.value == pytest.approx(12.5)

    video = from_video(8.0)
    assert video.kind == "from_video"
    assert video.value == pytest.approx(8.0)

    inferred = auto()
    assert inferred.kind == "auto"
    assert inferred.value == 0.0


def test_resolve_seconds_ignores_context() -> None:
    assert resolve(seconds(1.5), fps=30) == pytest.approx(1.5)
    assert resolve(seconds(1.5), fps=24, audio_s=9.0, video_s=9.0, scene_total_s=9.0) == pytest.approx(1.5)


def test_resolve_frames_uses_fps_baked_at_construction() -> None:
    # frames(45, 30) is 1.5 s no matter which timeline fps it is resolved at.
    assert resolve(frames(45, 30), fps=60) == pytest.approx(1.5)


def test_resolve_from_audio_uses_stored_length() -> None:
    assert resolve(from_audio(4.0), fps=30) == pytest.approx(4.0)


def test_resolve_from_audio_context_overrides_stored_length() -> None:
    assert resolve(from_audio(4.0), fps=30, audio_s=5.5) == pytest.approx(5.5)


def test_resolve_from_video_stored_and_context() -> None:
    assert resolve(from_video(2.0), fps=30) == pytest.approx(2.0)
    assert resolve(from_video(2.0), fps=30, video_s=3.25) == pytest.approx(3.25)


def test_resolve_auto_uses_scene_total() -> None:
    assert resolve(auto(), fps=30, scene_total_s=12.0) == pytest.approx(12.0)


def test_resolve_auto_without_scenes_raises() -> None:
    with pytest.raises(ValueError, match="scene_total_s"):
        resolve(auto(), fps=30)


@pytest.mark.parametrize("d", [from_audio(0.0), from_video(0.0), from_audio(-2.0), from_video(-2.0)])
def test_resolve_media_without_length_raises(d: Duration) -> None:
    with pytest.raises(ValueError, match="positive"):
        resolve(d, fps=30)


@pytest.mark.parametrize("bad_fps", [0.0, -1.0])
def test_resolve_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        resolve(seconds(1.0), fps=bad_fps)


def test_resolve_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="unknown duration kind"):
        resolve(Duration(kind="weeks", value=1.0), fps=30)


@needs_ffmpeg
def test_probe_duration_video(tmp_path: Path) -> None:
    out = tmp_path / "tiny.mp4"
    _make_video(out)
    assert FFPROBE is not None
    d = probe_duration(str(out), ffprobe=FFPROBE)
    assert d.kind == "from_video"
    assert d.value == pytest.approx(1.0, abs=0.2)


@needs_ffprobe
def test_probe_duration_audio(tmp_path: Path) -> None:
    out = tmp_path / "tone.wav"
    _make_wav(out)
    d = probe_duration(str(out))
    assert d.kind == "from_audio"
    assert d.value == pytest.approx(1.0, abs=0.1)


def test_probe_duration_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="probe duration"):
        probe_duration(str(tmp_path / "missing.mp4"))


def test_probe_duration_unreadable_without_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vicp.core.source_media.probe", lambda path, ffprobe=None: {"path": path, "ok": False})
    with pytest.raises(ValueError, match="probe duration"):
        probe_duration("broken.mp4")


def test_probe_duration_no_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vicp.core.source_media.probe", lambda path, ffprobe=None: _facts())
    with pytest.raises(ValueError, match="stream"):
        probe_duration("empty.mp4")


def test_probe_duration_video_without_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vicp.core.source_media.probe", lambda path, ffprobe=None: _facts(video=True, duration_s=2.5))
    assert probe_duration("clip.mp4") == from_video(2.5)


def test_probe_duration_audio_without_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vicp.core.source_media.probe", lambda path, ffprobe=None: _facts(audio=True, duration_s=3.5))
    assert probe_duration("tone.wav") == from_audio(3.5)


def test_resolve_media_uses_stored_lengths() -> None:
    # Positive stored lengths resolve without touching the file.
    assert resolve_media(from_audio(4.0), "missing.wav", fps=30) == pytest.approx(4.0)
    assert resolve_media(from_video(2.0), "missing.mp4", fps=30) == pytest.approx(2.0)
    assert resolve_media(seconds(1.5), "missing.mp4", fps=30) == pytest.approx(1.5)


def test_resolve_media_probes_missing_video_length(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vicp.core.source_media.probe", lambda path, ffprobe=None: _facts(video=True, duration_s=7.5))
    assert resolve_media(from_video(0.0), "clip.mp4", fps=30) == pytest.approx(7.5)


def test_resolve_media_probes_missing_audio_length(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vicp.core.source_media.probe", lambda path, ffprobe=None: _facts(audio=True, duration_s=3.5))
    assert resolve_media(from_audio(-1.0), "tone.wav", fps=30) == pytest.approx(3.5)


@needs_ffmpeg
def test_resolve_media_probes_a_real_file(tmp_path: Path) -> None:
    out = tmp_path / "tiny.mp4"
    _make_video(out)
    assert resolve_media(from_video(0.0), str(out), fps=30) == pytest.approx(1.0, abs=0.2)


def test_resolve_media_rejects_bad_fps() -> None:
    with pytest.raises(ValueError, match="fps"):
        resolve_media(from_audio(1.0), "missing.wav", fps=0.0)


def test_resolve_media_auto_without_scenes_raises() -> None:
    with pytest.raises(ValueError, match="scene_total_s"):
        resolve_media(auto(), "missing.mp4", fps=30)


def test_add_same_kind_keeps_kind() -> None:
    total = add(frames(30, 30), frames(15, 30))
    assert total.kind == "frames"
    assert total.value == pytest.approx(1.5)


def test_add_seconds() -> None:
    total = add(seconds(1.0), seconds(2.5))
    assert total.kind == "seconds"
    assert total.value == pytest.approx(3.5)


def test_add_mixed_kinds_becomes_seconds() -> None:
    total = add(frames(30, 30), seconds(0.5))
    assert total.kind == "seconds"
    assert total.value == pytest.approx(1.5)


def test_sub_same_kind_keeps_kind() -> None:
    diff = sub(from_audio(5.0), from_audio(2.0))
    assert diff.kind == "from_audio"
    assert diff.value == pytest.approx(3.0)


def test_sub_mixed_kinds_becomes_seconds() -> None:
    diff = sub(seconds(2.0), frames(30, 30))
    assert diff.kind == "seconds"
    assert diff.value == pytest.approx(1.0)


def test_to_frames_seconds() -> None:
    assert to_frames(seconds(1.0), 30) == 30
    assert to_frames(seconds(0.5), 24) == 12


def test_to_frames_rounds_to_nearest() -> None:
    assert to_frames(seconds(1.0 / 3), 30) == 10


def test_to_frames_frames_kind() -> None:
    assert to_frames(frames(7, 30), 30) == 7
    # 30 frames at 30 fps is one second, i.e. 60 frames on a 60 fps timeline.
    assert to_frames(frames(30, 30), 60) == 60


def test_to_frames_media_uses_stored_length() -> None:
    assert to_frames(from_audio(1.5), 30) == 45


def test_to_frames_auto_without_scenes_raises() -> None:
    with pytest.raises(ValueError, match="scene_total_s"):
        to_frames(auto(), 30)


@pytest.mark.parametrize("bad_fps", [0.0, -24.0])
def test_to_frames_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        to_frames(seconds(1.0), bad_fps)


@pytest.mark.parametrize("d", [seconds(1.25), frames(45, 30), from_audio(9.0), from_video(3.5), auto()])
def test_dict_round_trip(d: Duration) -> None:
    data = to_dict(d)
    assert data == {"kind": d.kind, "value": d.value}
    assert from_dict(data) == d


def test_from_dict_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown duration kind"):
        from_dict({"kind": "weeks", "value": 1.0})


@pytest.mark.parametrize("value", ["1.0", None, True, [1.0]])
def test_from_dict_rejects_non_numeric_value(value: object) -> None:
    with pytest.raises(ValueError, match="number"):
        from_dict({"kind": "seconds", "value": value})


def test_from_dict_rejects_missing_value() -> None:
    with pytest.raises(ValueError, match="number"):
        from_dict({"kind": "seconds"})


def test_audio_timestamp_constructors() -> None:
    assert second(2.5) == AudioTimestamp(kind="second", value=2.5)
    assert frame(45, 30) == AudioTimestamp(kind="frame", value=45.0)
    assert time(90.0) == AudioTimestamp(kind="time", value=90.0)
    assert eof() == AudioTimestamp(kind="eof", value=0.0)
    assert duration_of_audio() == AudioTimestamp(kind="duration_of_audio", value=0.0)


@pytest.mark.parametrize("bad_fps", [0.0, -30.0])
def test_frame_timestamp_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        frame(30, bad_fps)


def test_resolve_ts_second_and_time_ignore_fps() -> None:
    assert resolve_ts(second(1.5), fps=30) == pytest.approx(1.5)
    assert resolve_ts(time(90.0), fps=24) == pytest.approx(90.0)


def test_resolve_ts_frame_uses_timeline_fps() -> None:
    ts = frame(45, 30)
    assert resolve_ts(ts, fps=30) == pytest.approx(1.5)
    # The frame count is kept, so another timeline places the same timestamp differently.
    assert resolve_ts(ts, fps=60) == pytest.approx(0.75)


@pytest.mark.parametrize("ts", [eof(), duration_of_audio()])
def test_resolve_ts_audio_kinds_need_context(ts: AudioTimestamp) -> None:
    assert resolve_ts(ts, fps=30, audio_duration_s=12.5) == pytest.approx(12.5)
    with pytest.raises(ValueError, match="audio_duration_s"):
        resolve_ts(ts, fps=30)


@pytest.mark.parametrize("bad_fps", [0.0, -1.0])
def test_resolve_ts_rejects_bad_fps(bad_fps: float) -> None:
    with pytest.raises(ValueError, match="fps"):
        resolve_ts(second(1.0), fps=bad_fps)


def test_resolve_ts_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="unknown timestamp kind"):
        resolve_ts(AudioTimestamp(kind="weeks", value=1.0), fps=30)


def test_compare_resolves_both_timestamps() -> None:
    assert compare(second(1.0), frame(30, 30), fps=30) == 0
    assert compare(second(1.0), frame(31, 30), fps=30) == -1
    assert compare(frame(31, 30), second(1.0), fps=30) == 1


def test_compare_with_audio_context() -> None:
    assert compare(eof(), second(12.5), fps=30, audio_duration_s=12.5) == 0
    assert compare(duration_of_audio(), second(1.0), fps=30, audio_duration_s=12.5) == 1


def test_compare_without_audio_context_raises() -> None:
    with pytest.raises(ValueError, match="audio_duration_s"):
        compare(eof(), second(1.0), fps=30)


def test_add_ts_returns_second_timestamp() -> None:
    total = add_ts(second(1.0), frame(30, 30), fps=30)
    assert total.kind == "second"
    assert total.value == pytest.approx(2.0)


def test_add_ts_with_audio_context() -> None:
    total = add_ts(eof(), second(0.5), fps=30, audio_duration_s=4.0)
    assert total == second(4.5)


def test_add_ts_without_audio_context_raises() -> None:
    with pytest.raises(ValueError, match="audio_duration_s"):
        add_ts(eof(), second(1.0), fps=30)


@pytest.mark.parametrize("ts", [second(1.25), frame(45, 30), time(90.0), eof(), duration_of_audio()])
def test_timestamp_dict_round_trip(ts: AudioTimestamp) -> None:
    data = to_dict(ts)
    assert data == {"kind": ts.kind, "value": ts.value}
    assert from_dict(data) == ts


def test_from_dict_still_returns_durations() -> None:
    d = from_dict(to_dict(seconds(2.0)))
    assert isinstance(d, Duration)
    assert d == seconds(2.0)
