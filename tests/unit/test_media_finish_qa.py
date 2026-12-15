"""Real-ffmpeg tests for the finish/QA media modules not covered by the happy-path suites.

Covers ``core.media.finish``, ``core.silence_cutter``, ``core.source_media``,
``core.visual_qa``, ``core.self_review``, ``core.media.lut``,
``core.media.ffmpeg.probe`` (unstatable path) and the compositor branches that
are reachable without skia/thorvg (pure source-time/lottie helpers, video
loop/reverse frames, zero-radius particles, non-audio idle).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

import numpy as np
import pytest
from PIL import Image

import vicp.core.self_review as self_review_mod
import vicp.core.silence_cutter as silence_mod
import vicp.core.visual_qa as visual_qa_mod
from tests.conftest import FP
from tests.conftest import ffmpeg as ffmpeg_run
from vicp.core.config import skia_available
from vicp.core.delivery_promise import DeliveryPromise, PromiseType
from vicp.core.media import ffmpeg as media_ffmpeg
from vicp.core.media import finish as finish_mod
from vicp.core.media.compositor import (
    Compositor,
    _LottieEntry,
    _thorvg_new,
    _thorvg_number,
    _thorvg_size,
)
from vicp.core.media.finish import apply_audio_mix, apply_reframe, apply_silence_cut
from vicp.core.media.lut import apply_cube, load_cube
from vicp.core.reframe import plan_reframe
from vicp.core.schemas import LottieSource, Timeline
from vicp.core.self_review import self_review
from vicp.core.silence_cutter import cut_plan, detect_silence
from vicp.core.source_media import planning_implications, probe
from vicp.core.visual_qa import visual_qa

THORVG_AVAILABLE = (
    importlib.util.find_spec("thorvg_python") is not None or importlib.util.find_spec("thorvg") is not None
)


def _video_stream(info: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in info["streams"] if s.get("codec_type") == "video")


def _black_video(path: Path) -> Path:
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        "color=black:size=160x90:rate=30:duration=1",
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
        str(path),
    )
    return path


def _mixed_wav(path: Path) -> Path:
    """Tone (0.6 s) + silence (0.8 s) + tone (0.6 s) wav, built from lavfi segments."""
    parts: list[Path] = []
    specs = (
        ("tone_a.wav", "sine=frequency=440:duration=0.6", None),
        ("silence_mid.wav", "anullsrc=r=48000:cl=mono", "0.8"),
        ("tone_b.wav", "sine=frequency=440:duration=0.6", None),
    )
    for name, lavfi, extra_t in specs:
        seg = path.parent / name
        args = ["-f", "lavfi", "-i", lavfi]
        if extra_t is not None:
            args += ["-t", extra_t]
        args += ["-ar", "48000", "-ac", "1", str(seg)]
        ffmpeg_run(*args)
        parts.append(seg)
    listing = path.parent / "mixed-list.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
    ffmpeg_run("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(path))
    return path


def _boom(*args: object, **kwargs: object) -> NoReturn:
    raise OSError("boom")


# -------------------------------------------------------------------------------------- finish.py


def test_finish_reframe_happy_path(media: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "reframed.mp4"
    plan = plan_reframe(160, 90, 90, 90)
    result = apply_reframe(media["clip"], out, plan.ffmpeg_crop())
    assert result["ok"] is True and result["returncode"] == 0
    assert out.exists() and out.stat().st_size > 0
    info = media_ffmpeg.probe(FP, out)
    video = _video_stream(info)
    assert (video["width"], video["height"]) == (90, 90)
    assert any(s.get("codec_type") == "audio" for s in info["streams"])


def test_finish_silence_cut_happy_path(media: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "cut.mp4"
    result = apply_silence_cut(media["clip"], out, [(0.0, 0.5), (0.5, 1.0)])
    assert result["ok"] is True and result["returncode"] == 0
    assert out.exists() and out.stat().st_size > 0
    info = media_ffmpeg.probe(FP, out)
    assert (_video_stream(info)["width"], _video_stream(info)["height"]) == (160, 90)
    assert float(info["format"]["duration"]) == pytest.approx(1.0, abs=0.15)


def test_silence_cut_silent_input_zero_ranges_and_bad_probe(media: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "silent-cut.mp4"
    result = apply_silence_cut(media["silent"], out, [(0.0, 0.5), (0.5, 1.0)], ffprobe_bin=FP)
    assert result["ok"] is True and out.exists()
    assert not any(stream.get("codec_type") == "audio" for stream in media_ffmpeg.probe(FP, out)["streams"])
    # Zero-length ranges are dropped; all-empty means nothing to keep.
    assert apply_silence_cut(media["clip"], tmp_path / "z.mp4", [(0.5, 0.5)]) == {
        "ok": False,
        "error": "no kept ranges",
    }
    # A broken probe surfaces instead of guessing.
    bad = apply_silence_cut(media["clip"], tmp_path / "b.mp4", [(0.0, 0.5)], ffprobe_bin="/nonexistent/ffprobe")
    assert bad["ok"] is False and "ffprobe failed" in bad["error"]


def test_finish_audio_mix_happy_path(media: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "mixed.mp4"
    result = apply_audio_mix(media["clip"], [(str(media["tone"]), -3.0), (str(media["tone"]), 0.0)], out)
    assert result["ok"] is True and result["returncode"] == 0
    assert out.exists() and out.stat().st_size > 0
    info = media_ffmpeg.probe(FP, out)
    assert (_video_stream(info)["width"], _video_stream(info)["height"]) == (160, 90)
    assert any(s.get("codec_type") == "audio" for s in info["streams"])


def test_audio_mix_keeps_gains_and_shortest(
    media: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.core.media import finish as finish_mod

    captured: list[list[str]] = []
    real_run = finish_mod.subprocess.run

    def spy(args: list[str], **kwargs: object) -> object:
        captured.append(list(args))
        return real_run(args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(finish_mod.subprocess, "run", spy)
    result = apply_audio_mix(media["clip"], [(str(media["tone"]), -3.0), (str(media["tone"]), 0.0)], tmp_path / "m.mp4")
    assert result["ok"] is True
    command = captured[-1]
    assert any("normalize=0" in part for part in command)  # requested gains are honoured
    assert "-shortest" in command  # the sound never outlasts the picture
    assert any("volume=-3.0dB" in part for part in command)


def test_finish_uses_the_given_ffmpeg_binary(media: dict[str, Path], tmp_path: Path) -> None:
    from vicp.core.silence_cutter import detect_silence

    plan = plan_reframe(160, 90, 90, 90)
    result = apply_reframe(media["clip"], tmp_path / "out.mp4", plan.ffmpeg_crop(), "/nonexistent/ffmpeg")
    assert result["ok"] is False and "error" in result
    assert detect_silence(media["clip"], ffmpeg_bin="/nonexistent/ffmpeg") == []


def test_finish_missing_inputs(media: dict[str, Path], tmp_path: Path) -> None:
    missing = tmp_path / "gone.mp4"
    out = tmp_path / "out.mp4"
    reframe = apply_reframe(missing, out, "crop=80:90:0:0")
    cut = apply_silence_cut(missing, out, [(0.0, 0.5)])
    mix = apply_audio_mix(missing, [(str(media["tone"]), 0.0)], out)
    for result in (reframe, cut, mix):
        assert result["ok"] is False and result["returncode"] != 0
        assert "No such file" in result["stderr"] or "Error opening input" in result["stderr"]


def test_finish_empty_inputs() -> None:
    assert apply_silence_cut("ignored.mp4", "out.mp4", []) == {"ok": False, "error": "no kept ranges"}
    assert apply_audio_mix("ignored.mp4", [], "out.mp4") == {"ok": False, "error": "no tracks"}


def test_finish_without_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(finish_mod, "_ffmpeg", lambda *_args: None)
    assert apply_reframe("in.mp4", "out.mp4", "crop=1:1:0:0") == {"ok": False, "error": "ffmpeg not found"}
    assert apply_silence_cut("in.mp4", "out.mp4", [(0.0, 1.0)]) == {"ok": False, "error": "ffmpeg not found"}
    assert apply_audio_mix("in.mp4", [("a.wav", 0.0)], "out.mp4") == {"ok": False, "error": "ffmpeg not found"}


def test_finish_subprocess_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(finish_mod.subprocess, "run", _boom)
    assert apply_reframe("in.mp4", "out.mp4", "crop=1:1:0:0") == {"ok": False, "error": "boom"}
    assert apply_silence_cut("in.mp4", "out.mp4", [(0.0, 1.0)]) == {"ok": False, "error": "boom"}
    assert apply_audio_mix("in.mp4", [("a.wav", 0.0)], "out.mp4") == {"ok": False, "error": "boom"}


# -------------------------------------------------------------------------------------- silence_cutter.py


def test_detect_silence_tone_silence_and_missing(media: dict[str, Path], tmp_path: Path) -> None:
    assert detect_silence(media["tone"]) == []
    silence = detect_silence(media["silence"])
    assert len(silence) == 1
    assert silence[0]["start"] == pytest.approx(0.0, abs=0.05)
    assert silence[0]["end"] == pytest.approx(1.0, abs=0.1)
    assert detect_silence(tmp_path / "gone.wav") == []
    # A video with a constant tone as its soundtrack has no silence either.
    assert detect_silence(media["clip"]) == []


def test_detect_silence_mixed_tone_silence_tone(tmp_path: Path) -> None:
    mixed = _mixed_wav(tmp_path / "mixed.wav")
    intervals = detect_silence(mixed)
    assert len(intervals) == 1
    assert intervals[0]["start"] == pytest.approx(0.6, abs=0.06)
    assert intervals[0]["end"] == pytest.approx(1.4, abs=0.06)
    kept = cut_plan(intervals, 2.0)
    assert len(kept) == 2
    assert kept[0][0] == pytest.approx(0.0, abs=0.06) and kept[0][1] == pytest.approx(0.6, abs=0.06)
    assert kept[1][0] == pytest.approx(1.4, abs=0.06) and kept[1][1] == pytest.approx(2.0, abs=0.06)


def test_detect_silence_ffmpeg_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(silence_mod.shutil, "which", lambda _name: None)
    assert detect_silence("anything.wav") == []


def test_detect_silence_subprocess_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(silence_mod.subprocess, "run", _boom)
    assert detect_silence("anything.wav") == []


def test_detect_silence_parser_skips_malformed_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = "\n".join(
        [
            "[x] silence_start: not-a-number",
            "[x] silence_start:",
            "[x] silence_start: 1.25 trailing",
            "[x] silence_end: nope",
            "[x] silence_end: 2.5",
            "[x] silence_end: 9.9",
            "[x] silence_start: 3.0",
            "[x] silence_end:",
        ]
    )

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr=stderr)

    monkeypatch.setattr(silence_mod.subprocess, "run", fake_run)
    assert detect_silence("synthetic.wav") == [{"start": 1.25, "end": 2.5}]


def test_cut_plan_branches() -> None:
    assert cut_plan([], 2.0) == [(0.0, 2.0)]
    assert cut_plan([], 0.0) == [] and cut_plan([], -1.0) == []
    # Silence starting at 0 and running to the end: nothing is kept (both skip branches).
    assert cut_plan([{"start": 0.0, "end": 2.0}], 2.0) == []
    # Unsorted intervals are sorted before inversion.
    assert cut_plan([{"start": 2.0, "end": 3.0}, {"start": 0.0, "end": 1.0}], 4.0) == [(1.0, 2.0), (3.0, 4.0)]
    # Missing "end" defaults to "start".
    assert cut_plan([{"start": 1.0}], 2.0) == [(0.0, 1.0), (1.0, 2.0)]
    # Segments of at most 0.05 s are dropped from the plan.
    assert cut_plan([{"start": 0.0, "end": 1.0}, {"start": 1.02, "end": 2.0}], 3.0) == [(2.0, 3.0)]
    assert cut_plan([{"start": 0.5, "end": 1.0}], 1.0) == [(0.0, 0.5)]


# -------------------------------------------------------------------------------------- source_media.py


def test_source_probe_clip_and_silent(media: dict[str, Path]) -> None:
    clip = probe(media["clip"])
    assert clip["ok"] is True and str(media["clip"]) == clip["path"]
    assert clip["duration_s"] == pytest.approx(1.0, abs=0.1)
    assert clip["size_bytes"] > 0
    assert clip["video"] == {"width": 160, "height": 90, "codec": "h264", "fps": "30/1"}
    assert clip["audio"]["codec"] == "aac" and clip["audio"]["sample_rate"]
    notes = planning_implications(clip)
    assert "landscape source; reframe needed for vertical delivery" in notes
    assert "very short clip; use as cutaway only" in notes

    silent = probe(media["silent"])
    assert silent["ok"] is True and silent["audio"] is None
    assert "no audio stream; needs separate VO/music" in planning_implications(silent)


def test_source_probe_audio_only_and_missing(media: dict[str, Path], tmp_path: Path) -> None:
    tone = probe(media["tone"])
    assert tone["ok"] is True and tone["video"] is None
    assert tone["audio"]["codec"] == "pcm_s16le"
    assert "no video stream; treat as audio-only" in planning_implications(tone)

    missing = probe(tmp_path / "gone.mp4")
    assert missing == {"path": str(tmp_path / "gone.mp4"), "ok": False}
    assert planning_implications(missing) == ["unreadable media; verify file"]
    # A corrupt (non-media) file is unreadable to ffprobe too.
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    assert probe(bad)["ok"] is False


def test_planning_implications_variants() -> None:
    audio = {"codec": "aac", "channels": 1, "sample_rate": "48000"}

    def notes(video: Any, aud: Any, duration: float) -> list[str]:
        return planning_implications({"ok": True, "video": video, "audio": aud, "duration_s": duration})

    assert "portrait source; suitable for vertical delivery" in notes({"width": 90, "height": 160}, audio, 10.0)
    square = notes({"width": 100, "height": 100}, audio, 10.0)
    assert not any("source;" in n for n in square)
    assert notes({"width": 0, "height": 0}, audio, 10.0) == []
    assert "no video stream; treat as audio-only" in notes(None, audio, 10.0)
    assert "no audio stream; needs separate VO/music" in notes({"width": 160, "height": 90}, None, 10.0)
    assert "very short clip; use as cutaway only" in notes({"width": 160, "height": 90}, audio, 2.9)
    assert notes({"width": 160, "height": 90}, audio, 3.0) == ["landscape source; reframe needed for vertical delivery"]
    assert "long clip; consider clip-factory mining" in notes({"width": 160, "height": 90}, audio, 301.0)
    assert "long clip; consider clip-factory mining" not in notes({"width": 160, "height": 90}, audio, 300.0)
    assert notes({"width": 160, "height": 90}, audio, 0.0) == ["landscape source; reframe needed for vertical delivery"]


# -------------------------------------------------------------------------------------- visual_qa.py


def test_visual_qa_clip_ok(media: dict[str, Path]) -> None:
    result = visual_qa(media["clip"])
    assert result.ok is True and result.issues == []
    assert result.frame_count == 30
    silent = visual_qa(media["silent"])
    assert silent.ok is True and silent.frame_count == 30


def test_visual_qa_black_audio_only_corrupt_and_missing(media: dict[str, Path], tmp_path: Path) -> None:
    black = visual_qa(_black_video(tmp_path / "black.mp4"))
    assert black.ok is False and "black frames detected" in black.issues
    # An audio-only file has no video stream to check.
    tone = visual_qa(media["tone"])
    assert tone.ok is False and tone.issues == ["no video stream"]
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    corrupt = visual_qa(bad)
    assert corrupt.ok is False and "no video stream" in corrupt.issues
    missing = visual_qa(tmp_path / "gone.mp4")
    assert missing.ok is False and missing.issues == ["file not found"] and missing.frame_count == 0


def test_visual_qa_ffprobe_missing(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(visual_qa_mod.shutil, "which", lambda _name: None)
    result = visual_qa(media["clip"])
    assert result.ok is False and result.issues == ["ffprobe not found"]


def test_visual_qa_ffmpeg_missing_still_probes(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(visual_qa_mod.shutil, "which", lambda name: FP if name == "ffprobe" else None)
    result = visual_qa(media["clip"])
    assert result.ok is True and result.frame_count == 30


def test_visual_qa_probe_parsing_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "clip.mp4"
    target.write_bytes(b"synthetic")
    mode = "zero-dims"

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[0].endswith("ffprobe"):
            if mode == "bad-json":
                return subprocess.CompletedProcess(args=args, returncode=0, stdout="not json", stderr="")
            info = {
                "streams": [
                    {"codec_type": "video", "width": 0, "height": 90, "nb_frames": "12"},
                    {"codec_type": "audio"},
                ]
            }
            return subprocess.CompletedProcess(args=args, returncode=0, stdout=json.dumps(info), stderr="")
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(visual_qa_mod.subprocess, "run", fake_run)
    invalid = visual_qa(target)
    assert invalid.ok is False and invalid.issues == ["invalid dimensions"] and invalid.frame_count == 12
    mode = "bad-json"
    broken = visual_qa(target)
    assert broken.ok is False and broken.issues and "Expecting value" in broken.issues[0]


def test_visual_qa_blackdetect_failure_is_best_effort(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "ffprobe" in args[0]:
            return real_run(args, **kwargs)  # type: ignore[return-value]
        raise OSError("boom")

    monkeypatch.setattr(visual_qa_mod.subprocess, "run", fake_run)
    result = visual_qa(media["clip"])
    assert result.ok is True and result.issues == []


# -------------------------------------------------------------------------------------- self_review.py


def test_self_review_clip_ok_subtitles_and_duration(media: dict[str, Path]) -> None:
    ok = self_review(media["clip"], has_subtitles=True)
    assert ok.ok is True and ok.issues == [] and ok.subtitle_present is True
    assert ok.ffprobe["streams"] and float(ok.ffprobe["format"]["duration"]) == pytest.approx(1.0, abs=0.1)

    no_subs = self_review(media["clip"])
    # Subtitles are only an issue when required; otherwise informational.
    assert no_subs.ok is True and no_subs.issues == [] and no_subs.subtitle_present is False
    required = self_review(media["clip"], require_subtitles=True)
    assert required.ok is False and required.issues == ["subtitles missing"]
    assert ok.frame_count == 30 and ok.audio_silence is False

    too_short = self_review(media["clip"], has_subtitles=True, min_duration_s=5.0)
    assert too_short.ok is False and "duration 1.00s < 5.00s" in too_short.issues


def test_frame_count_helper_branches() -> None:
    from vicp.core.self_review import _frame_count

    assert _frame_count({"nb_frames": "42"}, 1.0) == 42
    assert _frame_count({"nb_frames": "junk", "avg_frame_rate": "30/1"}, 2.0) == 60
    assert _frame_count({"avg_frame_rate": "30000/1001"}, 2.0) == 60
    assert _frame_count({"avg_frame_rate": "nope"}, 2.0) == 0
    assert _frame_count({"avg_frame_rate": "0/1"}, 2.0) == 0
    assert _frame_count({}, 2.0) == 0


def test_self_review_silent_audio_only_and_black(media: dict[str, Path], tmp_path: Path) -> None:
    silent = self_review(media["silent"], has_subtitles=True)
    assert silent.ok is False and "no audio stream" in silent.issues

    tone = self_review(media["tone"], has_subtitles=True)
    assert tone.ok is False and "no video stream" in tone.issues

    black = self_review(_black_video(tmp_path / "black.mp4"), has_subtitles=True)
    assert black.ok is False and "black frames detected" in black.issues


def test_self_review_missing_file_and_promises(media: dict[str, Path], tmp_path: Path) -> None:
    missing = self_review(tmp_path / "gone.mp4", has_subtitles=True)
    assert missing.ok is False and missing.issues == ["ffprobe failed"] and missing.ffprobe == {}

    passing = DeliveryPromise(PromiseType.MOTION_LED, min_motion_ratio=0.0)
    assert self_review(media["clip"], has_subtitles=True, promise=passing, motion_ratio=0.0).ok is True

    demanding = DeliveryPromise(PromiseType.MOTION_LED, min_motion_ratio=0.7)
    failed = self_review(media["clip"], has_subtitles=True, promise=demanding, motion_ratio=0.0)
    assert failed.ok is False and "motion_ratio 0.00 < min 0.70" in failed.issues


def test_self_review_ffprobe_missing(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(self_review_mod.shutil, "which", lambda _name: None)
    result = self_review(media["clip"], has_subtitles=True)
    assert result.ok is False and result.issues == ["ffprobe failed"]


def test_self_review_ffprobe_oserror_and_bad_json(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(self_review_mod.subprocess, "run", _boom)
    assert self_review(media["clip"], has_subtitles=True).issues == ["ffprobe failed"]

    def bad_json_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="not json", stderr="")

    monkeypatch.setattr(self_review_mod.subprocess, "run", bad_json_run)
    assert self_review(media["clip"], has_subtitles=True).issues == ["ffprobe failed"]


def test_self_review_ffmpeg_missing(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(self_review_mod.shutil, "which", lambda name: FP if name == "ffprobe" else None)
    result = self_review(media["clip"], has_subtitles=True)
    assert result.ok is True and result.issues == []


def test_self_review_blackdetect_failure_is_best_effort(
    media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = subprocess.run

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "ffprobe" in args[0]:
            return real_run(args, **kwargs)  # type: ignore[return-value]
        raise OSError("boom")

    monkeypatch.setattr(self_review_mod.subprocess, "run", fake_run)
    result = self_review(media["clip"], has_subtitles=True)
    assert result.ok is True and result.issues == []


# -------------------------------------------------------------------------------------- media/lut.py


def _cube_lines(size: int, valid: int = 8) -> list[str]:
    lines: list[str] = []
    made = 0
    for b in range(size):
        for g in range(size):
            for r in range(size):
                if made >= valid:
                    return lines
                lines.append(f"{r / (size - 1):.6f} {g / (size - 1):.6f} {b / (size - 1):.6f}")
                made += 1
    return lines


def test_load_cube_missing_and_wrong_counts(tmp_path: Path) -> None:
    assert load_cube(tmp_path / "gone.cube") is None

    short = tmp_path / "short.cube"
    short.write_text("LUT_3D_SIZE 2\n" + "\n".join(_cube_lines(2, valid=7)) + "\n", encoding="utf-8")
    assert load_cube(short) is None

    nosize = tmp_path / "nosize.cube"
    nosize.write_text("\n".join(_cube_lines(2)) + "\n", encoding="utf-8")
    assert load_cube(nosize) is None

    zero = tmp_path / "zero.cube"
    zero.write_text("LUT_3D_SIZE 0\n0 0 0\n", encoding="utf-8")
    assert load_cube(zero) is None


def test_load_cube_skips_comments_keywords_and_malformed_lines(tmp_path: Path) -> None:
    lines = [
        "# a comment",
        "",
        "TITLE demo lut",
        "title lowercase keywords are recognised too",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "domain_max 1.0 1.0 1.0",
        "DOMAIN_MIN 0 0",
        "DOMAIN_MAX a b c",
        "lut_3d_size    2   ",
        "junk line",
        "only two",
        "x y z",
        "a b c d",
        *_cube_lines(2),
    ]
    path = tmp_path / "messy.cube"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lut = load_cube(path)
    assert lut is not None and lut["size"] == 2
    assert lut["table"].shape == (2, 2, 2, 3)
    assert lut["domain_min"] == (0.0, 0.0, 0.0) and lut["domain_max"] == (1.0, 1.0, 1.0)


def test_load_cube_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "unreadable.cube"
    path.write_text("LUT_3D_SIZE 1\n0 0 0\n", encoding="utf-8")

    def boom_read(self: Path, *args: object, **kwargs: object) -> str:
        raise OSError("unreadable")

    monkeypatch.setattr(Path, "read_text", boom_read)
    assert load_cube(path) is None


def test_apply_cube_inverts_and_size_one(tmp_path: Path) -> None:
    lines = ["LUT_3D_SIZE 2"]
    for r in range(2):
        for g in range(2):
            for b in range(2):
                lines.append(f"{1 - r} {1 - g} {1 - b}")
    path = tmp_path / "invert.cube"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lut = load_cube(path)
    assert lut is not None
    img = Image.new("RGBA", (2, 1))
    img.putpixel((0, 0), (0, 0, 0, 255))
    img.putpixel((1, 0), (255, 255, 255, 255))
    out = apply_cube(img, lut)
    assert out.size == (2, 1) and out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((1, 0)) == (0, 0, 0)

    one = tmp_path / "one.cube"
    one.write_text("LUT_3D_SIZE 1\n0.2 0.4 0.6\n", encoding="utf-8")
    lut1 = load_cube(one)
    assert lut1 is not None and lut1["size"] == 1
    flat = apply_cube(Image.new("RGB", (3, 2), (10, 20, 30)), lut1)
    assert flat.getpixel((0, 0)) == (51, 102, 153)
    assert flat.getpixel((2, 1)) == (51, 102, 153)


def test_load_cube_domain_remap_and_zero_span(tmp_path: Path) -> None:
    lines = ["LUT_3D_SIZE 2", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 0.5 0.5 0.5"]
    for r in range(2):
        for g in range(2):
            for b in range(2):
                lines.append(f"{r} {g} {b}")  # identity lattice
    path = tmp_path / "domain.cube"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lut = load_cube(path)
    assert lut is not None and lut["domain_max"] == (0.5, 0.5, 0.5)
    img = Image.new("RGB", (2, 1))
    img.putpixel((0, 0), (64, 64, 64))  # 64/255 of the way to 1.0 == halfway through the domain
    img.putpixel((1, 0), (255, 255, 255))  # above DOMAIN_MAX: clips to the top of the LUT range
    out = apply_cube(img, lut)
    assert out.getpixel((0, 0)) == pytest.approx((128, 128, 128), abs=2)
    assert out.getpixel((1, 0)) == (255, 255, 255)

    flat = tmp_path / "flat.cube"
    flat.write_text("LUT_3D_SIZE 1\nDOMAIN_MIN 0.5 0.0 0.0\nDOMAIN_MAX 0.5 1.0 1.0\n0.0 0.0 0.0\n", encoding="utf-8")
    assert load_cube(flat) is None  # zero-span domain on the red channel


# -------------------------------------------------------------------------------------- media/ffmpeg.py probe


def test_probe_unstatable_and_corrupt_paths(tmp_path: Path) -> None:
    with pytest.raises(media_ffmpeg.FFmpegError, match="could not read"):
        media_ffmpeg.probe(FP, tmp_path / "gone.mp4")
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(media_ffmpeg.FFmpegError, match="could not read"):
        media_ffmpeg.probe(FP, bad)


# -------------------------------------------------------------------------------------- compositor branches


def _timeline(layers: list[dict[str, Any]], **extra: Any) -> Timeline:
    return Timeline.model_validate(
        {"width": 160, "height": 90, "duration_f": 60, "background": "#000000", "layers": layers, **extra}
    )


def _no_assets(ref: str) -> Path:
    raise KeyError(ref)


def test_thorvg_new_engine_and_parameterless_constructors() -> None:
    class WithEngine:
        def __init__(self, engine: object) -> None:
            self.engine = engine

    class Parameterless:
        def __init__(self) -> None:
            self.made = True

    module = SimpleNamespace(WithEngine=WithEngine, Parameterless=Parameterless)
    made = _thorvg_new(module, "WithEngine", "ENG")
    assert made.engine == "ENG"
    plain = _thorvg_new(module, "Parameterless", "ENG")
    assert plain.made is True


def test_thorvg_number_shapes() -> None:
    assert _thorvg_number(SimpleNamespace(get_total_frame=60), "get_total_frame") == 60.0
    assert _thorvg_number(SimpleNamespace(v=lambda: ("ok", 2.5)), "v") == 2.5
    assert _thorvg_number(SimpleNamespace(v=lambda: 3.25), "v") == 3.25
    # Bools are not measurements: fall through to the next name.
    assert _thorvg_number(SimpleNamespace(a=True, b=7), "a", "b") == 7.0
    # Empty tuple reads as unknown (0.0); a non-numeric tuple tail falls through.
    assert _thorvg_number(SimpleNamespace(a=lambda: ()), "a") == 0.0
    assert _thorvg_number(SimpleNamespace(a=lambda: ("ok", "nope"), b=4), "a", "b") == 4.0
    assert _thorvg_number(SimpleNamespace(a="12"), "a") == 0.0
    assert _thorvg_number(SimpleNamespace(), "missing", "also_missing") == 0.0


def test_thorvg_size_shapes() -> None:
    assert _thorvg_size(SimpleNamespace(get_size=lambda: ("ok", 10.4, 20.6)), SimpleNamespace()) == (10, 21)
    assert _thorvg_size(SimpleNamespace(size=(8.2, 9.9)), SimpleNamespace()) == (8, 10)
    # Zero measured size falls through to the animation's width/height attributes.
    assert _thorvg_size(SimpleNamespace(get_size=lambda: ("ok", 0, 0)), SimpleNamespace(width=12.2, height=9.8)) == (
        12,
        10,
    )
    assert _thorvg_size(SimpleNamespace(get_size=lambda: "nope"), SimpleNamespace(size=lambda: (7, 7))) == (
        7,
        7,
    )
    assert _thorvg_size(SimpleNamespace(), SimpleNamespace()) is None
    assert (
        _thorvg_size(SimpleNamespace(get_size=lambda: ("ok", "wide", "tall")), SimpleNamespace(width="12", height=9))
        is None
    )


def test_skia_canvas_property_cache_hit() -> None:
    comp = Compositor(_timeline([]), _no_assets)
    comp.backend = "skia"
    sentinel = object()
    comp._skia = sentinel
    assert comp.skia_canvas is sentinel


@pytest.mark.skipif(skia_available(), reason="skia installed: the forced-fallback path is not taken")
def test_skia_canvas_property_falls_back_without_skia() -> None:
    comp = Compositor(_timeline([]), _no_assets)
    assert comp.backend == "pillow" and comp.skia_canvas is None
    comp.backend = "skia"
    comp._skia = None
    assert comp.skia_canvas is None
    assert comp.backend == "pillow" and comp._skia is None


@pytest.mark.skipif(THORVG_AVAILABLE, reason="thorvg installed")
def test_lottie_source_without_thorvg_raises(tmp_path: Path) -> None:
    asset = tmp_path / "anim.json"
    asset.write_text("{}", encoding="utf-8")
    tl = _timeline([{"id": "anim", "start_f": 0, "end_f": 60, "source": {"kind": "lottie", "asset": "anim"}}])
    comp = Compositor(tl, lambda _ref: asset)
    with pytest.raises(RuntimeError, match="thorvg is not installed"):
        comp.source(tl.layers[0], 0)


def test_lottie_frame_with_seeded_entry(tmp_path: Path) -> None:
    """Frame sequencing/copy logic of _lottie_frame, with a duck-typed canvas stub.

    The real thorvg binding is absent in this venv (see test_lottie_source.py
    for the skip-gated real render); the stub returns a real PIL image, which
    is the get_pillow() contract the compositor relies on.
    """
    asset = tmp_path / "anim.json"
    tl = _timeline([{"id": "anim", "start_f": 0, "end_f": 60, "source": {"kind": "lottie", "asset": "anim"}}])
    comp = Compositor(tl, lambda _ref: asset)
    base = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    calls: list[Any] = []
    canvas = SimpleNamespace(
        update=lambda: calls.append("update"),
        draw=lambda clear=False: calls.append(("draw", clear)),
        sync=lambda: calls.append("sync"),
        get_pillow=lambda: base,
    )
    animation = SimpleNamespace(set_frame=lambda idx: calls.append(("set_frame", idx)))
    comp._lotties[str(asset)] = _LottieEntry(None, animation, SimpleNamespace(), canvas, (8, 8), 60.0, 2.0)
    src = LottieSource(asset="anim")
    img = comp._lottie_frame(src, 0.5)
    assert img.size == (8, 8) and img.getpixel((0, 0)) == (255, 0, 0, 255)
    assert calls == [("set_frame", 15.0), "update", ("draw", True), "sync"]
    # The returned frame is a copy: mutating the canvas buffer must not leak.
    base.putpixel((0, 0), (0, 255, 0, 255))
    assert img.getpixel((0, 0)) == (255, 0, 0, 255)

    # Alias spellings: animation.frame instead of set_frame, canvas without update().
    calls.clear()
    base.putpixel((0, 0), (0, 0, 255, 255))
    alias_canvas = SimpleNamespace(
        draw=lambda clear=False: calls.append(("draw", clear)),
        sync=lambda: calls.append("sync"),
        get_pillow=lambda: base,
    )
    alias_animation = SimpleNamespace(frame=lambda idx: calls.append(("frame", idx)))
    comp._lotties[str(asset)] = _LottieEntry(None, alias_animation, SimpleNamespace(), alias_canvas, (8, 8), 60.0, 2.0)
    img2 = comp._lottie_frame(src, 0.5)
    assert img2.getpixel((0, 0)) == (0, 0, 255, 255)
    assert calls == [("frame", 15.0), ("draw", True), "sync"]

    # Animation exposing neither set_frame nor frame: the frame index is simply not issued.
    calls.clear()
    comp._lotties[str(asset)] = _LottieEntry(
        None, SimpleNamespace(), SimpleNamespace(), alias_canvas, (8, 8), 60.0, 2.0
    )
    img3 = comp._lottie_frame(src, 0.5)
    assert img3.getpixel((0, 0)) == (0, 0, 255, 255)
    assert calls == [("draw", True), "sync"]
    comp.close()


def test_video_source_loop_and_reverse_mapping(media: dict[str, Path]) -> None:
    layers = [
        {"id": "fwd", "start_f": 0, "end_f": 60, "source": {"kind": "video", "asset": "clip"}},
        {
            "id": "loop_range",
            "start_f": 0,
            "end_f": 60,
            "source": {"kind": "video", "asset": "clip", "loop": True, "start_s": 0.0, "end_s": 0.5},
        },
        {
            "id": "loop_rev",
            "start_f": 0,
            "end_f": 60,
            "source": {"kind": "video", "asset": "clip", "loop": True, "reverse": True},
        },
        {
            "id": "rev",
            "start_f": 0,
            "end_f": 60,
            "source": {"kind": "video", "asset": "clip", "reverse": True},
        },
        {
            "id": "loop_whole",
            "start_f": 0,
            "end_f": 60,
            "source": {"kind": "video", "asset": "clip", "loop": True, "start_s": 0.5},
        },
    ]
    comp = Compositor(_timeline(layers), lambda _ref: media["clip"])
    try:
        frames = {
            layer.id: {f: np.asarray(comp.source(layer, f)).copy() for f in (0, 15, 29)} for layer in comp.tl.layers
        }
    finally:
        comp.close()
    for by_frame in frames.values():
        assert all(img.shape == (90, 160, 4) for img in by_frame.values())
    # An explicit-range loop wraps inside the range: t=0.5 s is frame 0 again.
    assert np.array_equal(frames["loop_range"][0], frames["loop_range"][15])
    # Reverse playback starts at the asset end, not the first frame.
    assert not np.array_equal(frames["fwd"][0], frames["rev"][0])
    assert not np.array_equal(frames["fwd"][0], frames["loop_rev"][0])
    # Forward playback advances; the whole-asset loop also yields frames past its start.
    assert not np.array_equal(frames["fwd"][0], frames["fwd"][15])
    assert not np.array_equal(frames["loop_whole"][0], frames["loop_whole"][29])


def test_particles_zero_radius_and_shape_non_audio_idle() -> None:
    layers = [
        {
            "id": "p",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "particles", "mode": "drift", "count": 3, "size": [0.0, 0.0]},
        },
        {
            "id": "s",
            "start_f": 0,
            "end_f": 30,
            "idle": {"type": "float"},
            "source": {"kind": "shape", "shape": "rect", "width": 0.2, "height": 0.2, "color": "#ffffff"},
        },
    ]
    tl = _timeline(layers)
    comp = Compositor(tl, _no_assets)
    # Zero-radius particles are skipped entirely: the alpha plane stays empty.
    particles = comp.source(tl.layers[0], 5)
    assert np.asarray(particles)[..., 3].max() == 0
    frame = comp.frame(5)
    assert frame.shape == (90, 160, 3) and frame.any()  # the shape layer (float idle) draws


def test_captions_and_transition_frame() -> None:
    words = [{"w": "hi", "start": 0.0, "end": 0.5}, {"w": "there", "start": 0.5, "end": 1.0}]
    tl = _timeline([], captions={"words": words}, transitions=[{"at_f": 5, "type": "whip"}])
    comp = Compositor(tl, _no_assets)
    active = comp.frame(5)
    assert active.shape == (90, 160, 3) and active.any()
    # After the last word ends (and no transition is centred there) the frame is bare background.
    assert not comp.frame(40).any()
