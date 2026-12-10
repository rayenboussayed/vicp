"""ffmpeg-skill editing operations: real ffmpeg runs over tiny generated clips."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import vicp.core.media.ffmpeg as ffmpeg_mod
import vicp.core.media.ffmpeg_tools as tools
from tests.conftest import FF, FP
from tests.conftest import ffmpeg as ffmpeg_run
from vicp.core.media.ffmpeg import FFmpegError, guard_output, has_filter, probe_summary


def _make_clip(path: Path, *, seconds: float = 2.0, size: str = "160x90", rate: int = 30, audio: bool = True) -> Path:
    args = ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}:duration={seconds}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        args += ["-c:a", "aac", "-shortest"]
    args.append(str(path))
    ffmpeg_run(*args)
    return path


def _info(path: Path) -> dict[str, Any]:
    return ffmpeg_mod.probe(FP, path)


def _video(path: Path) -> dict[str, Any]:
    return next(s for s in _info(path)["streams"] if s.get("codec_type") == "video")


def _has_audio(path: Path) -> bool:
    return any(s.get("codec_type") == "audio" for s in _info(path)["streams"])


def _duration(path: Path) -> float:
    return float(_info(path)["format"]["duration"])


# -------------------------------------------------------------------------------------- shared helpers


def test_guard_output_refusals(tmp_path: Path, media: dict[str, Path]) -> None:
    src = media["clip"]
    with pytest.raises(ValueError, match="refusing to overwrite input"):
        guard_output([src], src)
    existing = tmp_path / "out.mp4"
    existing.write_bytes(b"x")
    with pytest.raises(ValueError, match="already exists"):
        guard_output([src], existing)
    guard_output([src], existing, overwrite=True)
    guard_output([src], tmp_path / "new.mp4")


def test_probe_summary_and_filter_detection(media: dict[str, Path]) -> None:
    summary = probe_summary(FP, media["clip"])
    assert summary["duration_s"] == pytest.approx(1.0, abs=0.1)
    assert summary["width"] == 160 and summary["height"] == 90 and summary["fps"] == 30.0
    assert {s["kind"] for s in summary["streams"]} == {"video", "audio"}
    audio_only = probe_summary(FP, media["tone"])
    assert "width" not in audio_only
    assert has_filter(FF, "xfade") is True
    assert has_filter(FF, "no_such_filter_xyz") is False
    assert has_filter("/nonexistent/ffmpeg-xyz", "xfade") is False


def test_missing_binaries_and_filters(tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FFmpegError, match="ffmpeg not found"):
        _missing_ffmpeg(monkeypatch)
    with pytest.raises(FFmpegError, match="ffprobe not found"):
        _missing_ffprobe(monkeypatch)
    dest = tmp_path / "out.mp4"
    with pytest.raises(FFmpegError, match="ffprobe unavailable"):
        tools.cut_ranges(media["clip"], [(0.0, 0.5)], dest, ffmpeg_bin=FF, ffprobe_bin="/nonexistent/ffprobe-xyz")
    monkeypatch.setattr(ffmpeg_mod, "has_filter", lambda *_a: False)
    with pytest.raises(FFmpegError, match="lacks required filter"):
        tools.deinterlace(media["clip"], dest, ffmpeg_bin=FF, ffprobe_bin=FP)


def _missing_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    return tools._default_ffmpeg(None)


def _missing_ffprobe(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    return tools._default_ffprobe(None)


# -------------------------------------------------------------------------------------- cut


def test_cut_ranges_single_and_multi(media: dict[str, Path], tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "src.mp4", seconds=2.0)
    one = tools.cut_ranges(clip, [(0.25, 0.75)], tmp_path / "one.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert one["ok"] is True and one["ranges"] == [(0.25, 0.75)]
    assert _duration(tmp_path / "one.mp4") == pytest.approx(0.5, abs=0.08)
    assert _has_audio(tmp_path / "one.mp4")

    multi = tools.cut_ranges(clip, [(0.0, 0.5), (1.0, 1.5)], tmp_path / "multi.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert multi["ok"] is True
    assert _duration(tmp_path / "multi.mp4") == pytest.approx(1.0, abs=0.1)

    silent = tools.cut_ranges(media["silent"], [(0.0, 0.5)], tmp_path / "silent-out.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert silent["ok"] is True and not _has_audio(tmp_path / "silent-out.mp4")


def test_cut_ranges_validation(media: dict[str, Path], tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "src.mp4", seconds=1.0)
    out = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match="at least one"):
        tools.cut_ranges(clip, [], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="invalid range"):
        tools.cut_ranges(clip, [(0.5, 0.5)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="sorted"):
        tools.cut_ranges(clip, [(0.5, 0.9), (0.2, 0.3)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="exceeds duration"):
        tools.cut_ranges(clip, [(0.0, 5.0)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="refusing to overwrite input"):
        tools.cut_ranges(clip, [(0.0, 0.5)], clip, ffmpeg_bin=FF, ffprobe_bin=FP)
    tools.cut_ranges(clip, [(0.0, 0.5)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="already exists"):
        tools.cut_ranges(clip, [(0.0, 0.5)], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="no video stream"):
        tools.cut_ranges(media["tone"], [(0.0, 0.5)], tmp_path / "a.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)


# -------------------------------------------------------------------------------------- concat


def test_concat_normalizes_and_fades(tmp_path: Path) -> None:
    a = _make_clip(tmp_path / "a.mp4", seconds=2.0, size="160x90", rate=30)
    b = _make_clip(tmp_path / "b.mp4", seconds=2.0, size="176x96", rate=24)
    joined = tools.concat_media(
        [a, b], tmp_path / "joined.mp4", width=160, height=90, fps=30, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert joined["ok"] is True and (
        _video(tmp_path / "joined.mp4")["width"],
        _video(tmp_path / "joined.mp4")["height"],
    ) == (160, 90)
    assert _duration(tmp_path / "joined.mp4") == pytest.approx(4.0, abs=0.15)
    assert _has_audio(tmp_path / "joined.mp4")

    faded = tools.concat_media(
        [a, b], tmp_path / "faded.mp4", transition="fade", transition_duration_s=0.25, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert faded["transition"] == "fade"
    assert _duration(tmp_path / "faded.mp4") == pytest.approx(3.75, abs=0.15)


def test_concat_audio_modes_and_single(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = _make_clip(tmp_path / "a.mp4", seconds=1.0)
    single = tools.concat_media([clip], tmp_path / "single.mkv", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert single["ok"] is True and _duration(tmp_path / "single.mkv") == pytest.approx(1.0, abs=0.15)
    silent = tools.concat_media(
        [media["silent"], media["silent"]], tmp_path / "silent.mp4", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert silent["ok"] is True and not _has_audio(tmp_path / "silent.mp4")
    mixed = tools.concat_media([clip, media["silent"]], tmp_path / "mixed.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert mixed["ok"] is True and _has_audio(tmp_path / "mixed.mp4")
    assert _duration(tmp_path / "mixed.mp4") == pytest.approx(2.0, abs=0.15)


def test_concat_validation(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match="at least one"):
        tools.concat_media([], out, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="given together"):
        tools.concat_media([media["clip"]], out, width=160, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="positive"):
        tools.concat_media([media["clip"]], out, width=0, height=90, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="fps must be positive"):
        tools.concat_media([media["clip"]], out, fps=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="unsupported transition"):
        tools.concat_media([media["clip"]], out, transition="spin", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least two"):
        tools.concat_media([media["clip"]], out, transition="fade", ffmpeg_bin=FF, ffprobe_bin=FP)
    clip = _make_clip(tmp_path / "a.mp4", seconds=1.0)
    with pytest.raises(ValueError, match="shorter than every clip"):
        tools.concat_media(
            [clip, clip], out, transition="fade", transition_duration_s=1.0, ffmpeg_bin=FF, ffprobe_bin=FP
        )


# -------------------------------------------------------------------------------------- analysis + simple filters


def test_cropdetect_finds_letterbox(tmp_path: Path) -> None:
    padded = tmp_path / "padded.mp4"
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x90:rate=30:duration=1",
        "-vf",
        "pad=160:122:0:16:black",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(padded),
    )
    found = tools.cropdetect(padded, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert found["width"] == 160 and found["height"] == 90 and found["x"] == 0 and found["y"] == 16
    assert found["ffmpeg_crop"] == "crop=160:90:0:16"
    with pytest.raises(ValueError, match="duration_s"):
        tools.cropdetect(padded, duration_s=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="black_threshold"):
        tools.cropdetect(padded, black_threshold=999, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_cropdetect_no_match_branch(tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg_mod, "run", lambda *_a, **_k: SimpleNamespace(stderr=b"nothing here"))
    with pytest.raises(FFmpegError, match="no crop rectangle"):
        tools.cropdetect(media["clip"], ffmpeg_bin=FF, ffprobe_bin=FP)


def test_deinterlace_denoise_straighten_reverse(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = _make_clip(tmp_path / "a.mp4", seconds=1.0)
    de = tools.deinterlace(clip, tmp_path / "de.mp4", mode="field", parity="tff", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert de["ok"] is True and _has_audio(tmp_path / "de.mp4")
    de_silent = tools.deinterlace(media["silent"], tmp_path / "de-silent.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert de_silent["ok"] is True and not _has_audio(tmp_path / "de-silent.mp4")
    with pytest.raises(ValueError, match="unsupported deinterlace mode"):
        tools.deinterlace(clip, tmp_path / "x.mp4", mode="half", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported parity"):
        tools.deinterlace(clip, tmp_path / "x.mp4", parity="odd", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]

    for strength in ("low", "medium", "high"):
        out = tools.denoise_video(
            clip, tmp_path / f"dn-{strength}.mp4", strength=strength, ffmpeg_bin=FF, ffprobe_bin=FP
        )  # type: ignore[arg-type]
        assert out["ok"] is True
    with pytest.raises(ValueError, match="unsupported denoise strength"):
        tools.denoise_video(clip, tmp_path / "x.mp4", strength="extreme", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]

    for fit in ("crop", "pad"):
        out = tools.straighten(clip, tmp_path / f"st-{fit}.mp4", 3.0, fit=fit, ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
        assert out["ok"] is True
    with pytest.raises(ValueError, match="unsupported straighten fit"):
        tools.straighten(clip, tmp_path / "x.mp4", 3.0, fit="squash", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="±45"):
        tools.straighten(clip, tmp_path / "x.mp4", 0.0, ffmpeg_bin=FF, ffprobe_bin=FP)

    rev = tools.reverse_media(clip, tmp_path / "rev.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert rev["ok"] is True and _duration(tmp_path / "rev.mp4") == pytest.approx(1.0, abs=0.15)
    rev_mute = tools.reverse_media(clip, tmp_path / "rev-mute.mp4", audio=False, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert rev_mute["ok"] is True and not _has_audio(tmp_path / "rev-mute.mp4")


def test_redact_modes_and_validation(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = _make_clip(tmp_path / "a.mp4", seconds=1.0)
    for mode in ("blur", "pixelate", "delogo"):
        out = tools.redact_rect(
            clip,
            tmp_path / f"red-{mode}.mp4",
            x=10,
            y=10,
            width=40,
            height=30,
            mode=mode,
            ffmpeg_bin=FF,
            ffprobe_bin=FP,  # type: ignore[arg-type]
        )
        assert out["ok"] is True
    tiny = tools.redact_rect(
        clip,
        tmp_path / "red-tiny.mp4",
        x=0,
        y=0,
        width=4,
        height=4,
        mode="pixelate",
        pixel_size=16,
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert tiny["ok"] is True
    silent = tools.redact_rect(
        media["silent"],
        tmp_path / "red-silent.mp4",
        x=0,
        y=0,
        width=20,
        height=20,
        mode="blur",
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert silent["ok"] is True and not _has_audio(tmp_path / "red-silent.mp4")
    with pytest.raises(ValueError, match="unsupported redact mode"):
        tools.redact_rect(
            clip, tmp_path / "x.mp4", x=0, y=0, width=10, height=10, mode="blackout", ffmpeg_bin=FF, ffprobe_bin=FP
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive width"):
        tools.redact_rect(clip, tmp_path / "x.mp4", x=0, y=0, width=0, height=10, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="pixel_size"):
        tools.redact_rect(
            clip, tmp_path / "x.mp4", x=0, y=0, width=10, height=10, pixel_size=0, ffmpeg_bin=FF, ffprobe_bin=FP
        )
    with pytest.raises(ValueError, match="exceeds frame"):
        tools.redact_rect(clip, tmp_path / "x.mp4", x=150, y=0, width=40, height=10, ffmpeg_bin=FF, ffprobe_bin=FP)


# -------------------------------------------------------------------------------------- pad / freeze


def test_pad_timeline_variants(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = _make_clip(tmp_path / "a.mp4", seconds=1.0)
    both = tools.pad_timeline(clip, tmp_path / "both.mp4", start_s=0.5, end_s=0.25, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert both["ok"] is True and _duration(tmp_path / "both.mp4") == pytest.approx(1.75, abs=0.12)
    start_only = tools.pad_timeline(media["silent"], tmp_path / "start.mp4", start_s=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert start_only["ok"] is True and _duration(tmp_path / "start.mp4") == pytest.approx(1.5, abs=0.12)
    assert not _has_audio(tmp_path / "start.mp4")
    with pytest.raises(ValueError, match="positive start_s"):
        tools.pad_timeline(clip, tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)


def test_freeze_frame_insert_and_extend(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = _make_clip(tmp_path / "a.mp4", seconds=2.0)
    inserted = tools.freeze_frame(clip, tmp_path / "ins.mp4", at_s=0.5, hold_s=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert inserted["ok"] is True and _duration(tmp_path / "ins.mp4") == pytest.approx(2.5, abs=0.15)
    at_zero = tools.freeze_frame(clip, tmp_path / "ins0.mp4", at_s=0.0, hold_s=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert at_zero["ok"] is True and _duration(tmp_path / "ins0.mp4") == pytest.approx(2.5, abs=0.15)
    extended = tools.freeze_frame(clip, tmp_path / "ext.mp4", hold_s=0.5, mode="extend", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert extended["ok"] is True and _duration(tmp_path / "ext.mp4") == pytest.approx(2.5, abs=0.15)
    silent = tools.freeze_frame(
        media["silent"], tmp_path / "ins-silent.mp4", at_s=0.2, hold_s=0.5, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert silent["ok"] is True and not _has_audio(tmp_path / "ins-silent.mp4")
    silent_ext = tools.freeze_frame(
        media["silent"], tmp_path / "ext-silent.mp4", hold_s=0.5, mode="extend", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert silent_ext["ok"] is True and not _has_audio(tmp_path / "ext-silent.mp4")


def test_freeze_frame_validation(tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    clip = _make_clip(tmp_path / "a.mp4", seconds=1.0)
    out = tmp_path / "x.mp4"
    with pytest.raises(ValueError, match="unsupported freeze mode"):
        tools.freeze_frame(clip, out, mode="hold", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hold_s"):
        tools.freeze_frame(clip, out, hold_s=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="before the final frame"):
        tools.freeze_frame(clip, out, at_s=0.99, ffmpeg_bin=FF, ffprobe_bin=FP)
    info = tools._media_info(FP, clip)
    monkeypatch.setattr(
        tools, "_media_info", lambda *_a: tools.MediaInfo(info.width, info.height, 0.0, info.duration_s, info.has_audio)
    )
    with pytest.raises(ValueError, match="measurable frame rate"):
        tools.freeze_frame(clip, out, ffmpeg_bin=FF, ffprobe_bin=FP)
