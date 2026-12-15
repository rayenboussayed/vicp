"""ffmpeg-skill editing operations: real ffmpeg runs over tiny generated clips."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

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


def test_display_size_applies_rotation() -> None:
    from vicp.core.media.ffmpeg import display_size

    assert display_size({"width": 160, "height": 90}) == (160, 90)
    assert display_size({"width": 160, "height": 90, "side_data_list": [{"rotation": -90}]}) == (90, 160)
    # Only quarter turns swap; a 45-degree rotation or an unreadable value does not.
    assert display_size({"width": 160, "height": 90, "side_data_list": [{"rotation": 45}]}) == (160, 90)
    assert display_size({"width": 160, "height": 90, "tags": {"rotate": "90deg"}}) == (160, 90)
    # The display matrix wins over the legacy tag.
    both = {"width": 160, "height": 90, "side_data_list": [{"rotation": 90}], "tags": {"rotate": "180"}}
    assert display_size(both) == (90, 160)
    assert display_size({"width": 160, "height": 90, "tags": {"rotate": "270"}}) == (90, 160)  # legacy tag
    assert display_size({"width": 160, "height": 90, "side_data_list": [{"rotation": 180}]}) == (160, 90)
    # Malformed side data, a tag dict without rotate, and a missing size are tolerated.
    assert display_size({"width": 160, "height": 90, "side_data_list": ["x"], "tags": {}}) == (160, 90)
    assert display_size({}) == (0, 0)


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


# -------------------------------------------------------------------------------------- delivery


def test_delivery_tables() -> None:
    from vicp.core.delivery import get_preset, list_platforms, list_presets, resolve_platform, safe_margins_px

    assert resolve_platform("IG") == "reels"
    assert resolve_platform("youtube-shorts") == "shorts"
    assert resolve_platform("Twitter") == "x"
    with pytest.raises(ValueError, match="unknown platform"):
        resolve_platform("myspace")
    assert list_platforms() == sorted(list_platforms())
    margins = safe_margins_px("tiktok", 1080, 1920)
    assert margins["bottom"] == round(0.22 * 1920) and margins["right"] == round(0.17 * 1080)
    with pytest.raises(ValueError, match="positive"):
        safe_margins_px("tiktok", 0, 1920)
    assert get_preset("yt-shorts").name == "shorts"
    assert get_preset("copy").copy_stream is True
    with pytest.raises(ValueError, match="unknown export preset"):
        get_preset("8k-raw")
    assert "youtube" in list_presets()


def _rows(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in result["rows"]}


def test_delivery_check_real_clip(media: dict[str, Path]) -> None:
    custom = tools.delivery_check(
        media["clip"], "custom", max_duration_s=5.0, max_mb=50.0, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert custom["ok"] is True and custom["platform"] == "custom"
    assert _rows(custom)["duration"]["status"] == "pass" and _rows(custom)["duration"]["basis"] == "caller"
    assert _rows(custom)["file_size"]["basis"] == "caller"

    short = tools.delivery_check(media["clip"], "custom", max_duration_s=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert short["ok"] is False and _rows(short)["duration"]["status"] == "fail"

    yt = tools.delivery_check(media["clip"], "youtube", ffmpeg_bin=FF, ffprobe_bin=FP)
    rows = _rows(yt)
    assert yt["ok"] is False  # 90p is below YouTube's 720p floor
    assert rows["video_stream"]["status"] == "pass"
    assert rows["aspect"]["status"] == "pass"  # 16:9 allowed
    assert rows["min_height"]["status"] == "fail"
    assert rows["video_codec"]["status"] == "pass"
    assert "hdr" not in rows  # YouTube allows HDR; no SDR row is emitted
    assert rows["duration"]["basis"] == "guidance"

    tik = tools.delivery_check(media["clip"], "tiktok", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(tik)["hdr"]["status"] == "pass" and _rows(tik)["aspect"]["status"] == "fail"

    silent = tools.delivery_check(media["silent"], "youtube", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(silent)["loudness"]["status"] == "fail"

    podcast = tools.delivery_check(media["tone"], "podcast", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert "loudness" in _rows(podcast) and podcast["platform"] == "podcast"

    with pytest.raises(ValueError, match="unknown platform"):
        tools.delivery_check(media["clip"], "myspace", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="max_duration_s"):
        tools.delivery_check(media["clip"], "custom", max_duration_s=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="max_mb"):
        tools.delivery_check(media["clip"], "custom", max_mb=0, ffmpeg_bin=FF, ffprobe_bin=FP)


def _fake_delivery_probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    duration: float,
    height: int = 1920,
    transfer: str = "bt709",
    fps_rate: str = "30/1",
    codec: str = "h264",
) -> None:
    info = {
        "format": {"duration": str(duration)},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": codec,
                "width": 1080,
                "height": height,
                "avg_frame_rate": fps_rate,
                "color_transfer": transfer,
                "duration": str(duration),
            },
            {"index": 1, "codec_type": "audio", "codec_name": "aac", "sample_rate": "48000"},
        ],
    }
    monkeypatch.setattr(ffmpeg_mod, "probe", lambda *_a: info)
    monkeypatch.setattr(ffmpeg_mod, "probe_summary", lambda *_a: {"duration_s": duration})


def test_delivery_check_guidance_warns_and_hdr_fake_probe(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_delivery_probe(monkeypatch, duration=200.0)
    monkeypatch.setattr(tools.qc, "loudness", lambda *_a: {"integrated_lufs": -14.0, "true_peak_dbtp": -2.0})
    real_stat = Path.stat

    def fake_stat(self: Path, **kwargs: Any) -> Any:
        result = real_stat(self, **kwargs)
        return SimpleNamespace(
            st_mode=result.st_mode,
            st_ino=result.st_ino,
            st_dev=result.st_dev,
            st_nlink=result.st_nlink,
            st_uid=result.st_uid,
            st_gid=result.st_gid,
            st_size=700 * 1024 * 1024,
            st_atime=result.st_atime,
            st_mtime=result.st_mtime,
            st_ctime=result.st_ctime,
            st_atime_ns=result.st_atime_ns,
            st_mtime_ns=result.st_mtime_ns,
            st_ctime_ns=result.st_ctime_ns,
        )

    monkeypatch.setattr(Path, "stat", fake_stat)
    warned = tools.delivery_check(media["clip"], "x", ffmpeg_bin=FF, ffprobe_bin=FP)
    rows = _rows(warned)
    assert warned["ok"] is True  # guidance limits warn, never fail
    assert rows["duration"]["status"] == "warn" and rows["file_size"]["status"] == "warn"
    assert rows["loudness"]["status"] == "pass" and rows["true_peak"]["status"] == "pass"
    monkeypatch.undo()

    _fake_delivery_probe(monkeypatch, duration=10.0, transfer="smpte2084")
    monkeypatch.setattr(tools.qc, "loudness", lambda *_a: {"integrated_lufs": None, "true_peak_dbtp": None})
    hdr = tools.delivery_check(media["clip"], "tiktok", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(hdr)["hdr"]["status"] == "fail"
    assert _rows(hdr)["loudness"]["status"] == "fail"
    assert hdr["ok"] is False

    _fake_delivery_probe(monkeypatch, duration=10.0)
    monkeypatch.setattr(tools.qc, "loudness", lambda *_a: {"integrated_lufs": -14.0, "true_peak_dbtp": 0.5})
    peak = tools.delivery_check(media["clip"], "youtube", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(peak)["true_peak"]["status"] == "fail"


def test_delivery_check_content_rows(tmp_path: Path, media: dict[str, Path]) -> None:
    black = tmp_path / "black.mp4"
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
        str(black),
    )
    checked = tools.delivery_check(black, "custom", content=True, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(checked)["black_frames"]["status"] == "fail"

    clean = tools.delivery_check(media["clip"], "custom", content=True, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(clean)["black_frames"]["status"] == "pass"
    assert _rows(clean)["freeze_frames"]["status"] == "pass"


def test_export_presets(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = _make_clip(tmp_path / "src.mp4", seconds=1.0)
    reels = tools.export_preset(
        clip, tmp_path / "reels.mp4", "reels", fit="pad", normalize=False, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert reels["ok"] is True and reels["preset"] == "reels" and reels["normalized"] is False
    assert (_video(tmp_path / "reels.mp4")["width"], _video(tmp_path / "reels.mp4")["height"]) == (1080, 1920)

    cropped = tools.export_preset(
        clip, tmp_path / "x.mp4", "x", fit="crop", normalize=False, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert cropped["ok"] is True and (_video(tmp_path / "x.mp4")["width"], _video(tmp_path / "x.mp4")["height"]) == (
        1280,
        720,
    )

    stretched = tools.export_preset(
        clip, tmp_path / "fb.mp4", "facebook", fit="stretch", normalize=False, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert stretched["ok"] is True and (
        _video(tmp_path / "fb.mp4")["width"],
        _video(tmp_path / "fb.mp4")["height"],
    ) == (1920, 1080)

    copied = tools.export_preset(clip, tmp_path / "copy.mp4", "copy", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert copied["ok"] is True and copied["normalized"] is False and _has_audio(tmp_path / "copy.mp4")

    pro = tools.export_preset(
        media["silent"], tmp_path / "master.mov", "prores", normalize=False, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert pro["ok"] is True and _video(tmp_path / "master.mov")["codec_name"] == "prores"

    with pytest.raises(ValueError, match="unsupported fit"):
        tools.export_preset(clip, tmp_path / "y.mp4", "reels", fit="squash", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown export preset"):
        tools.export_preset(clip, tmp_path / "y.mp4", "8k-raw", ffmpeg_bin=FF, ffprobe_bin=FP)


def test_export_normalize_and_silence(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "src.mp4", seconds=1.0)
    normed = tools.export_preset(clip, tmp_path / "norm.mp4", "x", normalize=True, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert normed["normalized"] is True and _has_audio(tmp_path / "norm.mp4")

    silent_audio = tmp_path / "silent-audio.mp4"
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x90:rate=30:duration=1",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=stereo",
        "-t",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(silent_audio),
    )
    quiet = tools.export_preset(
        silent_audio, tmp_path / "quiet.mp4", "x", normalize=True, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert quiet["normalized"] is True and _has_audio(tmp_path / "quiet.mp4")


def test_make_proxy(tmp_path: Path, media: dict[str, Path]) -> None:
    clip = _make_clip(tmp_path / "src.mp4", seconds=1.0)
    by_width = tools.make_proxy(clip, tmp_path / "p1.mp4", width=80, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert by_width["ok"] is True and _video(tmp_path / "p1.mp4")["width"] == 80
    tools.make_proxy(clip, tmp_path / "p2.mp4", scale=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert (_video(tmp_path / "p2.mp4")["width"], _video(tmp_path / "p2.mp4")["height"]) == (80, 44)
    capped = tools.make_proxy(clip, tmp_path / "p3.mp4", fps=10, no_audio=True, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert capped["ok"] is True and not _has_audio(tmp_path / "p3.mp4")
    plain = tools.make_proxy(media["silent"], tmp_path / "p4.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert plain["quality"] == 30 and (_video(tmp_path / "p4.mp4")["width"]) == 160
    seekable = tools.make_proxy(clip, tmp_path / "p5.mp4", width=80, gop=1, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert seekable["ok"] is True and _video(tmp_path / "p5.mp4")["width"] == 80
    # All-intra: every frame is a keyframe, so a 1 s / 30 fps clip has 30 packets marked key.
    key_packets = subprocess.run(
        [
            FP,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=flags",
            "-of",
            "csv=p=0",
            str(tmp_path / "p5.mp4"),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.count("K")
    assert key_packets >= 20
    with pytest.raises(ValueError, match="only one of width and scale"):
        tools.make_proxy(clip, tmp_path / "x.mp4", width=80, scale=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="width must be positive"):
        tools.make_proxy(clip, tmp_path / "x.mp4", width=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="scale must be"):
        tools.make_proxy(clip, tmp_path / "x.mp4", scale=9.0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="quality"):
        tools.make_proxy(clip, tmp_path / "x.mp4", quality=99, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="fps must be positive"):
        tools.make_proxy(clip, tmp_path / "x.mp4", fps=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="gop must be at least 1"):
        tools.make_proxy(clip, tmp_path / "x.mp4", gop=0, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_delivery_check_fps_codec_and_freeze_failures(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_delivery_probe(monkeypatch, duration=10.0, fps_rate="120/1", codec="vp9")
    monkeypatch.setattr(tools.qc, "loudness", lambda *_a: {"integrated_lufs": -14.0, "true_peak_dbtp": -2.0})
    bad = tools.delivery_check(media["clip"], "tiktok", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(bad)["frame_rate"]["status"] == "fail"
    assert _rows(bad)["video_codec"]["status"] == "fail"
    assert bad["ok"] is False
    monkeypatch.undo()

    frozen = tmp_path / "frozen.mp4"
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        "color=red:size=64x36:rate=30:duration=3",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(frozen),
    )
    checked = tools.delivery_check(frozen, "custom", content=True, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert _rows(checked)["freeze_frames"]["status"] == "fail"
    assert _rows(checked)["black_frames"]["status"] == "pass"


def test_encode_failure_removes_partial_and_silent_multi_cut(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tmp_path / "bad.mp4"
    with pytest.raises(FFmpegError):
        tools.cut_ranges(
            media["clip"], [(0.0, 0.5)], out, video_codec="no_such_encoder_xyz", ffmpeg_bin=FF, ffprobe_bin=FP
        )
    assert not out.exists()

    silent_multi = tools.cut_ranges(
        media["silent"], [(0.0, 0.4), (0.5, 0.9)], tmp_path / "sm.mp4", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert silent_multi["ok"] is True and not _has_audio(tmp_path / "sm.mp4")


def test_concat_fade_without_audio_and_pad_end_only_silent(tmp_path: Path, media: dict[str, Path]) -> None:
    faded = tools.concat_media(
        [media["silent"], media["silent"]],
        tmp_path / "fade-silent.mp4",
        transition="fade",
        transition_duration_s=0.25,
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert faded["ok"] is True and not _has_audio(tmp_path / "fade-silent.mp4")

    padded = tools.pad_timeline(media["silent"], tmp_path / "pad-end.mp4", end_s=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert padded["ok"] is True and _duration(tmp_path / "pad-end.mp4") == pytest.approx(1.5, abs=0.12)
    assert not _has_audio(tmp_path / "pad-end.mp4")


# -------------------------------------------------------------------------------------- generators


def test_make_background_solid_gradient_transparent(tmp_path: Path) -> None:
    solid = tools.make_background(
        tmp_path / "solid.mp4", duration_s=0.5, width=65, height=37, color="#3366ff", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert solid["ok"] is True
    video = _video(tmp_path / "solid.mp4")
    assert (video["width"], video["height"]) == (66, 38)  # evened
    png = ffmpeg_mod.frame_png(FF, tmp_path / "solid.mp4", 0.0)
    from io import BytesIO

    from PIL import Image

    assert Image.open(BytesIO(png)).getpixel((2, 2))[:3] == pytest.approx((0x33, 0x66, 0xFF), abs=8)

    gradient = tools.make_background(
        tmp_path / "grad.mp4",
        duration_s=0.5,
        width=64,
        height=36,
        gradient=("0xff0000", "0x0000ff"),
        angle_deg=45,
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert gradient["ok"] is True and _duration(tmp_path / "grad.mp4") == pytest.approx(0.5, abs=0.1)

    alpha = tools.make_background(
        tmp_path / "alpha.mov", duration_s=0.3, width=64, height=36, transparent=True, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert alpha["ok"] is True and _video(tmp_path / "alpha.mov")["codec_name"] == "prores"
    webm = tools.make_background(
        tmp_path / "alpha.webm", duration_s=0.3, width=64, height=36, transparent=True, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert webm["ok"] is True and _video(tmp_path / "alpha.webm")["codec_name"] == "vp9"


def test_make_background_validation(tmp_path: Path) -> None:
    out = tmp_path / "b.mp4"
    cases: list[tuple[dict[str, Any], str]] = [
        ({"duration_s": 0, "width": 64, "height": 36, "color": "#fff000"}, "duration_s"),
        ({"duration_s": 1, "width": 1, "height": 36, "color": "#fff000"}, "at least 2"),
        ({"duration_s": 1, "width": 64, "height": 36, "color": "#fff000", "fps": 0}, "fps"),
        (
            {"duration_s": 1, "width": 64, "height": 36, "transparent": True, "color": "#fff000"},
            "transparent=True alone",
        ),
        (
            {"duration_s": 1, "width": 64, "height": 36, "color": "#fff000", "gradient": ("#ff0000", "#00ff00")},
            "not both",
        ),
        ({"duration_s": 1, "width": 64, "height": 36}, "pass color, gradient or transparent"),
        ({"duration_s": 1, "width": 64, "height": 36, "color": "blue"}, "invalid colour"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            tools.make_background(out, ffmpeg_bin=FF, ffprobe_bin=FP, **kwargs)


def test_still_to_clip_plain_and_ken_burns(tmp_path: Path, media: dict[str, Path]) -> None:
    plain = tools.still_to_clip(media["head"], tmp_path / "plain.mp4", duration_s=0.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert plain["ok"] is True
    video = _video(tmp_path / "plain.mp4")
    assert (video["width"], video["height"]) == (64, 48)  # native, evened
    assert not _has_audio(tmp_path / "plain.mp4")

    sized = tools.still_to_clip(
        media["head"], tmp_path / "sized.mp4", duration_s=0.5, width=160, height=90, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert sized["ok"] is True and (
        _video(tmp_path / "sized.mp4")["width"],
        _video(tmp_path / "sized.mp4")["height"],
    ) == (160, 90)

    for zoom, pan in (("in", None), ("out", None), ("in", "left"), ("in", "right"), ("in", "up"), ("in", "down")):
        out = tmp_path / f"kb-{zoom}-{pan}.mp4"
        result = tools.still_to_clip(
            media["head"],
            out,
            duration_s=0.4,
            width=64,
            height=48,
            zoom=zoom,
            pan=pan,
            ffmpeg_bin=FF,
            ffprobe_bin=FP,  # type: ignore[arg-type]
        )
        assert result["ok"] is True


def test_still_to_clip_validation(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tmp_path / "x.mp4"
    with pytest.raises(ValueError, match="duration_s"):
        tools.still_to_clip(media["head"], out, duration_s=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="fps"):
        tools.still_to_clip(media["head"], out, duration_s=1, fps=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="given together"):
        tools.still_to_clip(media["head"], out, duration_s=1, width=64, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="at least 2"):
        tools.still_to_clip(media["head"], out, duration_s=1, width=1, height=48, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="unsupported zoom"):
        tools.still_to_clip(media["head"], out, duration_s=1, zoom="sideways", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zoom_amount"):
        tools.still_to_clip(media["head"], out, duration_s=1, zoom="in", zoom_amount=1.0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="pan needs zoom"):
        tools.still_to_clip(media["head"], out, duration_s=1, pan="left", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(FileNotFoundError, match="image not found"):
        tools.still_to_clip(tmp_path / "gone.png", out, duration_s=1, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_sequence_to_video_numbered_and_glob(tmp_path: Path) -> None:
    from PIL import Image

    frames = tmp_path / "frames"
    frames.mkdir()
    for index in range(1, 6):
        Image.new("RGB", (64, 36), (index * 40, 10, 10)).save(frames / f"frame_{index:04d}.png")
    numbered = tools.sequence_to_video(
        frames, "frame_%04d.png", tmp_path / "numbered.mp4", fps=10, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert numbered["ok"] is True and _duration(tmp_path / "numbered.mp4") == pytest.approx(0.5, abs=0.15)

    for index in range(1, 11):
        Image.new("RGB", (32, 18), (10, index * 20, 10)).save(frames / f"shot_{index}.png")
    # Odd-sized frames (common PNG output) are conformed to even dimensions.
    for index in range(1, 4):
        Image.new("RGB", (33, 19), (0, index * 30, 0)).save(frames / f"odd_{index}.png")
    odd = tools.sequence_to_video(frames, "odd_*.png", tmp_path / "odd.mp4", fps=5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert odd["ok"] is True and (_video(tmp_path / "odd.mp4")["width"], _video(tmp_path / "odd.mp4")["height"]) == (
        32,
        18,
    )

    globbed = tools.sequence_to_video(
        frames, "shot_*.png", tmp_path / "globbed.mp4", fps=5, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert globbed["ok"] is True
    assert not (tmp_path / "globbed.frames.txt").exists()  # concat list cleaned up
    # Natural order: shot_10 comes after shot_2 (not lexicographic before it).
    probe_info = _info(tmp_path / "globbed.mp4")
    assert float(probe_info["format"]["duration"]) == pytest.approx(2.0, abs=0.3)


def test_sequence_to_video_validation(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    with pytest.raises(ValueError, match="fps"):
        tools.sequence_to_video(frames, "*.png", tmp_path / "x.mp4", fps=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="pattern"):
        tools.sequence_to_video(frames, "", tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="not paths"):
        tools.sequence_to_video(frames, "../frame_%04d.png", tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(FileNotFoundError, match="directory not found"):
        tools.sequence_to_video(tmp_path / "gone", "*.png", tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(FileNotFoundError, match="first frame not found"):
        tools.sequence_to_video(frames, "frame_%04d.png", tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(FileNotFoundError, match="no files match"):
        tools.sequence_to_video(frames, "*.png", tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)


def test_parse_chapters() -> None:
    assert tools.parse_chapters("0:00 Intro\n1:30 Middle\n# comment\n\n01:03:00.500 Outro\n") == [
        (0.0, "Intro"),
        (90.0, "Middle"),
        (3780.5, "Outro"),
    ]
    assert tools.parse_chapters("5.5 Five seconds\n") == [(5.5, "Five seconds")]
    with pytest.raises(ValueError, match="missing title"):
        tools.parse_chapters("0:10\n")
    with pytest.raises(ValueError, match="bad time"):
        tools.parse_chapters("1:2:3:4 Bad\n")
    with pytest.raises(ValueError, match="bad time"):
        tools.parse_chapters("abc Bad\n")
    with pytest.raises(ValueError, match="at least 1 s apart"):
        tools.parse_chapters("0:00 A\n0:00 B\n")


def test_write_metadata_chapters_and_tags(tmp_path: Path, media: dict[str, Path]) -> None:
    from vicp.core.media.ffmpeg import run as ffmpeg_run_args

    tagged = tools.write_metadata(
        media["clip"],
        tmp_path / "tagged.mp4",
        chapters=[(0.0, "Intro"), (0.4, "Body")],
        tags={"title": "Episode 1", "artist": "vicp"},
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert tagged["ok"] is True and tagged["chapters_written"] == 2
    out = ffmpeg_run_args([FF, "-v", "error", "-i", str(tmp_path / "tagged.mp4"), "-f", "ffmetadata", "-"])
    text = out.stdout.decode()
    assert "title=Episode 1" in text and "artist=vicp" in text
    assert "START=400" in text and "END=1000" in text  # last chapter ends at duration

    cleared = tools.write_metadata(
        tmp_path / "tagged.mp4",
        tmp_path / "cleared.mp4",
        clear_chapters=True,
        tags={"comment": "no chapters"},
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert cleared["ok"] is True and cleared["chapters_written"] == 0

    tags_only = tools.write_metadata(
        media["clip"], tmp_path / "tags-only.mp4", tags={"title": "Just a title"}, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert tags_only["ok"] is True and tags_only["chapters_written"] == 0

    with pytest.raises(ValueError, match="cannot hold chapters"):
        tools.write_metadata(media["clip"], tmp_path / "x.wav", chapters=[(0.0, "A")], ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="unsupported tag keys"):
        tools.write_metadata(media["clip"], tmp_path / "x.mp4", tags={"bogus": "x"}, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_filter_listing_failure_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    # A failing ffmpeg probe must read as "no filters known", never as fake ones.
    class _Failed:
        returncode = 1
        stdout = ""

    monkeypatch.setattr(ffmpeg_mod.subprocess, "run", lambda *_a, **_k: _Failed())
    assert ffmpeg_mod.has_filter("/fake/ffmpeg-probe-fails", "xfade") is False


# -------------------------------------------------------------------------------------- colour


def _hdr_clip(path: Path) -> Path:
    """A tiny HDR10 (PQ/BT.2020) clip generated from lavfi."""
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x36:rate=30:duration=1",
        "-vf",
        "format=yuv420p10le,zscale=tin=bt709:min=bt709:pin=bt709:t=smpte2084:m=bt2020nc:p=bt2020:r=full",
        "-c:v",
        "libx265",
        "-x265-params",
        "log-level=error",
        "-color_trc",
        "smpte2084",
        "-colorspace",
        "bt2020nc",
        "-color_primaries",
        "bt2020",
        str(path),
    )
    return path


def _identity_cube(path: Path) -> Path:
    """A 2x2x2 identity .cube LUT for grade tests."""
    lines = ["LUT_3D_SIZE 2"]
    for b in (0.0, 1.0):
        for g in (0.0, 1.0):
            for r in (0.0, 1.0):
                lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_tone_map_hdr_to_sdr(tmp_path: Path, media: dict[str, Path]) -> None:
    hdr = _hdr_clip(tmp_path / "hdr.mp4")
    out = tools.tone_map_to_sdr(hdr, tmp_path / "sdr.mp4", ffmpeg_bin=FF, ffprobe_bin=FP, preset="ultrafast")
    assert out["ok"] is True and out["algorithm"] == "hable" and out["hdr_detected"] is True
    # An SDR source is re-tagged, not an error.
    sdr = tools.tone_map_to_sdr(media["clip"], tmp_path / "retag.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert sdr["ok"] is True and sdr["hdr_detected"] is False
    # bt709 is ffmpeg's default, so the tag may be omitted entirely - either way not HDR.
    assert _video(tmp_path / "retag.mp4").get("color_transfer") in (None, "bt709")
    video = _video(tmp_path / "sdr.mp4")
    assert video["pix_fmt"] == "yuv420p"
    assert video.get("color_transfer") == "bt709"
    mobius = tools.tone_map_to_sdr(
        hdr, tmp_path / "mob.mp4", algorithm="mobius", peak_nits=200, ffmpeg_bin=FF, ffprobe_bin=FP, preset="ultrafast"
    )
    assert mobius["ok"] is True
    with pytest.raises(ValueError, match="unsupported tone-map"):
        tools.tone_map_to_sdr(hdr, tmp_path / "x.mp4", algorithm="clip", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="peak_nits"):
        tools.tone_map_to_sdr(hdr, tmp_path / "x.mp4", peak_nits=0, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_measure_levels_and_legalize(tmp_path: Path, media: dict[str, Path]) -> None:
    levels = tools.measure_levels(media["clip"], ffmpeg_bin=FF, ffprobe_bin=FP)
    # testsrc2 is saturated, so even the fixture can have sub-16 luma: the
    # measurement reports real extremes, it does not normalize them.
    assert levels["y"][0] is not None and levels["y"][1] is not None
    assert 0 <= levels["y"][0] <= levels["y"][1] <= 255
    assert isinstance(levels["has_illegal_samples"], bool)

    # A full-range source has samples outside limited range, so it is illegal.
    full = tmp_path / "full.mp4"
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x36:rate=30:duration=1",
        "-vf",
        "format=yuvj420p",
        "-color_range",
        "pc",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuvj420p",
        str(full),
    )
    assert tools.measure_levels(full, ffmpeg_bin=FF, ffprobe_bin=FP)["has_illegal_samples"] is True

    for standard in ("bt709", "ebu-r103"):
        # Lossless (crf=0) so the measured levels are the clamp itself: a
        # lossy encode rings around clamped edges and can push samples back out.
        out = tools.legalize_range(
            full,
            tmp_path / f"legal-{standard}.mp4",
            standard=standard,
            crf=0,
            ffmpeg_bin=FF,
            ffprobe_bin=FP,  # type: ignore[arg-type]
        )
        assert out["ok"] is True and out["standard"] == standard
        assert out["levels"]["has_illegal_samples"] is False
    with pytest.raises(ValueError, match="unsupported standard"):
        tools.legalize_range(full, tmp_path / "x.mp4", standard="pal", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]

    # A source with sound keeps its audio stream (copy) through legalization.
    legal_audio = tools.legalize_range(media["clip"], tmp_path / "legal-audio.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert legal_audio["ok"] is True and _has_audio(tmp_path / "legal-audio.mp4")


def test_apply_grade_with_and_without_lut(tmp_path: Path, media: dict[str, Path]) -> None:
    graded = tools.apply_grade(
        media["clip"],
        tmp_path / "graded.mp4",
        contrast=1.2,
        saturation=0.8,
        gamma=1.1,
        brightness=0.05,
        exposure=0.3,
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert graded["ok"] is True and graded["grade"]["contrast"] == 1.2
    lut = _identity_cube(tmp_path / "identity.cube")
    with_lut = tools.apply_grade(
        media["clip"], tmp_path / "graded-lut.mp4", lut_path=str(lut), ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert with_lut["ok"] is True and with_lut["grade"]["lut"] == str(lut)
    with pytest.raises(ValueError, match="positive"):
        tools.apply_grade(media["clip"], tmp_path / "x.mp4", contrast=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="lut not found"):
        tools.apply_grade(
            media["clip"], tmp_path / "x.mp4", lut_path=str(tmp_path / "nope.cube"), ffmpeg_bin=FF, ffprobe_bin=FP
        )


# -------------------------------------------------------------------------------------- cluster 5


def test_look_frames_sheet_and_compare(tmp_path: Path, media: dict[str, Path]) -> None:
    sheet = tools.look_frames(
        media["clip"], tmp_path / "sheet.png", cols=2, rows=2, tile_w=160, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert sheet["ok"] is True and sheet["tiles"] == 4 and sheet["compared"] is False
    with Image.open(tmp_path / "sheet.png") as img:
        assert img.size == (2 * (160 + 4), 2 * (90 + 4))  # tiles at source aspect, 4 px gaps
    picked = tools.look_frames(
        media["clip"], tmp_path / "picked.png", times=[0.0, 0.5], cols=2, rows=1, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert picked["tiles"] == 2
    compared = tools.look_frames(
        media["clip"],
        tmp_path / "cmp.png",
        times=[0.2],
        cols=2,
        rows=1,
        tile_w=160,
        compare_path=media["silent"],
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert compared["compared"] is True
    with pytest.raises(ValueError, match=r"1\.\.2 entries"):
        tools.look_frames(
            media["clip"], tmp_path / "x.png", times=[0.1] * 5, cols=2, rows=1, ffmpeg_bin=FF, ffprobe_bin=FP
        )
    with pytest.raises(ValueError, match="non-negative"):
        tools.look_frames(media["clip"], tmp_path / "x.png", times=[-1.0], ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="cols, rows and tile_w"):
        tools.look_frames(media["clip"], tmp_path / "x.png", cols=0, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_grid_composite(tmp_path: Path, media: dict[str, Path]) -> None:
    grid = tools.grid_composite(
        [media["clip"], media["silent"], media["head"]],
        tmp_path / "grid.png",
        cols=2,
        cell_w=160,
        cell_h=90,
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert grid["ok"] is True and grid["grid"] == [2, 2] and grid["cells"] == 3
    with Image.open(tmp_path / "grid.png") as img:
        assert img.size == (320, 180)
    plain = tools.grid_composite([media["clip"]], tmp_path / "plain.png", label=False, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert plain["grid"] == [2, 1]
    with pytest.raises(ValueError, match="at least one input"):
        tools.grid_composite([], tmp_path / "x.png", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="cols, cell_w"):
        tools.grid_composite([media["clip"]], tmp_path / "x.png", cell_w=8, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_waveform_video_and_spectrum_still(tmp_path: Path, media: dict[str, Path]) -> None:
    video = tools.waveform_video(
        media["tone"], tmp_path / "wave.mp4", width=320, height=180, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert video["ok"] is True and (
        _video(tmp_path / "wave.mp4")["width"],
        _video(tmp_path / "wave.mp4")["height"],
    ) == (320, 180)
    still = tools.waveform_video(
        media["clip"],
        tmp_path / "spec.png",
        mode="spectrum",
        at_s=0.2,
        window_s=0.5,
        width=320,
        height=180,
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert still["ok"] is True and (tmp_path / "spec.png").is_file()
    with pytest.raises(ValueError, match="no audio stream"):
        tools.waveform_video(media["silent"], tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="unsupported waveform mode"):
        tools.waveform_video(media["tone"], tmp_path / "x.mp4", mode="bars", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="even"):
        tools.waveform_video(media["tone"], tmp_path / "x.mp4", width=321, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="fps"):
        tools.waveform_video(media["tone"], tmp_path / "x.mp4", fps=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="window_s"):
        tools.waveform_video(media["tone"], tmp_path / "x.mp4", window_s=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="at_s"):
        tools.waveform_video(media["tone"], tmp_path / "x.mp4", at_s=-1, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="invalid colour"):
        tools.waveform_video(media["tone"], tmp_path / "x.mp4", color="blue", ffmpeg_bin=FF, ffprobe_bin=FP)


def test_sphere_view(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tools.sphere_view(
        media["clip"], tmp_path / "sphere.mp4", yaw=30, pitch=10, h_fov=120, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert out["ok"] is True and out["view"]["yaw"] == 30 and out["view"]["size"] == [80, 46]
    tools.sphere_view(media["clip"], tmp_path / "exact.mp4", width=64, height=64, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert (_video(tmp_path / "exact.mp4")["width"], _video(tmp_path / "exact.mp4")["height"]) == (64, 64)
    with pytest.raises(ValueError, match="yaw and pitch"):
        tools.sphere_view(media["clip"], tmp_path / "x.mp4", yaw=200, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="h_fov"):
        tools.sphere_view(media["clip"], tmp_path / "x.mp4", h_fov=0, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_stabilize_video(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tools.stabilize_video(media["clip"], tmp_path / "stable.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert out["ok"] is True and out["passes"] == 2 and _has_audio(tmp_path / "stable.mp4")
    assert not list(tmp_path.glob("*.trf"))  # transform file cleaned up
    silent = tools.stabilize_video(
        media["silent"], tmp_path / "stable-silent.mp4", crop="keep", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert silent["ok"] is True and not _has_audio(tmp_path / "stable-silent.mp4")
    with pytest.raises(ValueError, match="shakiness"):
        tools.stabilize_video(media["clip"], tmp_path / "x.mp4", shakiness=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="accuracy"):
        tools.stabilize_video(media["clip"], tmp_path / "x.mp4", accuracy=99, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="smoothing"):
        tools.stabilize_video(media["clip"], tmp_path / "x.mp4", smoothing=-1, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="crop mode"):
        tools.stabilize_video(media["clip"], tmp_path / "x.mp4", crop="fill", ffmpeg_bin=FF, ffprobe_bin=FP)  # type: ignore[arg-type]


def test_speed_ramp(tmp_path: Path, media: dict[str, Path]) -> None:
    out = tools.speed_ramp(
        media["clip"], tmp_path / "ramp.mp4", [(0.0, 0.5, 2.0), (0.5, 1.0, 0.5)], ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert out["ok"] is True and out["segments"] == [[0.0, 0.5, 2.0], [0.5, 1.0, 0.5]]
    assert _duration(tmp_path / "ramp.mp4") == pytest.approx(0.25 + 1.0, abs=0.2)
    assert _has_audio(tmp_path / "ramp.mp4")
    slow = tools.speed_ramp(media["silent"], tmp_path / "slow.mp4", [(0.0, 1.0, 0.25)], ffmpeg_bin=FF, ffprobe_bin=FP)
    assert slow["ok"] is True and not _has_audio(tmp_path / "slow.mp4")
    with pytest.raises(ValueError, match="at least one segment"):
        tools.speed_ramp(media["clip"], tmp_path / "x.mp4", [], ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="invalid segment"):
        tools.speed_ramp(media["clip"], tmp_path / "x.mp4", [(0.5, 0.5, 1.0)], ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="sorted"):
        tools.speed_ramp(
            media["clip"], tmp_path / "x.mp4", [(0.4, 0.8, 1.0), (0.2, 0.3, 1.0)], ffmpeg_bin=FF, ffprobe_bin=FP
        )
    with pytest.raises(ValueError, match="factor"):
        tools.speed_ramp(media["clip"], tmp_path / "x.mp4", [(0.0, 0.5, 0.0)], ffmpeg_bin=FF, ffprobe_bin=FP)


def test_loop_clip_modes(tmp_path: Path, media: dict[str, Path]) -> None:
    trio = tools.loop_clip(media["clip"], tmp_path / "trio.mp4", times=3, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert trio["ok"] is True and trio["times"] == 3
    assert _duration(tmp_path / "trio.mp4") == pytest.approx(3.0, abs=0.3)
    trimmed = tools.loop_clip(media["clip"], tmp_path / "trimmed.mp4", duration_s=2.5, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert trimmed["times"] == 3 and _duration(tmp_path / "trimmed.mp4") == pytest.approx(2.5, abs=0.2)
    cross = tools.loop_clip(
        media["clip"], tmp_path / "cross.mp4", times=2, crossfade_s=0.2, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert cross["ok"] is True and _duration(tmp_path / "cross.mp4") == pytest.approx(1.8, abs=0.2)
    boom = tools.loop_clip(media["clip"], tmp_path / "boom.mp4", boomerang=True, ffmpeg_bin=FF, ffprobe_bin=FP)
    assert boom["boomerang"] is True and _duration(tmp_path / "boom.mp4") == pytest.approx(2.0, abs=0.3)
    boom_silent = tools.loop_clip(
        media["silent"], tmp_path / "boom-silent.mp4", boomerang=True, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert boom_silent["ok"] is True and not _has_audio(tmp_path / "boom-silent.mp4")
    with pytest.raises(ValueError, match="boomerang takes no"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", times=2, boomerang=True, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="exactly one of"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="times must be"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", times=0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="crossfade needs"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", times=1, crossfade_s=0.1, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="shorter than the clip"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", times=2, crossfade_s=5.0, ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="crossfade_s must be non-negative"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", times=2, crossfade_s=-1.0, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_loop_clip_duration_from_zero_length_source(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tools._media_info

    def fake(fp: str, path: Path) -> tools.MediaInfo:
        info = real(fp, path)
        return tools.MediaInfo(info.width, info.height, info.fps, 0.0, info.has_audio)

    monkeypatch.setattr(tools, "_media_info", fake)
    with pytest.raises(ValueError, match="zero-duration"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", duration_s=2.0, ffmpeg_bin=FF, ffprobe_bin=FP)


def test_broll_insert(tmp_path: Path, media: dict[str, Path]) -> None:
    main = _make_clip(tmp_path / "main.mp4", seconds=2.0)
    broll = _make_clip(tmp_path / "broll.mp4", seconds=0.5, size="80x45")
    out = tools.broll_insert(
        main, broll, [(0.2, 0.6), (1.0, 1.4)], tmp_path / "broll-out.mp4", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert out["ok"] is True and out["windows"] == [[0.2, 0.6], [1.0, 1.4]]
    assert _duration(tmp_path / "broll-out.mp4") == pytest.approx(2.0, abs=0.2)
    single = tools.broll_insert(main, broll, [(0.0, 0.5)], tmp_path / "single.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert single["ok"] is True
    silent_main = tools.broll_insert(
        media["silent"], media["clip"], [(0.0, 0.3)], tmp_path / "silent.mp4", ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert silent_main["ok"] is True and not _has_audio(tmp_path / "silent.mp4")
    with pytest.raises(ValueError, match="at least one window"):
        tools.broll_insert(main, broll, [], tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="invalid window"):
        tools.broll_insert(main, broll, [(0.5, 0.5)], tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="sorted"):
        tools.broll_insert(main, broll, [(0.6, 0.8), (0.2, 0.4)], tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    with pytest.raises(ValueError, match="exceeds the A-roll duration"):
        tools.broll_insert(main, broll, [(1.5, 9.0)], tmp_path / "x.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)


def test_cluster5_remaining_branches(tmp_path: Path, media: dict[str, Path]) -> None:
    # apply_grade on a silent source (no audio-map branch).
    graded_silent = tools.apply_grade(media["silent"], tmp_path / "grade-silent.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert graded_silent["ok"] is True and not _has_audio(tmp_path / "grade-silent.mp4")

    # sphere_view: invalid size raises; a silent source skips the audio map.
    with pytest.raises(ValueError, match="at least 2"):
        tools.sphere_view(media["clip"], tmp_path / "x.mp4", width=1, height=2, ffmpeg_bin=FF, ffprobe_bin=FP)
    sphere_silent = tools.sphere_view(media["silent"], tmp_path / "sphere-silent.mp4", ffmpeg_bin=FF, ffprobe_bin=FP)
    assert sphere_silent["ok"] is True and not _has_audio(tmp_path / "sphere-silent.mp4")

    # atempo staging: its own guard, and both the >2x and <0.5x loops.
    with pytest.raises(ValueError, match="speed factor must be positive"):
        tools._atempo_chain(0.0)
    assert tools._atempo_chain(4.0) == ["atempo=2.0", "atempo=2.000000"]
    assert tools._atempo_chain(0.25) == ["atempo=0.5", "atempo=0.500000"]
    ramped = tools.speed_ramp(
        media["clip"],
        tmp_path / "ramp-extreme.mp4",
        [(0.0, 0.25, 4.0), (0.25, 1.0, 0.25)],
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
    )
    assert ramped["ok"] is True and _has_audio(tmp_path / "ramp-extreme.mp4")

    # loop: invalid duration and a crossfade without audio.
    with pytest.raises(ValueError, match="duration_s must be positive"):
        tools.loop_clip(media["clip"], tmp_path / "x.mp4", duration_s=0.0, ffmpeg_bin=FF, ffprobe_bin=FP)
    cross_silent = tools.loop_clip(
        media["silent"], tmp_path / "cross-silent.mp4", times=2, crossfade_s=0.2, ffmpeg_bin=FF, ffprobe_bin=FP
    )
    assert cross_silent["ok"] is True and not _has_audio(tmp_path / "cross-silent.mp4")
