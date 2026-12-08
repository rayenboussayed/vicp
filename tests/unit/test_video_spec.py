"""Tests for the fframes Video contract (``vicp.core.video_spec``)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from vicp.core.video_spec import (
    FrameContext,
    VideoSpec,
    duration_frames,
    frame_context,
    text_context,
    to_dict,
    validate,
)

BASE = VideoSpec(fps=30.0, width=1920, height=1080, background="#000000", duration_s=2.0, audio_path=None)


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_duration_frames_rounds_to_nearest() -> None:
    assert duration_frames(BASE) == 60  # 2.0 s at 30 fps
    assert duration_frames(replace(BASE, fps=24.0, duration_s=1.02)) == 24  # 24.48 -> 24
    assert duration_frames(replace(BASE, fps=30.0, duration_s=0.99)) == 30  # 29.7 -> 30


def test_duration_frames_zero_for_unusable_spec() -> None:
    for spec in (
        replace(BASE, fps=0.0),
        replace(BASE, fps=-30.0),
        replace(BASE, fps=math.nan),
        replace(BASE, fps=math.inf),
        replace(BASE, duration_s=0.0),
        replace(BASE, duration_s=-1.0),
        replace(BASE, duration_s=math.nan),
        replace(BASE, duration_s=math.inf),
    ):
        assert duration_frames(spec) == 0


def test_validate_accepts_a_usable_spec() -> None:
    assert validate(BASE) == []
    assert validate(replace(BASE, audio_path="music.mp3")) == []


def test_validate_reports_every_problem() -> None:
    spec = VideoSpec(fps=-1.0, width=0, height=-2, background="midnight", duration_s=0.0, audio_path=None)
    errors = validate(spec)
    assert len(errors) == 5
    assert any("fps" in error for error in errors)
    assert any("width" in error for error in errors)
    assert any("height" in error for error in errors)
    assert any("duration_s" in error for error in errors)
    assert any("background" in error for error in errors)


def test_validate_rejects_non_finite_numbers() -> None:
    for spec in (
        replace(BASE, fps=math.nan),
        replace(BASE, fps=math.inf),
        replace(BASE, duration_s=math.nan),
        replace(BASE, duration_s=math.inf),
    ):
        assert len(validate(spec)) == 1


def test_validate_hex_background_forms() -> None:
    for good in ("#000000", "#fff", "#0e0e12", "#7c5cffaa"):
        assert validate(replace(BASE, background=good)) == []
    for bad in ("", "black", "ffffff", "#ggg", "#fffff", "0x000000"):
        errors = validate(replace(BASE, background=bad))
        assert len(errors) == 1
        assert "background" in errors[0]


def test_frame_context_clamps_into_range() -> None:
    low = frame_context(BASE, -3)
    assert (low.index, low.seconds) == (0, 0.0)
    assert low.spec is BASE
    mid = frame_context(BASE, 7)
    assert mid.index == 7
    assert mid.seconds == pytest.approx(7 / 30)
    high = frame_context(BASE, 10_000)
    assert high.index == 59  # 60 frames, last index 59
    assert high.seconds == pytest.approx(59 / 30)


def test_frame_context_carries_media_dir_and_scene() -> None:
    ctx = frame_context(BASE, 0, media_dir="/media", scene_name="intro")
    assert ctx.media_dir == "/media"
    assert ctx.scene_name == "intro"
    assert frame_context(BASE, 0).media_dir is None
    assert frame_context(BASE, 0).scene_name is None


def test_frame_context_without_frames_stays_at_zero() -> None:
    for spec in (
        replace(BASE, fps=0.0),
        replace(BASE, fps=-30.0),
        replace(BASE, fps=math.nan),
        replace(BASE, duration_s=0.0),
    ):
        ctx = frame_context(spec, 10)
        assert (ctx.index, ctx.seconds) == (0, 0.0)


def test_media_resolution_finds_files_by_kind(tmp_path: Path) -> None:
    media = tmp_path / "media"
    photo = _write(media / "photo.png")
    caps = _write(media / "CAPS.PNG")
    nested = _write(media / "sub" / "deep.jpg")
    voice = _write(media / "voice.wav")
    subs = _write(media / "subs.srt")
    clip = _write(media / "clip.mp4")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_image("photo") == str(photo.resolve())
    assert ctx.get_image("photo.png") == str(photo.resolve())
    assert ctx.get_image("CAPS.PNG") == str(caps.resolve())
    assert ctx.get_image("sub/deep") == str(nested.resolve())
    assert ctx.get_audio("voice") == str(voice.resolve())
    assert ctx.get_subtitles("subs") == str(subs.resolve())
    assert ctx.get_video("clip") == str(clip.resolve())


def test_media_resolution_rejects_wrong_kind_and_missing(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write(media / "photo.png")
    _write(media / "clip.mp4")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_image("clip.mp4") is None
    assert ctx.get_image("missing") is None
    assert ctx.get_audio("photo.png") is None
    assert ctx.get_video("photo") is None
    assert ctx.get_image("") is None


def test_media_resolution_without_media_dir() -> None:
    ctx = frame_context(BASE, 0)
    assert ctx.get_image("photo") is None
    assert ctx.get_audio("voice") is None


def test_media_resolution_handles_missing_dir(tmp_path: Path) -> None:
    ctx = frame_context(BASE, 0, media_dir=str(tmp_path / "nope"))
    assert ctx.get_image("photo") is None


def test_media_resolution_rejects_traversal_and_absolute(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    secret = _write(tmp_path / "secret.png")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_image("../secret.png") is None
    assert ctx.get_image("sub/../secret.png") is None
    assert ctx.get_image("..") is None
    assert ctx.get_image(str(secret)) is None  # posix absolute
    assert ctx.get_image("C:\\secret.png") is None  # windows absolute


def test_media_resolution_follows_symlinks_only_inside(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    secret = _write(tmp_path / "secret.png")
    real = _write(media / "real.png")
    link = media / "link.png"
    alias = media / "alias.png"
    try:
        link.symlink_to(secret)
        alias.symlink_to(real)
    except OSError:
        pytest.skip("symlinks not supported here")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_image("link.png") is None  # escapes the media dir
    assert ctx.get_image("alias.png") == str(real.resolve())


def test_text_context_includes_frame_metadata() -> None:
    ctx = frame_context(BASE, 45)  # 1.5 s at 30 fps
    assert text_context(ctx, "Hello") == {
        "text": "Hello",
        "timecode": "00:00:01.500",
        "frame_label": "Frame 45",
        "scene": "",
    }
    named = frame_context(BASE, 0, scene_name="intro")
    assert text_context(named, "") == {
        "text": "",
        "timecode": "00:00:00.000",
        "frame_label": "Frame 0",
        "scene": "intro",
    }


def test_text_context_timecode_spans_hours() -> None:
    ctx = FrameContext(spec=replace(BASE, fps=1.0), index=0, seconds=3661.25)
    assert text_context(ctx, "t")["timecode"] == "01:01:01.250"


def test_text_context_timecode_clamps_negative_and_non_finite() -> None:
    for seconds in (-5.0, math.nan, math.inf):
        ctx = FrameContext(spec=BASE, index=0, seconds=seconds)
        assert text_context(ctx, "t")["timecode"] == "00:00:00.000"


def test_to_dict_serialises_every_field() -> None:
    assert to_dict(replace(BASE, audio_path="track.mp3")) == {
        "fps": 30.0,
        "width": 1920,
        "height": 1080,
        "background": "#000000",
        "duration_s": 2.0,
        "audio_path": "track.mp3",
    }
    assert to_dict(BASE)["audio_path"] is None
