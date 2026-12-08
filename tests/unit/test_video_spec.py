"""Tests for the fframes Video contract (``vicp.core.video_spec``)."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vicp.config import Settings
from vicp.core.lottie import parse_lottie
from vicp.core.media.audio import render_video_layer_audio
from vicp.core.media.compositor import Compositor
from vicp.core.scene_graph import Scene, ScenePlan
from vicp.core.schemas import Timeline, VideoSource
from vicp.core.video_spec import (
    FrameContext,
    SpecVideo,
    Video,
    VideoSpec,
    duration_frames,
    frame_context,
    lottie_duration,
    reverse_range,
    reversed_source_frames,
    text_context,
    to_dict,
    validate,
    validate_video,
)

BASE = VideoSpec(fps=30.0, width=1920, height=1080, background="#000000", duration_s=2.0, audio_path=None)

# 100x80 at 30 fps, frames [0, 60): one red dot sliding from x=0 (frame 0) to x=10 (frame 10).
TINY_LOTTIE: dict[str, Any] = {
    "w": 100,
    "h": 80,
    "fr": 30,
    "ip": 0,
    "op": 60,
    "layers": [
        {
            "ty": 4,
            "nm": "dot",
            "ip": 0,
            "op": 60,
            "ks": {},
            "shapes": [
                {
                    "ty": "gr",
                    "it": [
                        {
                            "ty": "el",
                            "p": {"a": 1, "k": [{"t": 0, "s": [0, 0], "e": [10, 0]}, {"t": 10, "s": [10, 0]}]},
                            "s": {"a": 0, "k": [4, 4]},
                        },
                        {"ty": "fl", "c": {"a": 0, "k": [1, 0, 0, 1]}},
                    ],
                }
            ],
        }
    ],
}


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _write_text(path: Path, text: str) -> Path:
    return _write(path, text.encode("utf-8"))


def _write_lottie(path: Path, data: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(TINY_LOTTIE if data is None else data), encoding="utf-8")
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


# ------------------------------------------------------------------------------- lottie media


def test_get_lottie_renders_a_lottie_file(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_lottie(media / "anim" / "spin.json")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    markup = ctx.get_lottie("anim/spin")
    assert markup is not None
    assert markup.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="80"')
    assert '<circle cx="0.0" cy="0.0" r="2.0" fill="#ff0000"/>' in markup
    assert ctx.get_lottie("anim/spin.json") == markup


def test_get_lottie_defaults_to_the_context_frame(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_lottie(media / "spin.json")
    ctx = frame_context(BASE, 5, media_dir=str(media))
    assert ctx.get_lottie("spin") == ctx.get_lottie("spin", 5)
    assert 'cx="5.0"' in (ctx.get_lottie("spin") or "")
    assert 'cx="0.0"' in (ctx.get_lottie("spin", 0) or "")


def test_get_lottie_clamps_the_frame_into_the_animation_range(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_lottie(media / "spin.json")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_lottie("spin", -5) == ctx.get_lottie("spin", 0)
    assert ctx.get_lottie("spin", 10_000) == ctx.get_lottie("spin", 59)  # op is exclusive: last frame 59


def test_get_lottie_returns_none_for_missing_wrong_kind_and_no_dir(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write(media / "photo.png")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_lottie("missing") is None
    assert ctx.get_lottie("photo.png") is None  # .json is the only allowed extension here
    assert frame_context(BASE, 0).get_lottie("spin") is None


def test_get_lottie_rejects_traversal_and_absolute(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    secret = _write_lottie(tmp_path / "secret.json")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_lottie("../secret.json") is None
    assert ctx.get_lottie("sub/../secret.json") is None
    assert ctx.get_lottie("..") is None
    assert ctx.get_lottie(str(secret)) is None  # posix absolute
    assert ctx.get_lottie("C:\\secret.json") is None  # windows absolute


def test_get_lottie_returns_none_for_unusable_json(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write(media / "broken.json", b"{not json")
    _write_lottie(media / "not-a-lottie.json", {"hello": "world"})
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_lottie("broken") is None
    assert ctx.get_lottie("not-a-lottie") is None


def test_lottie_duration_is_the_animation_length_in_seconds() -> None:
    anim = parse_lottie({**TINY_LOTTIE, "fr": 25, "ip": 10, "op": 60})
    assert lottie_duration(anim) == 2.0


# ------------------------------------------------------------------------------- subtitle phrase

SUBS_SRT = """\
1
00:00:00,000 --> 00:00:02,000
First line

2
00:00:02,500 --> 00:00:04,000
Second line
"""

SUBS_VTT = """\
WEBVTT

00:00:00.000 --> 00:00:02.000
First line

00:00:02.500 --> 00:00:04.000
Second line
"""

LONG_BASE = replace(BASE, duration_s=5.0)  # a context long enough to reach the second cue


def test_get_subtitle_phrase_at_a_cue(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_text(media / "subs.srt", SUBS_SRT)
    _write_text(media / "subs.vtt", SUBS_VTT)
    ctx = frame_context(LONG_BASE, 15, media_dir=str(media))  # 0.5 s
    assert ctx.get_subtitle_phrase("subs.srt") == "First line"
    assert ctx.get_subtitle_phrase("subs.vtt") == "First line"
    assert ctx.get_subtitle_phrase("subs", frame=75) == "Second line"  # 2.5 s


def test_get_subtitle_phrase_between_cues_uses_the_lookahead(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_text(media / "subs.srt", SUBS_SRT)
    ctx = frame_context(LONG_BASE, 66, media_dir=str(media))  # 2.2 s: in the gap between the cues
    assert ctx.get_subtitle_phrase("subs") == "Second line"  # the default 1.5 s reaches 2.5 s
    assert ctx.get_subtitle_phrase("subs", lookahead_s=0.1) is None  # stops at 2.3 s


def test_get_subtitle_phrase_without_lookahead_between_cues_is_none(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_text(media / "subs.srt", SUBS_SRT)
    ctx = frame_context(LONG_BASE, 66, media_dir=str(media))
    assert ctx.get_subtitle_phrase("subs", lookahead_s=0) is None
    assert ctx.get_subtitle_phrase("subs", lookahead_s=-5) is None  # negatives clamp to 0


def test_get_subtitle_phrase_joins_the_cues_in_the_window(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_text(
        media / "split.vtt",
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello\n\n00:00:01.200 --> 00:00:02.000\nworld\n",
    )
    ctx = frame_context(BASE, 15, media_dir=str(media))  # 0.5 s
    assert ctx.get_subtitle_phrase("split") == "Hello world"


def test_get_subtitle_phrase_defaults_to_the_context_frame(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_text(media / "subs.srt", SUBS_SRT)
    ctx = frame_context(LONG_BASE, 15, media_dir=str(media))  # 0.5 s
    assert ctx.get_subtitle_phrase("subs") == ctx.get_subtitle_phrase("subs", 15)
    assert ctx.get_subtitle_phrase("subs") == "First line"
    assert ctx.get_subtitle_phrase("subs", frame=75) == "Second line"


def test_get_subtitle_phrase_returns_none_when_missing_or_without_media_dir(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write_text(media / "subs.srt", SUBS_SRT)
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_subtitle_phrase("missing") is None
    assert frame_context(BASE, 0).get_subtitle_phrase("subs") is None


def test_get_subtitle_phrase_rejects_traversal_and_absolute(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    secret = _write_text(tmp_path / "secret.srt", SUBS_SRT)
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_subtitle_phrase("../secret.srt") is None
    assert ctx.get_subtitle_phrase("sub/../secret.srt") is None
    assert ctx.get_subtitle_phrase("..") is None
    assert ctx.get_subtitle_phrase(str(secret)) is None  # posix absolute
    assert ctx.get_subtitle_phrase("C:\\secret.srt") is None  # windows absolute


def test_get_subtitle_phrase_returns_none_for_unusable_files(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write(media / "binary.srt", b"\xff\xfe\x00not utf-8")
    _write_text(media / "empty.srt", "")
    _write_text(media / "plain.srt", "no timings here\n")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_subtitle_phrase("binary") is None
    assert ctx.get_subtitle_phrase("empty") is None
    assert ctx.get_subtitle_phrase("plain") is None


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


# ------------------------------------------------------------------------------- reverse frame mapping


def test_reverse_range_returns_frames_last_first() -> None:
    assert reverse_range(0, 5) == [4, 3, 2, 1, 0]
    assert reverse_range(2, 4) == [3, 2]
    assert reverse_range(7, 8) == [7]
    assert reverse_range(3, 3) == []


def test_reverse_range_rejects_an_inverted_range() -> None:
    with pytest.raises(ValueError, match="start_f must be <= end_f"):
        reverse_range(5, 4)


def test_reversed_source_frames_is_the_inverse_of_reverse_range() -> None:
    start, end = 10, 17
    assert [reversed_source_frames(start, end, local) for local in range(end - start)] == reverse_range(start, end)
    assert reversed_source_frames(0, 5, 0) == 4  # the first local frame is the last source frame
    assert reversed_source_frames(0, 5, 4) == 0


def test_reversed_source_frames_rejects_out_of_range_input() -> None:
    with pytest.raises(ValueError, match="source_start_f must be <= source_end_f"):
        reversed_source_frames(9, 8, 0)
    for local in (-1, 5):
        with pytest.raises(ValueError, match=r"local_f must be in \[0, 5\)"):
            reversed_source_frames(0, 5, local)
    with pytest.raises(ValueError):
        reversed_source_frames(4, 4, 0)  # an empty range has no local frames


# ------------------------------------------------------------------------------- synced video API


def test_get_video_synced_appends_the_frame_time(tmp_path: Path) -> None:
    media = tmp_path / "media"
    clip = _write(media / "clip.mp4")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_video_synced("clip", 45) == f"{clip.resolve()}#t=1.5"
    assert ctx.get_video_synced("clip.mp4", 0) == f"{clip.resolve()}#t=0.0"
    assert ctx.get_video_synced("clip", -3) == f"{clip.resolve()}#t=0.0"  # negative frames read as frame 0
    unusable = frame_context(replace(BASE, fps=0.0), 0, media_dir=str(media))
    assert unusable.get_video_synced("clip", 10) == f"{clip.resolve()}#t=0.0"


def test_get_video_synced_rejects_wrong_kind_and_missing(tmp_path: Path) -> None:
    media = tmp_path / "media"
    _write(media / "subs.srt")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_video_synced("missing", 0) is None
    assert ctx.get_video_synced("subs.srt", 0) is None
    assert frame_context(BASE, 0).get_video_synced("clip", 0) is None


def test_get_video_synced_rejects_traversal_and_absolute(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    secret = _write(tmp_path / "secret.mp4")
    ctx = frame_context(BASE, 0, media_dir=str(media))
    assert ctx.get_video_synced("../secret.mp4", 0) is None
    assert ctx.get_video_synced("sub/../secret.mp4", 0) is None
    assert ctx.get_video_synced("..", 0) is None
    assert ctx.get_video_synced(str(secret), 0) is None  # posix absolute
    assert ctx.get_video_synced("C:\\secret.mp4", 0) is None  # windows absolute


# ------------------------------------------------------------------------------- compositor reverse path


def _video_timeline(*, reverse: bool, start_s: float = 0.0, end_s: float | None = 0.5) -> Timeline:
    """One 30-frame video layer over the 1 s, 30 fps test clip, fragment [start_s, end_s)."""
    return Timeline.model_validate(
        {
            "width": 160,
            "height": 90,
            "duration_f": 30,
            "background": "#000000",
            "layers": [
                {
                    "id": "v",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {
                        "kind": "video",
                        "asset": "clip",
                        "start_s": start_s,
                        "end_s": end_s,
                        "reverse": reverse,
                    },
                }
            ],
        }
    )


def _composited_frame(timeline: Timeline, f: int, media: dict[str, Path]) -> np.ndarray:
    compositor = Compositor(timeline, media.__getitem__)
    try:
        return compositor.frame(f)
    finally:
        compositor.close()


def test_video_source_reverse_defaults_to_forward() -> None:
    assert VideoSource(asset="clip.mp4").reverse is False
    assert VideoSource(asset="clip.mp4", reverse=True).reverse is True


def test_compositor_reverse_plays_the_fragment_backwards(media: dict[str, Path]) -> None:
    # The 15-frame fragment [0, 0.5 s) at 30 fps: local frame n shows source frame 14 - n.
    for f in (0, 6, 14):
        backwards = _composited_frame(_video_timeline(reverse=True), f, media)
        forwards = _composited_frame(_video_timeline(reverse=False), 14 - f, media)
        np.testing.assert_array_equal(backwards, forwards)
    assert not np.array_equal(
        _composited_frame(_video_timeline(reverse=True), 0, media),
        _composited_frame(_video_timeline(reverse=False), 0, media),
    )


def test_compositor_reverse_holds_a_sub_frame_fragment(media: dict[str, Path]) -> None:
    # [0.9, 0.91) is shorter than one frame at 30 fps, so there is nothing to reverse: hold the start.
    held = _composited_frame(_video_timeline(reverse=True, start_s=0.9, end_s=0.91), 5, media)
    forward = _composited_frame(_video_timeline(reverse=False, start_s=0.9, end_s=0.91), 0, media)
    np.testing.assert_array_equal(held, forward)


def test_compositor_reverse_reverses_the_layer_audio(media: dict[str, Path]) -> None:
    settings = Settings(data_dir=Path("/tmp"))
    forward_tl = _video_timeline(reverse=False)
    backward_tl = _video_timeline(reverse=True)
    forward = render_video_layer_audio(
        forward_tl, forward_tl.layers[0], media.__getitem__, settings.ffmpeg, settings.ffprobe
    )
    backward = render_video_layer_audio(
        backward_tl, backward_tl.layers[0], media.__getitem__, settings.ffmpeg, settings.ffprobe
    )
    assert forward is not None and backward is not None
    forward_samples, forward_start = forward
    backward_samples, backward_start = backward
    assert forward_start == backward_start == 0
    np.testing.assert_array_equal(backward_samples, forward_samples[::-1])


# ------------------------------------------------------------------------------- Video protocol

BASE_VIDEO = SpecVideo(fps=30.0, width=1920, height=1080, background="#000000", duration_s=2.0, audio_path=None)


class _DuckVideo:
    """A Video that is not a VideoSpec, to prove the protocol is structural."""

    fps = 30.0
    width = 640
    height = 360
    background = "#123456"

    def duration(self) -> float:
        return 1.0

    def audio(self) -> str | None:
        return None

    def render_frame(self, frame: int) -> FrameContext:
        return frame_context(BASE, frame)

    def define_scenes(self) -> ScenePlan:
        return ScenePlan()


def test_spec_video_satisfies_the_video_protocol() -> None:
    assert isinstance(BASE_VIDEO, Video)
    assert (BASE_VIDEO.fps, BASE_VIDEO.width, BASE_VIDEO.height) == (30.0, 1920, 1080)
    assert BASE_VIDEO.background == "#000000"
    assert isinstance(_DuckVideo(), Video)
    assert not isinstance(BASE, Video)  # a plain spec has no protocol methods


def test_spec_video_duration_and_audio_come_from_the_spec() -> None:
    assert BASE_VIDEO.duration() == 2.0
    assert BASE_VIDEO.audio() is None
    with_audio = replace(BASE_VIDEO, duration_s=2.5, audio_path="score.mp3")
    assert with_audio.duration() == 2.5
    assert with_audio.audio() == "score.mp3"


def test_spec_video_render_frame_returns_a_clamped_context() -> None:
    low = BASE_VIDEO.render_frame(-3)
    assert isinstance(low, FrameContext)
    assert low.spec is BASE_VIDEO
    assert (low.index, low.seconds) == (0, 0.0)
    mid = BASE_VIDEO.render_frame(7)
    assert mid.index == 7
    assert mid.seconds == pytest.approx(7 / 30)
    high = BASE_VIDEO.render_frame(10_000)
    assert high.index == 59  # 60 frames, last index 59
    assert high.seconds == pytest.approx(59 / 30)


def test_spec_video_define_scenes_without_scenes_is_an_empty_plan() -> None:
    plan = BASE_VIDEO.define_scenes()
    assert isinstance(plan, ScenePlan)
    assert plan.scenes == []
    assert plan.total_s == 0.0


def test_spec_video_define_scenes_lays_out_the_given_scenes() -> None:
    scenes = [Scene(name="intro", start_s=0.0, end_s=1.0), Scene(name="outro", start_s=1.0, end_s=2.5)]
    plan = replace(BASE_VIDEO, scenes=scenes).define_scenes()
    assert plan.scenes == scenes
    assert plan.scenes is not scenes  # a copy, not the field itself
    assert plan.total_s == 2.5
    assert plan.crossfades == []


def test_validate_video_accepts_a_usable_video() -> None:
    assert validate_video(BASE_VIDEO) == []
    assert validate_video(replace(BASE_VIDEO, audio_path="music.mp3")) == []
    assert validate_video(_DuckVideo()) == []  # reads the protocol, not VideoSpec fields


def test_validate_video_reports_protocol_problems() -> None:
    video = replace(BASE_VIDEO, fps=-1.0, width=0, height=-2, background="midnight", duration_s=0.0)
    errors = validate_video(video)
    assert len(errors) == 5
    assert any("fps" in error for error in errors)
    assert any("width" in error for error in errors)
    assert any("height" in error for error in errors)
    assert any("duration_s" in error for error in errors)
    assert any("background" in error for error in errors)
