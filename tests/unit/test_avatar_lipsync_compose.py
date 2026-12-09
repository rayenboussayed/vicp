"""Unit: the avatar compose stage renders lip-sync frames when real media exists (OM #57)."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.handlers import (
    _audio_samples,
    _first_image,
    _wav_samples,
    avatar_compose_handler,
    avatar_compose_handler2,
)
from vicp.core.pipelines.runner import StageResult

RATE = 8000


def portrait(tmp_path: Path, size: tuple[int, int] = (90, 120)) -> Path:
    path = tmp_path / "portrait.png"
    Image.new("RGB", size, (200, 180, 160)).save(path)
    return path


def write_wav(path: Path, seconds: float = 0.5, rate: int = RATE, channels: int = 1, width: int = 2) -> Path:
    """A real PCM WAV written with the standard library, so no ffmpeg is needed."""
    frames = round(seconds * rate)
    tone = 0.4 * np.sin(2 * np.pi * 220 * np.arange(frames) / rate)
    if width == 1:
        payload: bytes = np.repeat((tone * 127 + 128).astype(np.uint8)[:, None], channels, axis=1).tobytes()
    elif width == 2:
        payload = np.repeat((tone * 32767).astype(np.int16)[:, None], channels, axis=1).tobytes()
    elif width == 4:
        payload = np.repeat((tone * 2147483647).astype(np.int32)[:, None], channels, axis=1).tobytes()
    else:
        payload = bytes(frames * channels * width)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(payload)
    return path


def compose_cp(tmp_path: Path, **data: Any) -> Checkpoint:
    base: dict[str, Any] = {
        "script": {"lines": ["hello world"]},
        "avatar": {"id": "a1"},
        "fps": 10,
        "out_dir": str(tmp_path / "out"),
    }
    base.update(data)
    return Checkpoint(stage="compose", data=base)


# --- compose: dry run vs rendered -------------------------------------------------

COMPOSE_KEYS = ("files", "rendered", "dry_run", "fps", "ffmpeg_args", "timeline")


def test_compose_dry_runs_when_media_is_missing() -> None:
    res = avatar_compose_handler(Checkpoint(stage="compose", data={"avatar": {"id": "a1"}}))
    assert res.ok and "no media rendered" in res.message
    compose = res.data["compose"]
    assert compose["rendered"] is False and compose["files"] == []
    assert compose["dry_run"] is True and compose["reason"] == "no avatar or voice media"
    assert compose["ffmpeg_args"] == []
    assert isinstance(compose["fps"], int) and compose["fps"] > 0


def test_compose_renders_lipsync_frames_from_the_checkpoint_span(tmp_path: Path) -> None:
    image = portrait(tmp_path)
    wav = write_wav(tmp_path / "voice.wav")
    cp = compose_cp(
        tmp_path,
        avatar={"id": "a1", "image_asset": str(image)},
        voice={"clips": [str(wav)]},
        lip_sync={"start_f": 2, "end_f": 8, "duration_s": 0.2},
    )
    res = avatar_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True and compose["dry_run"] is False
    assert compose["fps"] == 10 and len(compose["files"]) == 6
    assert all(Path(frame).is_file() for frame in compose["files"])
    assert all(Path(frame).parent == tmp_path / "out" / "lipsync_frames" for frame in compose["files"])
    args = compose["ffmpeg_args"]
    assert args[0] == "ffmpeg" and str(wav) in args
    assert args[-1] == str(tmp_path / "out" / "avatar_final.mp4")
    assert "reason" not in compose


def test_compose_derives_the_lipsync_span_from_duration(tmp_path: Path) -> None:
    image = portrait(tmp_path)
    wav = write_wav(tmp_path / "voice.wav")
    cp = compose_cp(
        tmp_path,
        avatar={"image_asset": str(image)},
        voice={"clips": [str(wav)]},
        lip_sync={"duration_s": 0.5},
    )
    assert avatar_compose_handler2(cp).ok
    compose = cp.data["compose"]
    assert compose["rendered"] is True and len(compose["files"]) == 5
    assert compose["timeline"]["layers"][1]["source"]["kind"] == "image"


def test_compose_without_out_dir_keeps_the_dry_run(tmp_path: Path) -> None:
    image = portrait(tmp_path)
    wav = write_wav(tmp_path / "voice.wav")
    cp = Checkpoint(
        stage="compose",
        data={"avatar": {"image_asset": str(image)}, "voice": {"clips": [str(wav)]}, "fps": 10},
    )
    assert avatar_compose_handler(cp).ok
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["files"] == []
    assert compose["reason"] == "no out_dir for the lip-sync frames"


def test_compose_undecodable_audio_keeps_the_dry_run(tmp_path: Path) -> None:
    image = portrait(tmp_path)
    bad = tmp_path / "voice.wav"
    bad.write_bytes(b"not audio")
    cp = compose_cp(tmp_path, avatar={"image_asset": str(image)}, voice={"clips": [str(bad)]})
    avatar_compose_handler(cp)
    compose = cp.data["compose"]
    assert compose["rendered"] is False
    assert compose["reason"] == "cannot decode audio voice.wav"


def test_compose_broken_portrait_keeps_the_dry_run(tmp_path: Path) -> None:
    broken = tmp_path / "portrait.png"
    broken.write_bytes(b"not an image")
    wav = write_wav(tmp_path / "voice.wav")
    cp = compose_cp(tmp_path, avatar={"image_asset": str(broken)}, voice={"clips": [str(wav)]})
    avatar_compose_handler(cp)
    compose = cp.data["compose"]
    assert compose["rendered"] is False
    assert compose["reason"].startswith("lip-sync render failed")


def test_compose_falls_back_to_the_timeline_when_lipsync_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("boom")

    monkeypatch.setattr("vicp.core.lipsync_render.render", boom)
    image = portrait(tmp_path)
    wav = write_wav(tmp_path / "voice.wav")
    cp = compose_cp(
        tmp_path,
        avatar={"image_asset": str(image)},
        voice={"clips": [str(wav)]},
        lip_sync={"duration_s": 0.5},
        width=320,
        height=180,
    )
    res = avatar_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True and "reason" not in compose
    assert compose["ffmpeg_args"] == []
    assert Path(compose["output_path"]).is_file()


GARBAGE: list[dict[str, Any]] = [
    {},
    {"avatar": "nope", "voice": 7, "lip_sync": "nope", "fps": "fast", "out_dir": 5, "duration_s": float("inf")},
    {"avatar": {"image_asset": 42}, "voice": {"clips": [None, 3, {}]}, "lip_sync": {"start_f": "a", "end_f": None}},
    {
        "avatar": {"image_asset": "/nope.png"},
        "voice": {"clips": ["/nope.wav"]},
        "lip_sync": {"start_f": -5, "end_f": float("nan")},
        "out_dir": "",
    },
    {
        "script": "not-a-dict",
        "caption_style": None,
        "platform": 12,
        "avatar_video": [],
        "source": 3.5,
        "lip_sync": {"avatar_id": 5, "model": []},
    },
]


@pytest.mark.parametrize("data", GARBAGE)
def test_compose_survives_garbage_with_every_data_key(data: dict[str, Any]) -> None:
    res = avatar_compose_handler(Checkpoint(stage="garbage", data=dict(data)))
    assert isinstance(res, StageResult) and res.data is not None
    compose = res.data["compose"]
    for key in COMPOSE_KEYS:
        assert key in compose
    assert compose["rendered"] is False and compose["files"] == []


# --- helpers ---------------------------------------------------------------------


def test_first_image_skips_non_images(tmp_path: Path) -> None:
    text = tmp_path / "notes.txt"
    text.write_text("x")
    image = portrait(tmp_path)
    assert _first_image(None, 5, text, image) == image
    assert _first_image(None, text) is None


def test_wav_samples_reads_pcm_variants(tmp_path: Path) -> None:
    mono = write_wav(tmp_path / "mono.wav")
    samples, rate = _wav_samples(mono)
    assert rate == RATE and samples.ndim == 1 and samples.size == round(0.5 * RATE)

    stereo = write_wav(tmp_path / "stereo.wav", channels=2)
    stereo_samples, _ = _wav_samples(stereo)
    assert stereo_samples.shape == samples.shape

    eight_bit = write_wav(tmp_path / "eight.wav", width=1)
    eight_samples, _ = _wav_samples(eight_bit)
    assert eight_samples.min() >= -1.0 and eight_samples.max() <= 1.0

    wide = write_wav(tmp_path / "wide.wav", width=3)
    assert _wav_samples(wide) is None


def test_wav_samples_rejects_garbage(tmp_path: Path) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    assert _wav_samples(bad) is None


def test_audio_samples_decodes_wav_without_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    decoded = _audio_samples(write_wav(tmp_path / "tone.wav"))
    assert decoded is not None and decoded[1] == RATE


def test_audio_samples_gives_none_without_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    assert _audio_samples(bad) is None


def test_audio_samples_falls_back_to_ffmpeg_for_other_formats(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    # The decoder goes by content, not suffix: a WAV named .mp3 exercises the ffmpeg path.
    renamed = write_wav(tmp_path / "tone.wav").rename(tmp_path / "tone.mp3")
    decoded = _audio_samples(renamed)
    assert decoded is not None and decoded[1] == 48_000


def test_audio_samples_gives_none_for_undecodable_audio(tmp_path: Path) -> None:
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    assert _audio_samples(bad) is None
