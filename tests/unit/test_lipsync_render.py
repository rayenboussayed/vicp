"""Tests for the deterministic mouth-animation renderer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vicp.core.avatar import LipSyncPlan
from vicp.core.lipsync_render import LipSyncRender, _mouth_box, ffmpeg_args, mouth_states, render

RATE = 8000


def gated_sine(seconds: float = 1.0) -> np.ndarray:
    """A 220 Hz tone for the first half, silence for the second."""
    t = np.arange(round(seconds * RATE)) / RATE
    return np.where(t < seconds / 2, np.sin(2 * np.pi * 220 * t), 0.0)


def portrait(tmp_path: Path, size: tuple[int, int] = (90, 120)) -> Path:
    path = tmp_path / "portrait.png"
    Image.new("RGB", size, (200, 180, 160)).save(path)
    return path


def plan(frames: int = 30) -> LipSyncPlan:
    return LipSyncPlan(avatar_id="avatar-1", audio_asset="voice.wav", start_f=0, end_f=frames)


def pixels(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def test_mouth_states_follow_open_and_closed_phases() -> None:
    states = mouth_states(gated_sine(), RATE, fps=30, smoothing=0.0)
    assert len(states) == 30
    assert all(0.0 <= state.openness <= 1.0 for state in states)
    assert min(state.openness for state in states[:12]) > 0.9
    assert max(state.openness for state in states[18:]) == 0.0
    assert states[0].at_s == 0.0
    assert states[1].at_s == pytest.approx(1 / 30, abs=1e-6)
    assert all(0.6 <= state.width_scale <= 1.4 for state in states)


def test_smoothing_lags_the_envelope() -> None:
    raw = mouth_states(gated_sine(), RATE, smoothing=0.0)
    smooth = mouth_states(gated_sine(), RATE, smoothing=0.8)
    assert raw[15].openness == 0.0
    assert smooth[15].openness > 0.5  # still open just after the tone stops
    assert smooth[-1].openness < 0.1  # decayed by the end
    assert mouth_states(gated_sine(), RATE, smoothing=0.0) == raw


@pytest.mark.parametrize("smoothing", [-0.1, 1.0])
def test_smoothing_must_be_a_fraction(smoothing: float) -> None:
    with pytest.raises(ValueError, match="smoothing"):
        mouth_states(gated_sine(), RATE, smoothing=smoothing)


def test_mouth_states_reject_bad_rates() -> None:
    with pytest.raises(ValueError, match="rate"):
        mouth_states(gated_sine(), 0)
    with pytest.raises(ValueError, match="fps"):
        mouth_states(gated_sine(), RATE, fps=0)


def test_frame_count_matches_fps_times_duration() -> None:
    half_second = np.zeros(RATE // 2)
    assert len(mouth_states(half_second, RATE, fps=30)) == 15
    assert len(mouth_states(half_second, RATE, fps=24)) == 12
    assert mouth_states(np.zeros(0), RATE) == []


def test_stereo_is_averaged_to_mono() -> None:
    mono = gated_sine()
    stereo = np.stack([mono, mono], axis=1)
    assert [state.openness for state in mouth_states(stereo, RATE)] == [
        state.openness for state in mouth_states(mono, RATE)
    ]


def test_render_writes_one_png_per_plan_frame(tmp_path: Path) -> None:
    result = render(plan(frames=15), str(portrait(tmp_path)), gated_sine(), RATE, str(tmp_path / "frames"))
    assert isinstance(result, LipSyncRender)
    assert result.fps == 30
    assert len(result.frames) == 15
    assert result.output == str(tmp_path / "frames" / "frame_%05d.png")
    assert Path(result.frames[0]).name == "frame_00000.png"
    assert all(Path(frame).is_file() for frame in result.frames)


def test_frames_differ_between_open_and_closed(tmp_path: Path) -> None:
    source = portrait(tmp_path)
    result = render(plan(frames=30), str(source), gated_sine(), RATE, str(tmp_path / "frames"))
    original = pixels(source)
    assert not np.array_equal(pixels(result.frames[5]), original)  # mouth open over the tone
    assert np.array_equal(pixels(result.frames[29]), original)  # mouth closed again


def test_mouth_stays_inside_its_box(tmp_path: Path) -> None:
    source = portrait(tmp_path)
    box = (20, 70, 70, 100)
    result = render(plan(frames=30), str(source), gated_sine(), RATE, str(tmp_path / "frames"), mouth_box=box)
    original = pixels(source)
    for frame in result.frames:
        mask = np.any(pixels(frame) != original, axis=2)
        if not mask.any():
            continue
        rows, cols = np.nonzero(mask)
        assert box[0] <= cols.min() and cols.max() < box[2]
        assert box[1] <= rows.min() and rows.max() < box[3]


def test_default_mouth_box_stays_inside_the_portrait(tmp_path: Path) -> None:
    source = portrait(tmp_path)
    result = render(plan(frames=10), str(source), gated_sine(), RATE, str(tmp_path / "frames"))
    original = pixels(source)
    changed = np.zeros(original.shape[:2], dtype=bool)
    for frame in result.frames:
        changed |= np.any(pixels(frame) != original, axis=2)
    rows, cols = np.nonzero(changed)
    assert rows.size > 0
    assert cols.min() >= 0 and cols.max() < original.shape[1]
    assert original.shape[0] // 2 <= rows.min() and rows.max() < original.shape[0]


def test_render_rejects_an_invalid_plan(tmp_path: Path) -> None:
    bad = LipSyncPlan(avatar_id="", audio_asset="", start_f=4, end_f=4)
    with pytest.raises(ValueError, match="invalid lip-sync plan"):
        render(bad, str(portrait(tmp_path)), gated_sine(), RATE, str(tmp_path / "frames"))


def test_render_rejects_a_missing_or_broken_portrait(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="portrait"):
        render(plan(), str(tmp_path / "missing.png"), gated_sine(), RATE, str(tmp_path / "frames"))
    broken = tmp_path / "broken.png"
    broken.write_text("not an image")
    with pytest.raises(ValueError, match="portrait"):
        render(plan(), str(broken), gated_sine(), RATE, str(tmp_path / "frames"))


def test_render_rejects_a_mouth_box_outside_the_portrait(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mouth_box"):
        render(plan(), str(portrait(tmp_path)), gated_sine(), RATE, str(tmp_path), mouth_box=(0, 0, 500, 10))


def test_mouth_box_defaults_and_rejects_an_empty_portrait() -> None:
    assert _mouth_box((90, 120), None) == (30, 74, 60, 86)
    assert _mouth_box((90, 120), (10, 20, 30, 40)) == (10, 20, 30, 40)
    with pytest.raises(ValueError, match="non-empty"):
        _mouth_box((0, 10), None)


def test_render_rejects_empty_audio(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no samples"):
        render(plan(), str(portrait(tmp_path)), np.zeros(0), RATE, str(tmp_path / "frames"))


def test_render_removes_stale_frames(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    stale = frames_dir / "frame_99999.png"
    stale.write_bytes(b"old")
    render(plan(frames=5), str(portrait(tmp_path)), gated_sine(), RATE, str(frames_dir))
    assert not stale.exists()


def test_ffmpeg_args_muxes_frames_with_audio() -> None:
    result = LipSyncRender(frames=["frames/frame_00000.png"], fps=24, output="frames/frame_%05d.png")
    args = ffmpeg_args(result, "voice.wav", "out.mp4")
    assert args[0] == "ffmpeg"
    assert args[args.index("-framerate") + 1] == "24"
    assert args[args.index("-i") + 1] == "frames/frame_%05d.png"
    assert args[args.index("voice.wav") - 1] == "-i"
    assert args[-1] == "out.mp4"
    assert "-shortest" in args
