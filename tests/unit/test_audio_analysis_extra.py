"""Mix analysis extras: short-term LUFS, per-scene loudness, waveform PNG and tracks at a time."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vicp.core.audio_analysis import per_scene_loudness, short_term_lufs, tracks_at_time, waveform_png

RATE = 1000
FLOOR = -70.0


def _tone(seconds: float = 1.0, freq: float = 100.0, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (amplitude * np.sin(2 * math.pi * freq * t)).astype(np.float64)


def test_short_term_lufs_window_count() -> None:
    samples = np.ones(5 * RATE)
    assert len(short_term_lufs(samples, RATE)) == 5  # one value per 1 s hop
    assert len(short_term_lufs(samples, RATE, window_s=1.0)) == 5
    # partial last window: 5.5 s still gives one value for the trailing half second
    assert len(short_term_lufs(np.ones(int(5.5 * RATE)), RATE)) == 6


def test_short_term_lufs_empty() -> None:
    assert short_term_lufs(np.array([], dtype=np.float64), RATE) == []


def test_short_term_lufs_silence_floor() -> None:
    assert short_term_lufs(np.zeros(3 * RATE), RATE) == [FLOOR] * 3


def test_short_term_lufs_ramp_is_monotonic() -> None:
    t = np.arange(10 * RATE) / RATE
    ramp = np.sin(2 * math.pi * 100 * t) * np.linspace(0.0, 1.0, t.size)  # tone fading up
    values = short_term_lufs(ramp, RATE, window_s=1.0)
    assert len(values) == 10
    assert all(b >= a for a, b in itertools.pairwise(values))
    assert values[-1] > values[0] + 10


def test_short_term_lufs_tone_reads_as_loudness() -> None:
    value = short_term_lufs(_tone(amplitude=0.5), RATE)[0]
    # 0.5 amplitude sine: mean square 0.125 -> about -9.7 LUFS before K-weighting
    assert -15.0 < value < -5.0


def test_short_term_lufs_stereo_averages_channels() -> None:
    sine = _tone()
    stereo = np.stack([sine, sine], axis=1)
    assert short_term_lufs(stereo, RATE) == pytest.approx(short_term_lufs(sine, RATE))


def test_short_term_lufs_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="rate"):
        short_term_lufs(np.ones(10), 0)
    with pytest.raises(ValueError, match="window"):
        short_term_lufs(np.ones(10), RATE, window_s=0.0)


def test_per_scene_loudness_silence_vs_tone() -> None:
    tone = _tone()
    quiet = per_scene_loudness(np.zeros(RATE), RATE, [(0.0, 1.0)])[0]
    loud = per_scene_loudness(tone, RATE, [(0.0, 1.0)])[0]
    assert quiet == {"start_s": 0.0, "end_s": 1.0, "lufs": FLOOR, "peak_db": FLOOR}
    assert loud["lufs"] > quiet["lufs"] + 20
    assert loud["peak_db"] == pytest.approx(20 * math.log10(np.max(np.abs(tone))), abs=1e-3)


def test_per_scene_loudness_clips_to_audio_length() -> None:
    scenes = per_scene_loudness(_tone(), RATE, [(-1.0, 0.5), (0.5, 99.0), (2.0, 3.0)])
    assert (scenes[0]["start_s"], scenes[0]["end_s"]) == (0.0, 0.5)
    assert (scenes[1]["start_s"], scenes[1]["end_s"]) == (0.5, 1.0)
    assert (scenes[2]["start_s"], scenes[2]["end_s"]) == (1.0, 1.0)  # past the end: empty range
    assert scenes[2]["lufs"] == scenes[2]["peak_db"] == FLOOR


def test_per_scene_loudness_empty_audio_and_scenes() -> None:
    empty = per_scene_loudness(np.array([], dtype=np.float64), RATE, [(0.0, 1.0)])
    assert empty == [{"start_s": 0.0, "end_s": 0.0, "lufs": FLOOR, "peak_db": FLOOR}]
    assert per_scene_loudness(_tone(), RATE, []) == []


def test_per_scene_loudness_rejects_bad_rate() -> None:
    with pytest.raises(ValueError, match="rate"):
        per_scene_loudness(_tone(), -1, [(0.0, 1.0)])


def test_per_scene_loudness_flattens_higher_dimensions() -> None:
    cube = np.full((2, 2, RATE), 0.25)
    scene = per_scene_loudness(cube, RATE, [(0.0, 0.5)])[0]
    flat = per_scene_loudness(np.full(4 * RATE, 0.25), RATE, [(0.0, 0.5)])[0]
    assert scene == flat


def test_waveform_png_writes_correct_size(tmp_path: Path) -> None:
    out = tmp_path / "wave.png"
    path = waveform_png(_tone(), str(out), width=320, height=80)
    assert path == str(out) and out.exists()
    with Image.open(out) as img:
        assert img.format == "PNG"
        assert img.size == (320, 80)
        assert img.convert("RGB").getextrema() != ((255, 255),) * 3  # something was drawn


def test_waveform_png_empty_is_blank(tmp_path: Path) -> None:
    out = tmp_path / "empty.png"
    waveform_png(np.array([], dtype=np.float64), str(out), width=64, height=16)
    with Image.open(out) as img:
        assert img.size == (64, 16)
        assert img.convert("RGB").getextrema() == ((255, 255),) * 3


def test_waveform_png_stereo_and_int16(tmp_path: Path) -> None:
    out = tmp_path / "int.png"
    pcm = np.array([[0, 0], [16384, 16384], [-16384, -16384]], dtype=np.int16)
    waveform_png(pcm, str(out), width=10, height=10, color="#ff0000")
    with Image.open(out) as img:
        assert img.size == (10, 10)


def test_waveform_png_stereo_float_averages_channels(tmp_path: Path) -> None:
    out = tmp_path / "float.png"
    stereo = np.stack([_tone(), _tone()], axis=1)
    waveform_png(stereo, str(out), width=100, height=20)
    mono_out = tmp_path / "mono.png"
    waveform_png(_tone(), str(mono_out), width=100, height=20)
    with Image.open(out) as img, Image.open(mono_out) as mono_img:
        assert img.size == (100, 20)
        assert img.tobytes() == mono_img.tobytes()  # identical channels average back to the mono signal


def test_waveform_png_rejects_bad_size() -> None:
    with pytest.raises(ValueError, match="width and height"):
        waveform_png(_tone(), "out.png", width=0)


def test_tracks_at_time_in_and_out_of_range() -> None:
    tracks = [np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0])]
    assert tracks_at_time(tracks, 0.25, 10) == pytest.approx([0.3, 0.0])  # sample 2, second track short
    assert tracks_at_time(tracks, 0.1, 10) == pytest.approx([0.2, 2.0])  # sample 1
    assert tracks_at_time(tracks, 0.0, 10) == pytest.approx([0.1, 1.0])
    assert tracks_at_time(tracks, -0.1, 10) == [0.0, 0.0]
    assert tracks_at_time(tracks, 99.0, 10) == [0.0, 0.0]


def test_tracks_at_time_empty_inputs() -> None:
    assert tracks_at_time([], 0.0, 10) == []
    assert tracks_at_time([np.array([])], 0.0, 10) == [0.0]
    assert tracks_at_time([np.array(0.5)], 0.0, 10) == [0.0]  # 0-d track has no time axis
    assert tracks_at_time([np.zeros((5, 0))], 0.0, 10) == [0.0]  # frame with no channels


def test_tracks_at_time_stereo_track_averages_channels() -> None:
    stereo = np.array([[0.0, 1.0], [0.5, 0.5]])
    assert tracks_at_time([stereo], 0.0, 10) == [0.5]
    assert tracks_at_time([stereo], 0.1, 10) == [0.5]


def test_tracks_at_time_rejects_bad_rate() -> None:
    with pytest.raises(ValueError, match="rate"):
        tracks_at_time([], 0.0, 0)
