"""The pure-numpy audio DSP helpers: shelf EQ, LUFS normalize, mid/side width, tape rate, limiter, resampler."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from vicp.core.audio_dsp import (
    _integrated_lufs,
    _true_peak_db,
    limiter,
    mid_side_width,
    normalize_lufs,
    resample_sinc,
    shelf_eq,
    tape_rate,
    to_int16,
)

SR = 48000


def _sine(freq: float, seconds: float = 0.5, amp: float = 0.5, channels: int | None = None) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    x = amp * np.sin(2 * np.pi * freq * t)
    return np.repeat(x[:, None], channels, axis=1) if channels else x


def _band_energy(x: np.ndarray, lo: float, hi: float) -> float:
    mono = x if x.ndim == 1 else x[:, 0]
    spectrum = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    return float(spectrum[(freqs >= lo) & (freqs < hi)].sum())


def _peak_hz(x: np.ndarray, rate: int = SR) -> float:
    mono = x if x.ndim == 1 else x[:, 0]
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    return float(np.fft.rfftfreq(len(mono), 1 / rate)[np.argmax(spectrum)])


def test_shelf_eq_boosts_the_chosen_band() -> None:
    noise = np.random.default_rng(0).standard_normal(SR)
    boosted = shelf_eq(noise, SR, low_gain_db=12)
    assert 10 * np.log10(_band_energy(boosted, 20, 100) / _band_energy(noise, 20, 100)) > 9
    assert abs(10 * np.log10(_band_energy(boosted, 12000, 20000) / _band_energy(noise, 12000, 20000))) < 0.5
    cut = shelf_eq(noise, SR, high_gain_db=-12)
    assert 10 * np.log10(_band_energy(cut, 12000, 20000) / _band_energy(noise, 12000, 20000)) < -9
    assert abs(10 * np.log10(_band_energy(cut, 20, 100) / _band_energy(noise, 20, 100))) < 0.5


def test_shelf_eq_is_exact_at_dc_and_nyquist() -> None:
    dc = np.ones(4096)
    assert shelf_eq(dc, SR, low_gain_db=6)[-1] == pytest.approx(10 ** (6 / 20), rel=1e-6)
    nyquist = np.tile([1.0, -1.0], 2048)
    assert shelf_eq(nyquist, SR, high_gain_db=-6)[-2] == pytest.approx(10 ** (-6 / 20), rel=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shapes_and_dtypes_are_preserved(dtype: type[np.floating]) -> None:
    stereo = _sine(440, seconds=0.25, channels=2).astype(dtype)
    assert shelf_eq(stereo, SR, low_gain_db=3, high_gain_db=-3).shape == stereo.shape
    for out in (normalize_lufs(stereo, SR, -20.0), mid_side_width(stereo, 0.5)):
        assert out.shape == stereo.shape and out.dtype == dtype
    stretched = tape_rate(stereo, SR, 1.5)
    assert stretched.shape == (round(len(stereo) / 1.5), 2) and stretched.dtype == dtype


@pytest.mark.parametrize("amp", [0.02, 0.5])
def test_normalize_lufs_hits_the_target(amp: float) -> None:
    x = _sine(440, seconds=1.0, amp=amp)
    out = normalize_lufs(x, SR, -16.0)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert _integrated_lufs(out.astype(np.float64), SR) == pytest.approx(-16.0, abs=0.05)


def test_normalize_lufs_caps_true_peak() -> None:
    x = 0.01 * _sine(440, seconds=1.0)
    x[100] = 1.0  # a transient far above the loudness of the bed forces the limiter
    out = normalize_lufs(x, SR, -14.0)
    assert _true_peak_db(out.astype(np.float64)) <= -1.0 + 1e-6
    assert np.abs(out).max() <= 10 ** (-1 / 20) * (1 + 1e-6)


def test_mid_side_width() -> None:
    stereo = np.stack([_sine(220), _sine(330)], axis=1)
    assert np.allclose(mid_side_width(stereo), stereo)
    mono = mid_side_width(stereo, 0.0)
    assert np.allclose(mono[:, 0], mono[:, 1])
    assert np.allclose(mono[:, 0], (stereo[:, 0] + stereo[:, 1]) / 2)
    wide = mid_side_width(stereo, 2.0)
    assert np.allclose(wide[:, 0] - wide[:, 1], 2 * (stereo[:, 0] - stereo[:, 1]))
    assert mid_side_width(stereo.astype(np.float32), 0.5).dtype == np.float32


def test_tape_rate_pitch_follows_speed() -> None:
    x = _sine(440, seconds=1.0)
    faster = tape_rate(x, SR, 2.0)
    assert len(faster) == round(len(x) / 2)
    assert _peak_hz(faster) == pytest.approx(880, abs=5)
    slower = tape_rate(x, SR, 0.5)
    assert len(slower) == round(len(x) * 2)
    assert _peak_hz(slower) == pytest.approx(220, abs=5)


def test_tape_rate_keeps_pitch_when_time_stretching() -> None:
    x = _sine(440, seconds=1.0)
    out = tape_rate(x, SR, 2.0, pitch=False)
    assert len(out) == round(len(x) / 2)
    assert _peak_hz(out) == pytest.approx(440, abs=25)
    assert out.dtype == x.dtype


def test_tape_rate_unity_returns_a_copy() -> None:
    x = np.arange(100, dtype=np.float32) / 100
    out = tape_rate(x, SR)
    assert np.array_equal(out, x) and out.dtype == x.dtype
    out[1] = 1.0
    assert x[1] != 1.0


def test_limiter_caps_a_hot_sine_at_the_ceiling() -> None:
    x = 2.0 * _sine(440, seconds=0.5)
    out = limiter(x, SR, ceiling_db=-1.0)
    assert out.shape == x.shape and out.dtype == x.dtype
    peak_db = _true_peak_db(out.astype(np.float64))
    assert peak_db <= -1.0 + 1e-6
    assert peak_db >= -1.5  # limited, not muted


def test_limiter_leaves_a_quiet_signal_alone() -> None:
    x = 0.1 * _sine(440, seconds=0.25)
    out = limiter(x, SR, ceiling_db=-1.0)
    assert np.allclose(out, x, atol=1e-6)


def test_limiter_handles_stereo_short_and_empty_input() -> None:
    stereo = 2.0 * _sine(330, seconds=0.25, channels=2)
    out = limiter(stereo, SR)
    assert out.shape == stereo.shape
    assert _true_peak_db(out.astype(np.float64)) <= -1.0 + 1e-6
    short = limiter(np.array([2.0, -2.0, 0.5]), SR)
    assert short.shape == (3,)
    assert np.abs(short).max() <= 10 ** (-1 / 20) + 1e-6
    empty = limiter(np.zeros(0, np.float32), SR)
    assert empty.shape == (0,) and empty.dtype == np.float32
    silence = limiter(np.zeros(SR, np.float64), SR)
    assert np.array_equal(silence, np.zeros(SR))


def test_resample_sinc_changes_length_by_the_rate_ratio() -> None:
    x = _sine(440, seconds=0.5)
    assert len(resample_sinc(x, SR, SR // 2)) == round(len(x) / 2)
    assert len(resample_sinc(x, SR, 2 * SR)) == 2 * len(x)
    assert len(resample_sinc(x, SR, 44100)) == round(len(x) * 44100 / SR)


@pytest.mark.parametrize("dst", [SR // 2, 44100, 2 * SR])
def test_resample_sinc_preserves_the_frequency(dst: int) -> None:
    x = _sine(440, seconds=1.0)
    out = resample_sinc(x, SR, dst)
    assert _peak_hz(out, dst) == pytest.approx(440, abs=5)


def test_resample_sinc_identity_stereo_and_edge_cases() -> None:
    x = _sine(440, seconds=0.25)
    assert resample_sinc(x, SR, SR) is x
    stereo = _sine(440, seconds=0.25, channels=2).astype(np.float32)
    out = resample_sinc(stereo, SR, SR // 2)
    assert out.shape == (round(len(stereo) / 2), 2) and out.dtype == np.float32
    empty = resample_sinc(np.zeros((0, 2), np.float64), SR, SR // 2)
    assert empty.shape == (0, 2)
    assert len(resample_sinc(np.array([1.0, -1.0, 0.5]), SR, 2 * SR)) == 6


def test_to_int16_maps_and_clips() -> None:
    decoded = np.frombuffer(to_int16(np.array([0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0])), "<i2")
    assert decoded.tolist() == [0, 32767, -32768, 16384, -16384, 32767, -32768]


def test_to_int16_interleaves_channels() -> None:
    data = to_int16(np.array([[0.25, -0.25], [0.5, -0.5]], np.float32))
    assert np.frombuffer(data, "<i2").tolist() == [8192, -8192, 16384, -16384]


def test_empty_and_silent_inputs() -> None:
    empty = np.zeros(0, np.float32)
    assert shelf_eq(empty, SR).shape == (0,)
    assert _integrated_lufs(empty.astype(np.float64), SR) == float("-inf")
    assert _true_peak_db(empty.astype(np.float64)) == float("-inf")
    assert _integrated_lufs(np.zeros(SR, np.float64), SR) == float("-inf")


def test_true_peak_handles_odd_lengths() -> None:
    assert _true_peak_db(np.ones(101)) == pytest.approx(0.0, abs=1e-9)


def test_lufs_weights_surround_channels() -> None:
    surround = _sine(440, seconds=0.5, channels=6)
    assert np.isfinite(_integrated_lufs(surround, SR))


@pytest.mark.parametrize(
    "call",
    [
        lambda: shelf_eq(_sine(440), 0),
        lambda: shelf_eq(_sine(440), SR, low_hz=0),
        lambda: shelf_eq(_sine(440), SR, high_hz=SR // 2),
        lambda: shelf_eq(_sine(440), SR, low_gain_db=float("nan")),
        lambda: shelf_eq(np.zeros((2, 2, 2)), SR),
        lambda: shelf_eq(np.array([1, 2]), SR),
        lambda: shelf_eq(np.array([np.inf]), SR),
        lambda: normalize_lufs(np.zeros(SR), SR),
        lambda: normalize_lufs(_sine(440), SR, target_lufs=-100.0),
        lambda: normalize_lufs(_sine(440), SR, target_lufs=float("inf")),
        lambda: mid_side_width(_sine(440)),
        lambda: mid_side_width(_sine(440, channels=2), -0.1),
        lambda: mid_side_width(_sine(440, channels=2), 2.5),
        lambda: mid_side_width(_sine(440, channels=2), float("nan")),
        lambda: tape_rate(_sine(440), SR, 0.0),
        lambda: tape_rate(_sine(440), SR, 5.0),
        lambda: tape_rate(_sine(440), SR, float("nan")),
        lambda: tape_rate(_sine(440), 0),
        lambda: limiter(_sine(440), SR, ceiling_db=1.0),
        lambda: limiter(_sine(440), SR, ceiling_db=float("nan")),
        lambda: limiter(_sine(440), SR, lookahead_ms=0.0),
        lambda: limiter(_sine(440), SR, release_ms=0.0),
        lambda: limiter(_sine(440), 0),
        lambda: resample_sinc(_sine(440), 0, SR),
        lambda: resample_sinc(_sine(440), SR, -1),
        lambda: resample_sinc(_sine(440), SR, SR // 2, taps=0),
        lambda: resample_sinc(_sine(440), SR, SR // 2, taps=1000),
        lambda: to_int16(np.array([np.nan])),
    ],
)
def test_invalid_inputs_raise(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()
