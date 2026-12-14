"""Audio effects, synthesized sounds, the pyo worker and the timeline mixer."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import FF, FP
from vicp.core.engines import pyo_worker
from vicp.core.media import audio
from vicp.core.media.audio import AUDIO_FX, SFX
from vicp.core.schemas import Effect, Timeline

TONE = audio.f32(np.stack([np.sin(np.arange(4800) / 10)] * 2, axis=1) * 0.5)


@pytest.mark.parametrize("name", sorted(AUDIO_FX.entries))
def test_every_audio_effect(name: str) -> None:
    out = audio.apply_effects(TONE, [Effect(name=name)])
    assert out.dtype == np.float32 and out.shape[1] == 2 and np.isfinite(out).all() and len(out)


def test_audio_effect_semantics() -> None:
    fx = lambda n, **p: AUDIO_FX.entries[n].fn(TONE, AUDIO_FX.entries[n].params(**p))
    assert np.abs(fx("gain", db=-6)).max() == pytest.approx(0.25, rel=0.01)
    assert np.abs(fx("normalize", peak_db=0)).max() == pytest.approx(1.0)
    assert audio.normalize(np.zeros((10, 2), np.float32), audio.Peak()).max() == 0
    faded = fx("fade", in_s=0.05, out_s=0.05)
    assert faded[0, 0] == 0 and faded[-1, 0] == 0
    assert len(fx("echo", delay_s=0.01, feedback=0.0)) == len(TONE) + 480
    assert len(fx("speed", factor=2)) == len(TONE) // 2
    assert len(fx("trim", start_s=0.05)) == len(TONE) - 2400
    assert fx("pan", position=-1)[:, 1].max() == pytest.approx(0, abs=1e-6)
    assert np.array_equal(fx("reverse"), TONE[::-1])
    assert len(audio.trim(audio.f32(np.zeros((0, 2))), audio.Trim())) == 0
    assert len(fx("reverb")) == len(TONE) + 2 * audio.SR  # the tail is kept


@pytest.mark.parametrize("name", sorted(SFX.entries))
def test_every_sound_effect(name: str) -> None:
    x = audio.synth(name, {"duration_s": 0.5})
    assert x.shape[1] == 2 and np.isfinite(x).all()
    assert np.abs(x).max() == pytest.approx(audio.db(SFX.entries[name].params().gain_db), rel=0.02)


def test_sfx_are_seeded_and_moody() -> None:
    assert np.array_equal(audio.synth("whoosh", {"seed": 3}), audio.synth("whoosh", {"seed": 3}))
    assert not np.array_equal(audio.synth("whoosh", {"seed": 3}), audio.synth("whoosh", {"seed": 4}))
    for mood in ("bright", "dark", "tense"):
        assert len(audio.synth("pad", {"duration_s": 1, "mood": mood})) == audio.SR


def test_pyo_failures_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="pyo worker failed"):
        audio.run_pyo("sfx", "nope", audio.Sfx(), duration_s=0.1)
    with pytest.raises(ValueError, match="unknown pyo fx"):
        pyo_worker.render({"op": "fx", "name": "nope", "params": {}, "sr": 48000, "input": None, "duration_s": 0.1})


def test_pyo_worker_main_in_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "o.f32"
    job = {
        "op": "sfx",
        "name": "wind",
        "params": {"seed": 1, "gain_db": -6.0},
        "sr": 48000,
        "input": None,
        "duration_s": 0.2,
        "output": str(out),
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(job)))
    pyo_worker.main()
    assert np.fromfile(out, np.float32).size == 2 * 9600


def test_duck_gain_follows_voice() -> None:
    voice = np.zeros((2 * audio.SR, 2), np.float32)
    voice[: audio.SR // 2] = 0.5  # half a second of speech, then 1.5 s of silence
    g = audio.duck_gain(voice, -12, 0.01, 0.1)
    assert g[audio.SR // 4] == pytest.approx(audio.db(-12), abs=0.02) and g[-1] > 0.9


def test_mix_places_tracks_ducks_music_and_reads_video_sound(media: dict[str, Path]) -> None:
    tl = Timeline.model_validate(
        {
            "fps": 30,
            "width": 64,
            "height": 36,
            "duration_f": 60,
            "audio": [
                {"asset": "voice", "role": "voice", "start_f": 0},
                {
                    "asset": "bed",
                    "role": "music",
                    "loop": True,
                    "fade_in_s": 0.1,
                    "volume_db": -6,
                    "effects": [{"name": "lowpass", "params": {"hz": 2000}}],
                },
                {"asset": "late", "start_f": 9999},
            ],
            "layers": [
                {"id": "v", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "clip", "speed": 2}},
                {"id": "s", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "silent"}},
                {"id": "m", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "clip", "audio": False}},
            ],
        }
    )
    paths = {
        "voice": media["tone"],
        "bed": media["tone"],
        "late": media["tone"],
        "clip": media["clip"],
        "silent": media["silent"],
    }
    out = audio.mix(tl, lambda r: paths[r], FF, FP)
    assert out.shape == (2 * audio.SR, 2) and np.abs(out[audio.SR // 2]).max() > 0
    no_duck = tl.model_copy(update={"ducking": tl.ducking.model_copy(update={"enabled": False})})
    louder = audio.mix(no_duck, lambda r: paths[r], FF, FP)
    assert np.abs(louder).sum() > np.abs(out).sum()  # ducking lowered the music under the voice


def _fx(name: str, x: np.ndarray, **params: object) -> np.ndarray:
    entry = AUDIO_FX.entries[name]
    return entry.fn(audio.f32(x), entry.params(**params))


def test_limiter_never_exceeds_ceiling() -> None:
    loud = np.stack([np.linspace(-2.0, 2.0, 48000)] * 2, axis=1)
    out = _fx("limiter", loud, ceiling_db=-6.0, lookahead_ms=5.0, release_s=0.05)
    ceiling = 10 ** (-6.0 / 20)
    assert np.abs(out).max() <= ceiling + 1e-6
    quiet = np.stack([np.sin(np.arange(4800) / 10) * 0.01] * 2, axis=1)
    # Below the ceiling: gain stays 1; the lookahead only delays the signal.
    delayed = _fx("limiter", quiet, lookahead_ms=5.0)
    latency = int(5.0 * audio.SR / 1000)
    assert np.allclose(delayed[latency:], quiet[:-latency], atol=1e-4)
    assert np.allclose(_fx("limiter", quiet, lookahead_ms=0.0), quiet, atol=1e-4)  # no lookahead: exact
    no_look = _fx("limiter", loud, ceiling_db=-6.0, lookahead_ms=0.0)
    assert np.abs(no_look).max() <= ceiling + 1e-6


def test_gate_silences_below_threshold() -> None:
    n = 48000
    quiet = np.full((n, 2), 0.001, np.float32)  # ~ -60 dB, below the -45 dB gate
    loud = np.stack([np.sin(np.arange(n) / 10) * 0.5] * 2, axis=1)
    mixed = np.concatenate([quiet[: n // 2], loud[n // 2 :]])
    out = _fx("gate", mixed, threshold_db=-45.0)
    assert np.abs(out[: n // 4]).max() < 1e-3  # quiet half closed (after attack)
    assert np.abs(out[n // 2 :]).max() > 0.3  # loud half open
    # Fully quiet input converges to silence.
    assert np.abs(_fx("gate", quiet, threshold_db=-45.0)[-4800:]).max() < 1e-2


def test_envelope_interpolation_modes() -> None:
    x = np.ones((48000, 2), np.float32)
    points = [(0.0, 0.0), (1.0, -6.0)]
    linear_db = _fx("envelope", x, points=points, interpolation="linear_db")
    assert linear_db[0, 0] == pytest.approx(1.0, rel=0.01)
    assert linear_db[-1, 0] == pytest.approx(10 ** (-6 / 20), rel=0.01)
    assert linear_db[24000, 0] == pytest.approx(10 ** (-3 / 20), rel=0.02)
    linear_amp = _fx("envelope", x, points=points, interpolation="linear_amplitude")
    assert linear_amp[24000, 0] == pytest.approx((1 + 10 ** (-6 / 20)) / 2, rel=0.02)
    # Step holds each point's value until the next time exactly (side="right").
    stepped = _fx("envelope", x, points=[(0.0, 0.0), (0.25, -6.0)], interpolation="step")
    assert stepped[1000, 0] == pytest.approx(1.0, rel=0.01)
    assert stepped[12000, 0] == pytest.approx(10 ** (-6 / 20), rel=0.01)
    assert stepped[-1, 0] == pytest.approx(10 ** (-6 / 20), rel=0.01)
    held = _fx("envelope", x, points=[(0.5, -6.0)])
    assert np.allclose(held, 10 ** (-6 / 20), rtol=0.01)  # single point holds everywhere
    with pytest.raises(ValueError, match="increasing"):
        _fx("envelope", x, points=[(1.0, 0.0), (0.5, -6.0)])
    with pytest.raises(ValueError, match="non-negative"):
        _fx("envelope", x, points=[(-1.0, 0.0)])


def test_align_audio_windows_and_fit_drift() -> None:
    rng = np.random.default_rng(5)
    reference = rng.standard_normal(48000 * 6).astype(np.float32)  # 6 s
    drift = 0.002  # ``other`` plays 0.2% fast
    other = np.interp(np.arange(len(reference)) * (1 + drift), np.arange(len(reference)), reference).astype(np.float32)
    windows = audio.align_audio_windows(reference, other, window_s=1.0)
    assert len(windows) >= 4
    # Each offset is reported at its window midpoint.
    assert [window["at_s"] for window in windows] == pytest.approx([0.5 + index for index in range(len(windows))])
    fitted = audio.fit_drift(windows)
    # ``other`` runs ahead, so its offset is negative and grows with time.
    assert fitted["slope"] == pytest.approx(-drift, rel=0.2)
    assert fitted["intercept_s"] == pytest.approx(0.0, abs=0.01)
    assert fitted["residual_s"] < 0.01
    with pytest.raises(ValueError, match="shorter than one window"):
        audio.align_audio_windows(reference[:100], other[:100], window_s=1.0)
    with pytest.raises(ValueError, match="at least two"):
        audio.fit_drift(windows[:1])


def test_align_audio_finds_offset() -> None:
    rng = np.random.default_rng(3)
    reference = rng.standard_normal(48000).astype(np.float32)
    delayed = np.concatenate([np.zeros(2400, np.float32), reference[:-2400]])  # 50 ms late
    aligned = audio.align_audio(reference, delayed)
    assert aligned["offset_s"] == pytest.approx(0.05, abs=0.002)
    assert aligned["lag_samples"] == pytest.approx(2400, abs=100)
    assert aligned["confidence"] > 0.3
    early = audio.align_audio(reference, np.concatenate([reference[2400:], np.zeros(2400, np.float32)]))
    assert early["offset_s"] == pytest.approx(-0.05, abs=0.002)
    stereo = np.stack([reference, reference], axis=1)
    assert audio.align_audio(stereo, stereo)["offset_s"] == pytest.approx(0.0, abs=0.001)
    unrelated = audio.align_audio(reference, rng.standard_normal(48000).astype(np.float32))
    assert unrelated["confidence"] < 0.3
    with pytest.raises(ValueError, match="non-empty"):
        audio.align_audio(np.zeros(0), reference)
    with pytest.raises(ValueError, match="shorter than one sample"):
        audio.align_audio(np.zeros(10), np.zeros(10), max_offset_s=0.0)
