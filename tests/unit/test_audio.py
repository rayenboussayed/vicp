"""Audio effects, synthesized sounds, the pyo worker and the timeline mixer."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from vicp.media.audio import AUDIO_FX, SFX

from tests.conftest import FF, FP
from vicp.engines import pyo_worker
from vicp.media import audio, ffmpeg
from vicp.schemas import Effect, Timeline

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


def test_mix_skips_disabled_layers_and_applies_volume_points(media: dict[str, Path]) -> None:
    def build(enabled: bool = True, points: list[dict[str, float]] | None = None) -> Timeline:
        layer: dict[str, Any] = {
            "id": "a",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "audio", "asset": "tone"},
            "enabled": enabled,
        }
        if points is not None:
            layer["volume_points"] = points
        return Timeline.model_validate({"fps": 30, "width": 64, "height": 36, "duration_f": 30, "layers": [layer]})

    resolve = lambda r: media["tone"]  # one-liner asset resolver
    full = audio.mix(build(), resolve, FF, FP)
    assert np.abs(full).max() > 0
    assert not audio.mix(build(enabled=False), resolve, FF, FP).any()
    ramped = audio.mix(build(points=[{"at_f": 0, "gain": 0.0}, {"at_f": 15, "gain": 1.0}]), resolve, FF, FP)
    half = len(ramped) // 2
    assert not ramped[0].any()  # gain 0 at the first frame
    assert np.abs(ramped[:half]).max() < np.abs(ramped[half:]).max()  # the curve rises with the frames


# ------------------------------------------------------------------------------- layer speed (atempo, pitch kept)


def _stereo_sine(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(round(seconds * audio.SR)) / audio.SR
    return audio.f32(np.stack([np.sin(2 * np.pi * freq * t)] * 2, axis=1) * 0.5)


def _chirp(seconds: float = 1.0) -> np.ndarray:
    t = np.arange(round(seconds * audio.SR)) / audio.SR
    phase = 2 * np.pi * (200 * t + 900 * t**2)  # 200 Hz -> 2000 Hz over one second
    return audio.f32(np.stack([np.sin(phase)] * 2, axis=1) * 0.5)


def _peak_hz(x: np.ndarray) -> float:
    mono = np.asarray(x[:, 0], np.float64)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    return float(np.fft.rfftfreq(len(mono), 1 / audio.SR)[np.argmax(spectrum)])


def _layer_timeline(frames: int, speed: float, reverse: bool = False, asset: str = "clip") -> Timeline:
    return Timeline.model_validate(
        {
            "fps": 30,
            "width": 160,
            "height": 90,
            "duration_f": frames,
            "layers": [
                {
                    "id": "v",
                    "start_f": 0,
                    "end_f": frames,
                    "source": {"kind": "video", "asset": asset, "speed": speed, "reverse": reverse},
                }
            ],
        }
    )


def _layer_audio(tl: Timeline, paths: dict[str, Path]) -> np.ndarray:
    rendered = audio.render_video_layer_audio(tl, tl.layers[0], paths.__getitem__, FF, FP)
    assert rendered is not None
    return rendered[0]


def test_atempo_speed_scales_the_duration_and_keeps_the_pitch() -> None:
    tone = _stereo_sine(440, 2.0)
    fast = audio.atempo(tone, 2.0, FF)
    slow = audio.atempo(tone, 0.5, FF)
    assert len(fast) == pytest.approx(len(tone) / 2, rel=0.05)
    assert len(slow) == pytest.approx(len(tone) * 2, rel=0.05)
    assert _peak_hz(fast) == pytest.approx(440, abs=10)
    assert _peak_hz(slow) == pytest.approx(440, abs=10)
    assert audio.atempo(tone, 1.0, FF) is tone  # unity is a no-op on the same array


def test_atempo_extreme_speed_chains_multiple_stages() -> None:
    assert audio._atempo_filters(4.0) == "atempo=2,atempo=2"  # one atempo covers [0.5, 2] only
    tone = _stereo_sine(440, 2.0)
    assert len(audio.atempo(tone, 4.0, FF)) == pytest.approx(len(tone) / 4, rel=0.05)


def test_atempo_reverse_keeps_the_reversed_order() -> None:
    chirp = _chirp()
    forward = audio.atempo(chirp, 2.0, FF)
    backward = audio.atempo(chirp[::-1].copy(), 2.0, FF)
    quarter = len(forward) // 4
    assert _peak_hz(forward[:quarter]) < _peak_hz(forward[-quarter:])  # low -> high
    assert _peak_hz(backward[:quarter]) > _peak_hz(backward[-quarter:])  # high -> low


def test_render_video_layer_audio_speed_one_matches_a_plain_decode(media: dict[str, Path]) -> None:
    # The speed-1 path is still decode (+ reverse) only: no atempo, unit gain and no volume points.
    out = _layer_audio(_layer_timeline(30, 1.0), media)
    decoded = ffmpeg.decode_audio(FF, media["clip"], start_s=0.0, duration_s=1.0)
    np.testing.assert_array_equal(out, decoded)


@pytest.mark.parametrize("speed", [0.5, 2.0])
def test_render_video_layer_audio_speed_fits_the_layer_length(speed: float, media: dict[str, Path]) -> None:
    frames = 15
    out = _layer_audio(_layer_timeline(frames, speed), media)
    decoded = ffmpeg.decode_audio(FF, media["clip"], start_s=0.0, duration_s=frames / 30 * speed)
    assert len(out) == pytest.approx(len(decoded) / speed, rel=0.05)  # atempo: the decoded window over speed
    assert len(out) == pytest.approx(frames / 30 * audio.SR, rel=0.05)  # and it stays aligned with the picture


def test_render_video_layer_audio_reverse_with_speed_keeps_the_reversed_order(tmp_path: Path) -> None:
    # Only the soundtrack is rendered, so a WAV is enough to give the layer a known chirp.
    chirp_path = tmp_path / "chirp.wav"
    ffmpeg.write_wav(FF, chirp_path, _chirp())
    paths = {"chirp": chirp_path}
    forward = _layer_audio(_layer_timeline(30, 2.0, asset="chirp"), paths)
    backward = _layer_audio(_layer_timeline(30, 2.0, reverse=True, asset="chirp"), paths)
    quarter = len(forward) // 4
    assert _peak_hz(forward[:quarter]) < _peak_hz(forward[-quarter:])
    assert _peak_hz(backward[:quarter]) > _peak_hz(backward[-quarter:])
