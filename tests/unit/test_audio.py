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
from vicp.media import audio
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
