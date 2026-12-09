"""Audio: effects, synthesized sound effects and the timeline mixer (voice ducks the music).

Signals are float32 arrays shaped (n, 2) at 48 kHz. Simple DSP runs in numpy/scipy in-process; reverb, pitch
shift, chorus and the richer synths run in pyo, in a separate process (pyo's server is a process-wide singleton).
Every synthesized sound is generated from code with a seed: nothing to license, identical on every run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from scipy import signal

from ..audio_mixer import atempo_chain
from ..schemas import AudioSource, AudioTrack, Effect, Layer, Strict, Timeline, VideoSource
from ..volume import gain_curve
from . import ffmpeg
from .registry import Registry

F32 = NDArray[np.float32]
SR = ffmpeg.SR
AUDIO_FX = Registry("audio effect")
SFX = Registry("sound effect")


def f32(x: Any) -> F32:
    """Typed float32 view of a numpy or scipy result."""
    return np.asarray(x, dtype=np.float32)


def db(gain_db: float) -> float:
    return float(10 ** (gain_db / 20))


def _stereo(mono: NDArray[np.floating]) -> F32:
    return np.repeat(mono.astype(np.float32)[:, None], 2, axis=1)


def _t(duration: float) -> NDArray[np.float64]:
    return np.arange(round(duration * SR)) / SR


def _edge_fade(duration: float, ramp_s: float) -> NDArray[np.float64]:
    """Fade in/out over ``ramp_s`` seconds so beds and blips start and end at zero (no clicks)."""
    t = _t(duration)
    return np.minimum(1, np.minimum(t, t[::-1]) / ramp_s)


# ------------------------------------------------------------------------------------------------ effects
class Gain(Strict):
    db: float = Field(0.0, ge=-60, le=24)


@AUDIO_FX.register()
def gain(x: F32, p: Gain) -> F32:
    """Change level in decibels."""
    return x * db(p.db)


class Fade(Strict):
    in_s: float = Field(0.0, ge=0)
    out_s: float = Field(0.0, ge=0)


@AUDIO_FX.register()
def fade(x: F32, p: Fade) -> F32:
    """Linear fade in and out."""
    n = len(x)
    gain_curve = np.ones(n, np.float32)
    fade_in_n, fade_out_n = min(n, round(p.in_s * SR)), min(n, round(p.out_s * SR))
    if fade_in_n:
        gain_curve[:fade_in_n] = np.linspace(0, 1, fade_in_n)
    if fade_out_n:
        gain_curve[n - fade_out_n :] *= np.linspace(1, 0, fade_out_n)
    return x * gain_curve[:, None]


class Peak(Strict):
    peak_db: float = Field(-1.0, le=0)


@AUDIO_FX.register()
def normalize(x: F32, p: Peak) -> F32:
    """Scale so the loudest sample sits at peak_db."""
    peak = float(np.abs(x).max()) if len(x) else 0.0
    return x * (db(p.peak_db) / peak) if peak > 0 else x


class Cutoff(Strict):
    hz: float = Field(1000.0, gt=10, lt=23_000)
    order: int = Field(4, ge=1, le=10)


def _sos(x: F32, sos: NDArray[np.float64]) -> F32:
    return f32(signal.sosfilt(sos, x, axis=0))


@AUDIO_FX.register()
def lowpass(x: F32, p: Cutoff) -> F32:
    """Butterworth low-pass (muffled, 'behind the wall')."""
    return _sos(x, signal.butter(p.order, p.hz, "lowpass", fs=SR, output="sos"))


@AUDIO_FX.register()
def highpass(x: F32, p: Cutoff) -> F32:
    """Butterworth high-pass (thin, 'telephone' when paired with a low-pass)."""
    return _sos(x, signal.butter(p.order, p.hz, "highpass", fs=SR, output="sos"))


class Band(Strict):
    low_hz: float = Field(300.0, gt=10)
    high_hz: float = Field(3400.0, lt=23_000)
    order: int = Field(4, ge=1, le=10)


@AUDIO_FX.register()
def bandpass(x: F32, p: Band) -> F32:
    """Keep one band (300-3400 Hz is a phone call)."""
    return _sos(x, signal.butter(p.order, [p.low_hz, p.high_hz], "bandpass", fs=SR, output="sos"))


class Peaking(Strict):
    hz: float = Field(1000.0, gt=10, lt=23_000)
    gain_db: float = Field(3.0, ge=-24, le=24)
    q: float = Field(1.0, gt=0.05, le=20)


@AUDIO_FX.register()
def eq(x: F32, p: Peaking) -> F32:
    """Peaking equaliser band (RBJ biquad)."""
    a = 10 ** (p.gain_db / 40)
    w = 2 * np.pi * p.hz / SR
    alpha = np.sin(w) / (2 * p.q)
    b_coef = [1 + alpha * a, -2 * np.cos(w), 1 - alpha * a]
    a_coef = [1 + alpha / a, -2 * np.cos(w), 1 - alpha / a]
    return f32(signal.lfilter(b_coef, a_coef, x, axis=0))


class Echo(Strict):
    delay_s: float = Field(0.25, gt=0, le=5)
    feedback: float = Field(0.4, ge=0, lt=1)
    mix: float = Field(0.4, ge=0, le=1)


@AUDIO_FX.register()
def echo(x: F32, p: Echo) -> F32:
    """Feedback delay; the tail is kept (the clip grows)."""
    delay_n = round(p.delay_s * SR)
    repeats = int(np.ceil(np.log(1e-3) / np.log(p.feedback))) if p.feedback > 0 else 1
    out = np.zeros((len(x) + delay_n * repeats, x.shape[1]), np.float32)
    out[: len(x)] += x * (1 - p.mix)
    for repeat_idx in range(1, repeats + 1):
        out[repeat_idx * delay_n : repeat_idx * delay_n + len(x)] += x * p.mix * p.feedback ** (repeat_idx - 1)
    return out


class Drive(Strict):
    drive: float = Field(4.0, ge=1, le=100)
    mix: float = Field(1.0, ge=0, le=1)


@AUDIO_FX.register()
def distortion(x: F32, p: Drive) -> F32:
    """Soft-clip saturation."""
    wet = np.tanh(x * p.drive) / np.tanh(p.drive)
    return f32(x * (1 - p.mix) + wet * p.mix)


class Crush(Strict):
    bits: int = Field(8, ge=1, le=16)
    downsample: int = Field(4, ge=1, le=64)


@AUDIO_FX.register()
def bitcrush(x: F32, p: Crush) -> F32:
    """Retro game console grit."""
    held = np.repeat(x[:: p.downsample], p.downsample, axis=0)[: len(x)]
    steps = 2 ** (p.bits - 1)
    return f32(np.round(held * steps) / steps)


class Tremolo(Strict):
    rate_hz: float = Field(6.0, gt=0, le=50)
    depth: float = Field(0.5, ge=0, le=1)


@AUDIO_FX.register()
def tremolo(x: F32, p: Tremolo) -> F32:
    """Amplitude wobble."""
    lfo = 1 - p.depth * (0.5 + 0.5 * np.sin(2 * np.pi * p.rate_hz * np.arange(len(x)) / SR))
    return (x * lfo[:, None]).astype(np.float32)


class NoParams(Strict):
    pass


@AUDIO_FX.register()
def reverse(x: F32, p: NoParams) -> F32:
    """Play backwards (reverse cymbal swells, rewinds)."""
    return x[::-1].copy()


class Speed(Strict):
    factor: float = Field(1.0, ge=0.25, le=4, description="2 = twice as fast and an octave up")


@AUDIO_FX.register()
def speed(x: F32, p: Speed) -> F32:
    """Tape-style speed change (pitch follows). Use pitch_shift to keep the length."""
    ratio = Fraction(p.factor).limit_denominator(100)
    return f32(signal.resample_poly(x, ratio.denominator, ratio.numerator, axis=0))


class Pan(Strict):
    position: float = Field(0.0, ge=-1, le=1, description="-1 left .. 1 right")


@AUDIO_FX.register()
def pan(x: F32, p: Pan) -> F32:
    """Constant-power stereo pan."""
    angle = (p.position + 1) * np.pi / 4
    mono = x.mean(axis=1)
    return f32(np.stack([mono * np.cos(angle), mono * np.sin(angle)], axis=1) * np.sqrt(2))


class Compressor(Strict):
    threshold_db: float = Field(-18.0, le=0)
    ratio: float = Field(4.0, ge=1, le=50)
    attack_s: float = Field(0.005, gt=0)
    release_s: float = Field(0.15, gt=0)
    makeup_db: float = Field(0.0, ge=0, le=24)


@AUDIO_FX.register()
def compressor(x: F32, p: Compressor) -> F32:
    """Even out levels (voice-over glue)."""
    peak_level = np.abs(x).max(axis=1)
    envelope = _follow(peak_level, p.attack_s, p.release_s)
    envelope_db = 20 * np.log10(np.maximum(envelope, 1e-6))
    over_db = np.maximum(envelope_db - p.threshold_db, 0)
    gain_lin = 10 ** ((-over_db * (1 - 1 / p.ratio) + p.makeup_db) / 20)
    return (x * gain_lin[:, None]).astype(np.float32)


def _follow(level: NDArray[np.floating], attack_s: float, release_s: float, rate: float = SR) -> NDArray[np.float64]:
    """Asymmetric one-pole envelope follower, run on 1 ms block peaks so the Python loop stays short.

    Block peaks (not raw samples) feed the loop: ~8.6 k iterations cover an
    8.6 M-sample clip, each step a numpy slice op. A vectorized one-pole
    (e.g. ``scipy.signal.lfilter``) would give the same curve — verify
    RMS-identical on fixtures before swapping.
    """
    hop = max(1, int(rate / 1000))
    block_peaks = (
        np.maximum.reduceat(np.asarray(level, np.float64), np.arange(0, len(level), hop)) if len(level) else level
    )
    attack_k, release_k = np.exp(-hop / (attack_s * rate)), np.exp(-hop / (release_s * rate))
    envelope = np.empty(len(block_peaks))
    env_state = 0.0
    for block_idx, peak in enumerate(block_peaks):
        coeff = attack_k if peak > env_state else release_k
        env_state = coeff * env_state + (1 - coeff) * peak
        envelope[block_idx] = env_state
    return np.repeat(envelope, hop)[: len(level)]


class Trim(Strict):
    start_s: float = Field(0.0, ge=0)
    end_s: float | None = Field(None, gt=0)


@AUDIO_FX.register()
def trim(x: F32, p: Trim) -> F32:
    """Keep [start_s, end_s)."""
    return x[round(p.start_s * SR) : None if p.end_s is None else round(p.end_s * SR)]


class Reverb(Strict):
    size: float = Field(0.7, ge=0, le=1)
    damp: float = Field(0.5, ge=0, le=1)
    mix: float = Field(0.35, ge=0, le=1)


@AUDIO_FX.register("pyo")
def reverb(x: F32, p: Reverb) -> F32:
    """Room/hall reverb (pyo Freeverb); a 2 s tail is added."""
    return run_pyo("fx", "reverb", p, x)


class Pitch(Strict):
    semitones: float = Field(0.0, ge=-24, le=24)
    mix: float = Field(1.0, ge=0, le=1)


@AUDIO_FX.register("pyo")
def pitch_shift(x: F32, p: Pitch) -> F32:
    """Change pitch without changing length (pyo Harmonizer): chipmunk, monster, harmony."""
    return run_pyo("fx", "pitch_shift", p, x)


class Chorus(Strict):
    depth: float = Field(1.0, ge=0, le=5)
    feedback: float = Field(0.25, ge=0, le=1)
    mix: float = Field(0.5, ge=0, le=1)


@AUDIO_FX.register("pyo")
def chorus(x: F32, p: Chorus) -> F32:
    """Eight-voice chorus (pyo Chorus): widens and thickens."""
    return run_pyo("fx", "chorus", p, x)


class FreqShift(Strict):
    shift_hz: float = Field(80.0, ge=-2000, le=2000)


@AUDIO_FX.register("pyo")
def freq_shift(x: F32, p: FreqShift) -> F32:
    """Single-sideband frequency shift (robot and sci-fi voices)."""
    return run_pyo("fx", "freq_shift", p, x)


def apply_effects(x: F32, effects: list[Effect]) -> F32:
    for effect in effects:
        entry, params = AUDIO_FX.parse(effect.name, effect.params)
        x = entry.fn(x, params)
    return x


def run_pyo(op: str, name: str, p: BaseModel, x: F32 | None = None, duration_s: float = 0.0) -> F32:
    """Render with pyo in a child process; samples travel as raw float32 files.

    The worker protocol is ``VICP_RESULT`` JSON-lines (see ``pyo_worker``):
    ``frames`` travels with the job so a truncated ``.f32`` file fails here
    with a reshape error instead of silently rendering short audio.
    """
    with tempfile.TemporaryDirectory(prefix="vicp-pyo-") as tmp:
        src, dst = Path(tmp, "in.f32"), Path(tmp, "out.f32")
        if x is not None:
            np.ascontiguousarray(x, np.float32).tofile(src)
        job = {
            "op": op,
            "name": name,
            "params": p.model_dump(),
            "sr": SR,
            "duration_s": duration_s,
            "input": str(src) if x is not None else None,
            "frames": 0 if x is None else len(x),
            "output": str(dst),
        }
        proc = subprocess.run(
            [sys.executable, "-m", "vicp.engines.pyo_worker"],
            input=json.dumps(job).encode(),
            capture_output=True,
            timeout=600,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(f"pyo worker failed: {proc.stderr.decode(errors='replace')[-600:]}")
        return np.fromfile(dst, np.float32).reshape(-1, 2)


# ------------------------------------------------------------------------------------------------ sound effects
class Sfx(Strict):
    duration_s: float = Field(0.6, gt=0, le=60)
    gain_db: float = Field(-6.0, ge=-60, le=12)
    seed: int = 0


def _noise(n: int, seed: int) -> NDArray[np.float64]:
    return np.random.default_rng(seed).normal(0, 1, n)


def _sweep(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.sin(2 * np.pi * np.cumsum(freqs) / SR)


def _filtered(noise: NDArray[np.float64], lo: float, hi: float) -> NDArray[np.float64]:
    out: NDArray[np.float64] = signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), noise)
    return out


def _finish(mono: NDArray[np.floating], p: Sfx) -> F32:
    peak = float(np.abs(mono).max()) or 1.0
    return _stereo(mono / peak * db(p.gain_db))


@SFX.register()
def whoosh(p: Sfx) -> F32:
    """Air swish for transitions and fast moves."""
    n = round(p.duration_s * SR)
    shape = np.sin(np.linspace(0, np.pi, n)) ** 2
    lo = _filtered(_noise(n, p.seed), 300, 1500)
    hi = _filtered(_noise(n, p.seed + 1), 1500, 7000)
    sweep = np.linspace(0, 1, n)
    return _finish((lo * (1 - sweep) + hi * sweep) * shape, p)


@SFX.register()
def swoosh_down(p: Sfx) -> F32:
    """Falling swish (exits, drops)."""
    n = round(p.duration_s * SR)
    noise = _filtered(_noise(n, p.seed), 200, 6000)
    return _finish(noise * np.linspace(1, 0, n) ** 2 * np.sin(np.linspace(0, np.pi, n)), p)


@SFX.register()
def pop(p: Sfx) -> F32:
    """Bubbly pop for pop-in entrances."""
    t = _t(min(p.duration_s, 0.15))
    return _finish(_sweep(np.linspace(900, 250, len(t))) * np.exp(-t / 0.018), p)


@SFX.register()
def click(p: Sfx) -> F32:
    """UI click (cursor, buttons)."""
    t = _t(min(p.duration_s, 0.05))
    return _finish(_noise(len(t), p.seed) * np.exp(-t / 0.002) + np.sin(2 * np.pi * 2500 * t) * np.exp(-t / 0.004), p)


@SFX.register()
def impact(p: Sfx) -> F32:
    """Deep hit for reveals and stamps."""
    t = _t(p.duration_s)
    body = _sweep(np.linspace(110, 40, len(t))) * np.exp(-t / 0.18)
    crack = _filtered(_noise(len(t), p.seed), 800, 6000) * np.exp(-t / 0.02)
    return _finish(body + 0.6 * crack, p)


@SFX.register()
def riser(p: Sfx) -> F32:
    """Tension build into a reveal."""
    t = _t(p.duration_s)
    u = t / max(p.duration_s, 1e-3)
    tone = _sweep(200 + 1800 * u**2)
    air = _filtered(_noise(len(t), p.seed), 2000, 9000)
    return _finish((tone * 0.5 + air * 0.5) * u**1.5, p)


@SFX.register()
def ding(p: Sfx) -> F32:
    """Bright bell for 'correct' and highlights."""
    t = _t(p.duration_s)
    partials = sum(amp * np.sin(2 * np.pi * 1320 * ratio * t) for ratio, amp in ((1, 1.0), (2.76, 0.5), (5.4, 0.25)))
    return _finish(partials * np.exp(-t / 0.35), p)


@SFX.register()
def beep(p: Sfx) -> F32:
    """Censor or alert beep (1 kHz)."""
    t = _t(p.duration_s)
    return _finish(np.sin(2 * np.pi * 1000 * t) * _edge_fade(p.duration_s, 0.005), p)


@SFX.register()
def laser(p: Sfx) -> F32:
    """Sci-fi zap."""
    t = _t(min(p.duration_s, 0.5))
    return _finish(np.sign(_sweep(np.linspace(2500, 200, len(t)))) * np.exp(-t / 0.08), p)


@SFX.register()
def coin(p: Sfx) -> F32:
    """Two-note pickup chime (rewards, stats going up)."""
    t = _t(min(p.duration_s, 0.5))
    freq = np.where(t < 0.07, 988, 1319)
    return _finish(np.sign(np.sin(2 * np.pi * np.cumsum(freq) / SR)) * np.exp(-t / 0.15) * 0.6, p)


@SFX.register()
def glitch_noise(p: Sfx) -> F32:
    """Digital stutter for glitch transitions."""
    n = round(p.duration_s * SR)
    rng = np.random.default_rng(p.seed)
    gate = np.repeat(rng.random(n // 400 + 1) > 0.4, 400)[:n]
    return _finish(bitcrush(_stereo(_noise(n, p.seed) * gate), Crush(bits=4, downsample=8))[:, 0], p)


@SFX.register()
def typing(p: Sfx) -> F32:
    """Keyboard clatter for typewriter text."""
    n = round(p.duration_s * SR)
    rng = np.random.default_rng(p.seed)
    out = np.zeros(n)
    hit = _filtered(_noise(round(0.03 * SR), p.seed), 1500, 7000) * np.exp(-np.arange(round(0.03 * SR)) / (0.004 * SR))
    pos = 0
    while pos < n - len(hit):
        out[pos : pos + len(hit)] += hit * rng.uniform(0.5, 1)
        pos += int(rng.uniform(0.06, 0.16) * SR)
    return _finish(out, p)


@SFX.register()
def heartbeat(p: Sfx) -> F32:
    """Lub-dub at 70 bpm (suspense)."""
    t = _t(p.duration_s)
    beat = np.zeros(len(t))
    thump = np.sin(2 * np.pi * 55 * t[: round(0.12 * SR)]) * np.exp(-t[: round(0.12 * SR)] / 0.03)
    for start in np.arange(0, p.duration_s, 60 / 70):
        for offset, amp in ((0.0, 1.0), (0.22, 0.7)):
            sample_idx = round((start + offset) * SR)
            seg = beat[sample_idx : sample_idx + len(thump)]
            seg += thump[: len(seg)] * amp
    return _finish(beat, p)


@SFX.register()
def kick(p: Sfx) -> F32:
    """Drum kick."""
    t = _t(min(p.duration_s, 0.6))
    return _finish(_sweep(60 + 120 * np.exp(-t / 0.03)) * np.exp(-t / 0.15), p)


@SFX.register()
def snare(p: Sfx) -> F32:
    """Drum snare."""
    t = _t(min(p.duration_s, 0.4))
    return _finish(
        _filtered(_noise(len(t), p.seed), 1000, 8000) * np.exp(-t / 0.07)
        + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05),
        p,
    )


@SFX.register()
def hihat(p: Sfx) -> F32:
    """Closed hi-hat tick."""
    t = _t(min(p.duration_s, 0.15))
    noise: NDArray[np.float64] = signal.sosfilt(
        signal.butter(4, 7000, "highpass", fs=SR, output="sos"), _noise(len(t), p.seed)
    )
    return _finish(noise * np.exp(-t / 0.02), p)


class Pad(Sfx):
    duration_s: float = Field(8.0, gt=0, le=600)
    gain_db: float = Field(-18.0, ge=-60, le=12)
    root_hz: float = Field(220.0, gt=20, le=2000)
    bpm: float = Field(90.0, gt=20, le=240, description="Chord changes every bar of 4 beats")
    mood: Literal["bright", "dark", "tense"] = "bright"


PROGRESSIONS = {
    "bright": [(0, 4, 7), (-3, 0, 4), (5, 9, 12), (7, 11, 14)],
    "dark": [(0, 3, 7), (-4, 0, 3), (-2, 2, 5), (-5, -2, 2)],
    "tense": [(0, 3, 6), (1, 4, 7), (0, 3, 6), (-1, 2, 5)],
}


@SFX.register()
def pad(p: Pad) -> F32:
    """Music bed: a soft four-chord loop on the beat grid, to sit under narration."""
    t = _t(p.duration_s)
    bar = 240 / p.bpm
    chord_idx = (t // bar).astype(int) % 4
    out = np.zeros(len(t))
    for slot in range(3):
        semis = np.array([PROGRESSIONS[p.mood][chord][slot] for chord in range(4)])[chord_idx]
        freq = p.root_hz * 2 ** (semis / 12)
        out += np.sin(2 * np.pi * np.cumsum(freq) / SR) + 0.3 * np.sin(4 * np.pi * np.cumsum(freq) / SR)
    swell = 0.7 + 0.3 * np.sin(2 * np.pi * t / bar)
    edge = _edge_fade(p.duration_s, 0.5)
    return _finish(out * swell * edge, p)


@SFX.register()
def drone(p: Pad) -> F32:
    """Low suspense drone."""
    t = _t(p.duration_s)
    base = sum(np.sin(2 * np.pi * p.root_hz / 4 * harmonic * t + harmonic) / harmonic for harmonic in range(1, 6))
    wobble = 1 + 0.2 * np.sin(2 * np.pi * 0.2 * t)
    edge = _edge_fade(p.duration_s, 1.0)
    return _finish(base * wobble * edge, p)


@SFX.register("pyo")
def bell_fm(p: Sfx) -> F32:
    """FM bell (pyo FM): magical, chime-like accents."""
    return run_pyo("sfx", "bell_fm", p, duration_s=p.duration_s)


@SFX.register("pyo")
def wind(p: Sfx) -> F32:
    """Gusting wind bed (pyo filtered noise with random gusts)."""
    return run_pyo("sfx", "wind", p, duration_s=p.duration_s)


@SFX.register("pyo")
def space_sweep(p: Sfx) -> F32:
    """Resonant sci-fi sweep (pyo)."""
    return run_pyo("sfx", "space_sweep", p, duration_s=p.duration_s)


def synth(name: str, params: dict[str, Any]) -> F32:
    entry, p = SFX.parse(name, params)
    return np.asarray(entry.fn(p), np.float32)


# ------------------------------------------------------------------------------------------------ mixer
# Ducking follows the voice envelope in 10 ms blocks: the music drops to
# depth_db while the voice sits above -40 dBFS, then eases back with the
# track's own attack/release. Block size and threshold are fixed because they
# describe hearing, not the timeline.
VOICE_ACTIVE_DBFS = -40.0
_DUCK_ENVELOPE_ATTACK_S = 0.01
_DUCK_ENVELOPE_RELEASE_S = 0.2


def duck_gain(voice: F32, depth_db: float, attack_s: float, release_s: float) -> NDArray[np.float64]:
    """Gain curve for the music: depth_db while the voice is active, smoothed with attack/release."""
    voice_present = _follow(np.abs(voice).max(axis=1), _DUCK_ENVELOPE_ATTACK_S, _DUCK_ENVELOPE_RELEASE_S)
    duck_target = np.where(voice_present > db(VOICE_ACTIVE_DBFS), db(depth_db), 1.0)
    return 1 - _follow(1 - duck_target, attack_s, release_s)


def _place(bus: F32, x: F32, start: int) -> None:
    if start >= len(bus) or not len(x):
        return
    end = min(len(bus), start + len(x))
    bus[start:end] += x[: end - start]


def render_timeline_track(
    tl: Timeline, track: AudioTrack, resolve: Callable[[str], Path], ff: str
) -> tuple[str, F32, int]:
    """Decode one timeline audio track with trim/loop/effects/fades; returns (role, samples, start)."""
    samples = ffmpeg.decode_audio(ff, resolve(track.asset), start_s=track.trim_start_s, duration_s=track.duration_s)
    total_n = round(tl.duration_s * SR)
    start_n = round(track.start_f / tl.fps * SR)
    if track.loop and len(samples):
        samples = np.tile(samples, (int(np.ceil((total_n - start_n) / len(samples))), 1))[: max(total_n - start_n, 0)]
    samples = apply_effects(samples, track.effects)
    samples = fade(samples * db(track.volume_db), Fade(in_s=track.fade_in_s, out_s=track.fade_out_s))
    return track.role, samples, start_n


def _layer_gain(layer: Layer, samples: F32, fps: int) -> F32:
    """Per-sample gain of a layer's volume automation as a column; points are frames from the layer start."""
    return gain_curve(layer.volume_points, len(samples), fps, SR)[:, None]


def _atempo_filters(speed: float) -> str:
    """ffmpeg ``atempo`` chain for ``speed``, one stage per :func:`vicp.core.audio_mixer.atempo_chain` factor.

    A single atempo only covers [0.5, 2], so extreme speeds are several filters (4.0 -> ``atempo=2,atempo=2``).
    """
    return ",".join(f"atempo={factor:g}" for factor in atempo_chain(speed))


def atempo(x: F32, speed: float, ff: str) -> F32:
    """Time-stretch ``x`` by ``speed`` with ffmpeg's atempo, keeping the pitch (the ffmpeg path).

    The factor is split by :func:`vicp.core.audio_mixer.atempo_chain`, which the mixer's ffmpeg plan
    also uses. The numpy paths (the ``speed`` audio effect, ``audio_mixer.Track.render_numpy``)
    resample instead, so the pitch follows there; use this helper when pitch must be kept.
    ``speed`` 1.0 (or empty audio) returns ``x`` untouched.
    """
    if speed == 1.0 or not len(x):
        return x
    channels = x.shape[1]
    raw = ffmpeg.run(
        [
            ff,
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            str(channels),
            "-i",
            "pipe:0",
            "-af",
            _atempo_filters(speed),
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            str(channels),
            "pipe:1",
        ],
        stdin=np.ascontiguousarray(x, np.float32).tobytes(),
    ).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def render_video_layer_audio(
    tl: Timeline, layer: Layer, resolve: Callable[[str], Path], ff: str, ffprobe: str
) -> tuple[F32, int] | None:
    """Decode a video layer's own soundtrack, or None when it carries no audio.

    The sound follows the layer's playback: the source window
    ``[start_s, start_s + length * speed)`` (``clamped_duration``) is decoded,
    reversed when ``VideoSource.reverse`` is set, then time-stretched by
    :func:`atempo` when ``speed != 1`` (pitch kept, unlike the resampling
    ``speed`` effect). ``AudioSource`` carries only ``asset`` and ``volume_db``,
    so its sound plays at the layer length with no speed or trim.

    ``has_audio`` probes once per call (cold in render workers); pass
    already-probed maps from the parent when batching layers (see audit N4).
    """
    src = layer.source
    length = (layer.end_f - layer.start_f) / tl.fps
    if isinstance(src, AudioSource):
        samples = ffmpeg.decode_audio(ff, resolve(src.asset), duration_s=length)
        return samples * db(src.volume_db) * _layer_gain(layer, samples, tl.fps), round(layer.start_f / tl.fps * SR)
    if not (isinstance(src, VideoSource) and src.audio and ffmpeg.has_audio(ffprobe, resolve(src.asset))):
        return None
    duration = src.clamped_duration(length * src.speed)
    samples = ffmpeg.decode_audio(ff, resolve(src.asset), start_s=src.start_s, duration_s=duration)
    if src.reverse:
        samples = samples[::-1].copy()
    if src.speed != 1:
        samples = atempo(samples, src.speed, ff)
    return samples * db(src.volume_db) * _layer_gain(layer, samples, tl.fps), round(layer.start_f / tl.fps * SR)


def mix(tl: Timeline, resolve: Callable[[str], Path], ff: str, ffprobe: str) -> F32:
    """Render every audio track and every video layer's own sound into one stereo 48 kHz signal."""
    total_n = round(tl.duration_s * SR)
    role_buses = {role: np.zeros((total_n, 2), np.float32) for role in ("voice", "music", "sfx")}
    for track in tl.audio:
        role, samples, start_n = render_timeline_track(tl, track, resolve, ff)
        _place(role_buses[role], samples, start_n)
    for layer in tl.layers:
        if not layer.enabled:  # a disabled layer keeps its timing but contributes no sound
            continue
        rendered = render_video_layer_audio(tl, layer, resolve, ff, ffprobe)
        if rendered is not None:
            samples, start_n = rendered
            _place(role_buses["sfx"], samples, start_n)
    if tl.ducking.enabled:
        duck_cfg = tl.ducking
        role_buses["music"] *= duck_gain(role_buses["voice"], duck_cfg.depth_db, duck_cfg.attack_s, duck_cfg.release_s)[
            :, None
        ].astype(np.float32)
    out: F32 = role_buses["voice"] + role_buses["music"] + role_buses["sfx"]
    return out
