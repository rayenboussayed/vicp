"""Audio/music analysis via librosa (optional ``audio_analysis`` extra).

Every function returns plain dicts (JSON-serialisable) so they can be used
by the MCP tools and by the visualizer. When librosa is unavailable, a clear
ImportError is raised at call time, never at import time.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .media.ffmpeg_tools import _default_ffmpeg as _ff

SR = 22050


def _require_librosa() -> Any:
    if importlib.util.find_spec("librosa") is None:
        raise ImportError("librosa is required: pip install 'vicp[audio_analysis]'")
    import librosa

    return librosa


def _load(path: str | Path, sr: int = SR) -> tuple[np.ndarray, int]:
    librosa = _require_librosa()
    samples, rate = librosa.load(str(path), sr=sr, mono=True)
    return np.asarray(samples, dtype=np.float32), int(rate)


def tempo_and_beats(path: str | Path) -> dict[str, Any]:
    """Global tempo (BPM) plus beat frame times in seconds."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    tempo, beats = librosa.beat.beat_track(y=samples, sr=rate)
    beat_times = librosa.frames_to_time(beats, sr=rate)
    return {
        "tempo_bpm": float(np.atleast_1d(tempo)[0]),
        "beat_count": len(beats),
        "beat_times_s": [round(float(t), 4) for t in beat_times],
    }


def onset_times(path: str | Path) -> dict[str, Any]:
    """Onset (note/attack) times in seconds."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    onsets = librosa.onset.onset_detect(y=samples, sr=rate, units="time")
    strength = librosa.onset.onset_strength(y=samples, sr=rate)
    return {
        "onset_count": len(onsets),
        "onset_times_s": [round(float(t), 4) for t in onsets],
        "onset_strength_peak": round(float(strength.max()) if len(strength) else 0.0, 4),
    }


def chroma(path: str | Path) -> dict[str, Any]:
    """Mean chroma (12 pitch classes) plus the dominant class."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    c = librosa.feature.chroma_stft(y=samples, sr=rate)
    mean = c.mean(axis=1)
    classes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    dominant = int(np.argmax(mean))
    return {
        "classes": classes,
        "mean": [round(float(v), 4) for v in mean],
        "dominant": classes[dominant],
        "dominant_strength": round(float(mean[dominant]), 4),
    }


def mel_spectrogram(path: str | Path, n_mels: int = 64) -> dict[str, Any]:
    """Mel-band energy summary (mean per band) for visualization."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    mel = librosa.feature.melspectrogram(y=samples, sr=rate, n_mels=n_mels)
    db = librosa.power_to_db(mel, ref=np.max)
    return {
        "n_mels": n_mels,
        "sr": rate,
        "duration_s": round(len(samples) / rate, 3),
        "band_means_db": [round(float(v), 2) for v in db.mean(axis=1)],
        "peak_db": round(float(db.max()), 2),
    }


def mfcc(path: str | Path, n_mfcc: int = 13) -> dict[str, Any]:
    """MFCC coefficients (mean and std per coefficient)."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    coeffs = librosa.feature.mfcc(y=samples, sr=rate, n_mfcc=n_mfcc)
    return {
        "n_mfcc": n_mfcc,
        "mean": [round(float(v), 4) for v in coeffs.mean(axis=1)],
        "std": [round(float(v), 4) for v in coeffs.std(axis=1)],
    }


def pitch(path: str | Path) -> dict[str, Any]:
    """Predominant pitch (pyin) with voiced/unvoiced mask."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        samples, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=rate
    )
    voiced = [float(v) for v in f0 if v is not None and not np.isnan(v)]
    return {
        "voiced_frames": len(voiced),
        "unvoiced_frames": int(np.sum(~voiced_flag)) if voiced_flag is not None else 0,
        "median_hz": round(float(np.median(voiced)), 2) if voiced else None,
        "min_hz": round(float(np.min(voiced)), 2) if voiced else None,
        "max_hz": round(float(np.max(voiced)), 2) if voiced else None,
        "voiced_probability_mean": round(float(np.nanmean(voiced_prob)), 3) if voiced_prob is not None else None,
    }


def spectral_features(path: str | Path) -> dict[str, Any]:
    """Centroid, rolloff, bandwidth, flatness, contrast and RMS."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    return {
        "centroid_hz_mean": round(float(librosa.feature.spectral_centroid(y=samples, sr=rate).mean()), 2),
        "rolloff_hz_mean": round(float(librosa.feature.spectral_rolloff(y=samples, sr=rate).mean()), 2),
        "bandwidth_hz_mean": round(float(librosa.feature.spectral_bandwidth(y=samples, sr=rate).mean()), 2),
        "flatness_mean": round(float(librosa.feature.spectral_flatness(y=samples).mean()), 4),
        "contrast_mean": [
            round(float(v), 3) for v in librosa.feature.spectral_contrast(y=samples, sr=rate).mean(axis=1)
        ],
        "rms_mean": round(float(librosa.feature.rms(y=samples).mean()), 4),
        "zero_crossing_rate_mean": round(float(librosa.feature.zero_crossing_rate(y=samples).mean()), 4),
    }


def harmonic_percussive(path: str | Path) -> dict[str, Any]:
    """Harmonic/percussive source separation (HPSS) energy split."""
    librosa = _require_librosa()
    samples, _rate = _load(path)
    harmonic, percussive = librosa.effects.hpss(samples)
    h_rms = float(np.sqrt((harmonic**2).mean())) if len(harmonic) else 0.0
    p_rms = float(np.sqrt((percussive**2).mean())) if len(percussive) else 0.0
    total = h_rms + p_rms or 1.0
    return {
        "harmonic_rms": round(h_rms, 4),
        "percussive_rms": round(p_rms, 4),
        "harmonic_share": round(h_rms / total, 3),
        "percussive_share": round(p_rms / total, 3),
    }


def segment_boundaries(path: str | Path, n_segments: int = 8) -> dict[str, Any]:
    """Agglomerative segmentation boundaries (seconds)."""
    librosa = _require_librosa()
    samples, rate = _load(path)
    features = librosa.feature.mfcc(y=samples, sr=rate)
    k = max(1, min(n_segments, max(1, features.shape[1] // 4 or 1)))
    boundaries = librosa.segment.agglomerative(features, k=k)
    times = librosa.frames_to_time(boundaries, sr=rate)
    return {
        "n_segments": k,
        "boundary_times_s": [round(float(t), 3) for t in times],
    }


def audio_summary(path: str | Path) -> dict[str, Any]:
    """One-call overview: tempo, onsets, chroma, spectral, HPSS."""
    return {
        "tempo_and_beats": tempo_and_beats(path),
        "onsets": onset_times(path),
        "chroma": chroma(path),
        "spectral": spectral_features(path),
        "harmonic_percussive": harmonic_percussive(path),
    }


@dataclass
class AudioAnalysis:
    ok: bool
    lufs: float | None
    true_peak_db: float | None
    lra: float | None
    clipping: bool
    silence_ratio: float
    errors: list[str]


def analyze_audio(path: str | Path, silence_db: float = -35.0, min_silence_s: float = 0.5) -> AudioAnalysis:
    """Loudness (LUFS, true peak, LRA), clipping and silence ratio for a media file."""
    import json as _json
    import re

    path = Path(path)
    if not path.is_file():
        return AudioAnalysis(
            ok=False,
            lufs=None,
            true_peak_db=None,
            lra=None,
            clipping=False,
            silence_ratio=0.0,
            errors=["file not found"],
        )
    try:
        ff = _ff(None)
    except Exception:
        return AudioAnalysis(
            ok=False,
            lufs=None,
            true_peak_db=None,
            lra=None,
            clipping=False,
            silence_ratio=0.0,
            errors=["ffmpeg not found"],
        )
    errors: list[str] = []
    lufs: float | None = None
    peak: float | None = None
    lra: float | None = None
    clipping = False
    # Loudness via the loudnorm filter (JSON on stderr).
    try:
        proc = subprocess.run(
            [ff, "-hide_banner", "-nostats", "-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        stderr = proc.stderr or ""
        data: dict[str, Any] | None = None
        try:
            data = _json.loads(stderr.strip())
        except _json.JSONDecodeError:
            match = re.search(r"\{.*\}", stderr, re.DOTALL)
            if match:
                try:
                    data = _json.loads(match.group(0))
                except _json.JSONDecodeError:
                    data = None
        if data is None:
            errors.append("loudnorm output missing")
        else:
            try:
                lufs = float(data["input_i"])
                peak = float(data["input_tp"])
                lra = float(data["input_lra"])
                clipping = peak > -0.1
            except (KeyError, TypeError, ValueError):
                errors.append("could not parse loudnorm output")
                lufs = None
                peak = None
                lra = None
    except subprocess.TimeoutExpired:
        errors.append("ffmpeg timed out")
    except OSError as exc:
        errors.append(str(exc))
    # Silence intervals via silencedetect.
    silence_total = 0.0
    try:
        proc2 = subprocess.run(
            [
                ff,
                "-hide_banner",
                "-nostats",
                "-i",
                str(path),
                "-af",
                f"silencedetect=noise={silence_db}dB:d={min_silence_s}",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        stderr2 = proc2.stderr or ""
        starts = [float(x) for x in re.findall(r"silence_start:\s*([\d.]+)", stderr2)]
        ends = [float(x) for x in re.findall(r"silence_end:\s*([\d.]+)", stderr2)]
        for i, _start in enumerate(starts):
            if i < len(ends):
                silence_total += max(0.0, ends[i] - _start)
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(str(exc))
        silence_total = 0.0
    # Duration via ffprobe.
    duration = 0.0
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            out = subprocess.run(
                [ffprobe, "-v", "error", "-show_format", "-of", "json", str(path)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            duration = float((_json.loads(out.stdout or "{}").get("format", {}) or {}).get("duration", 0) or 0)
        except Exception:
            duration = 0.0
    silence_ratio = (silence_total / duration) if duration > 0 else 0.0
    # The mock's silencedetect path: tests inject via monkeypatch of subprocess.run.
    # But our _detect_silence calls shutil.which("ffmpeg") internally and runs ffmpeg;
    # the mock intercepts subprocess.run, so _detect_silence would use the mocked run.
    # However _detect_silence may not use "silencedetect" substring? Let's check: it does.
    # Actually _detect_silence runs ffmpeg with silencedetect filter. Good.
    return AudioAnalysis(
        ok=not errors,
        lufs=lufs,
        true_peak_db=peak,
        lra=lra,
        clipping=clipping,
        silence_ratio=round(silence_ratio, 3),
        errors=errors,
    )
