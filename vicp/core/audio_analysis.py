"""Audio analysis: loudness (LUFS), true peak, clipping and silence (OpenMontage #56).

The mix analysis extras at the bottom - short-term LUFS, per-scene loudness, a waveform PNG and
per-track sample lookup - are pure numpy/Pillow arithmetic over decoded PCM (fframes audit P1 #32).
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from vicp.core.waveform import from_samples


@dataclass
class AudioAnalysis:
    lufs: float | None = None
    true_peak_db: float | None = None
    lra: float | None = None
    clipping: bool = False
    silence_ratio: float = 0.0
    ok: bool = True
    errors: list[str] = field(default_factory=list)


def analyze_audio(path: str | Path, *, silence_db: float = -35.0, min_silence_s: float = 0.5) -> AudioAnalysis:
    """Measure integrated loudness and detect clipping/silence with ffmpeg."""
    if not Path(path).exists():
        return AudioAnalysis(ok=False, errors=["file not found"])
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return AudioAnalysis(ok=False, errors=["ffmpeg not found"])
    res = AudioAnalysis()
    try:
        out = subprocess.run(
            [ffmpeg, "-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return AudioAnalysis(ok=False, errors=[str(exc)])
    stderr = out.stderr or ""
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.DOTALL)
    if m:
        import json

        try:
            data = json.loads(m.group(0))
            res.lufs = float(data.get("input_i", "nan"))
            res.true_peak_db = float(data.get("input_tp", "nan"))
            res.lra = float(data.get("input_lra", "nan"))
            res.clipping = res.true_peak_db is not None and res.true_peak_db > -0.1
        except (ValueError, TypeError):
            res.errors.append("could not parse loudnorm output")
    else:
        res.errors.append("loudnorm output missing")
    # Silence ratio via silencedetect.
    try:
        out2 = subprocess.run(
            [
                ffmpeg,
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
            timeout=600,
            check=False,
        )
        total_silence = 0.0
        starts: list[float] = []
        for line in (out2.stderr or "").splitlines():
            if "silence_start:" in line:
                try:
                    starts.append(float(line.split("silence_start:")[1].split()[0]))
                except (ValueError, IndexError):
                    continue
            elif "silence_end:" in line and starts:
                try:
                    end = float(line.split("silence_end:")[1].split()[0])
                except (ValueError, IndexError):
                    continue
                total_silence += max(0.0, end - starts.pop())
        # duration
        import json as _json

        ffprobe = shutil.which("ffprobe")
        dur = 0.0
        if ffprobe:
            p = subprocess.run(
                [ffprobe, "-v", "error", "-show_format", "-of", "json", str(path)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            try:
                dur = float((_json.loads(p.stdout or "{}").get("format", {}) or {}).get("duration", 0) or 0)
            except (ValueError, TypeError):
                dur = 0.0
        res.silence_ratio = round(total_silence / dur, 4) if dur else 0.0
    except (OSError, subprocess.TimeoutExpired) as exc:
        res.errors.append(str(exc))
    return res


# BS.1770's LUFS offset, the silence floor shared by every level here, the K-weighting
# corner frequencies and the 16-bit PCM full scale waveform.from_samples documents.
_LOUDNESS_OFFSET = -0.691
_SILENCE_FLOOR = -70.0
_SHELF_HZ = 1681.97
_SHELF_DB = 4.0
_HIGHPASS_HZ = 38.14
_PCM_FULL_SCALE = 32768.0


def _mono(samples: NDArray[np.number]) -> NDArray[np.float64]:
    """Collapse ``(n, channels)`` audio to mono by averaging channels; other shapes flatten."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 2:
        mono: NDArray[np.float64] = values.mean(axis=1)
        return mono
    if values.ndim > 2:
        return values.reshape(-1)
    return values


def _k_weight_response(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Magnitude of an approximate K-weighting curve: 4 dB high shelf over a 38 Hz high-pass."""
    shelf_gain = 10.0 ** (_SHELF_DB / 20.0)
    x = freqs / _SHELF_HZ
    shelf = np.sqrt((1.0 + (shelf_gain * x) ** 2) / (1.0 + x**2))
    ratio = freqs / _HIGHPASS_HZ
    highpass = ratio**2 / np.sqrt(1.0 + ratio**4)
    response: NDArray[np.float64] = shelf * highpass
    return response


def _k_weight(values: NDArray[np.float64], rate: int) -> NDArray[np.float64]:
    """Zero-phase K-weighting approximation applied in the frequency domain."""
    if values.size == 0:
        return values
    freqs = np.fft.rfftfreq(values.size, 1.0 / rate)
    weighted: NDArray[np.float64] = np.fft.irfft(np.fft.rfft(values) * _k_weight_response(freqs), n=values.size)
    return weighted


def _lufs(chunk: NDArray[np.floating]) -> float:
    """LUFS of an already K-weighted ``chunk``, with the -70 floor applied."""
    if chunk.size == 0:
        return _SILENCE_FLOOR
    mean_square = float(np.mean(chunk.astype(np.float64) ** 2))
    if mean_square <= 0.0:
        return _SILENCE_FLOOR
    return max(_SILENCE_FLOOR, _LOUDNESS_OFFSET + 10.0 * math.log10(mean_square))


def _peak_db(chunk: NDArray[np.floating]) -> float:
    """Peak level of ``chunk`` in dBFS, floored at -70."""
    if chunk.size == 0:
        return _SILENCE_FLOOR
    peak = float(np.max(np.abs(chunk)))
    if peak <= 0.0:
        return _SILENCE_FLOOR
    return max(_SILENCE_FLOOR, 20.0 * math.log10(peak))


def short_term_lufs(samples: NDArray[np.number], rate: int, window_s: float = 3.0) -> list[float]:
    """K-weighted short-term loudness, one value per 1 s hop.

    Each value is the loudness of the ``window_s`` window starting at that hop, so there is one
    entry per second of audio and the final window is truncated to what is left. This is an
    approximation of EBU R128 short-term loudness - the K-weighting is a zero-phase magnitude
    curve (4 dB shelf over a 38 Hz high-pass) instead of the exact BS.1770 biquads - so prefer
    :func:`analyze_audio` when exact EBU measurement is available. Silence is floored at
    -70 LUFS. Empty input gives ``[]``.

    Raises:
        ValueError: if ``rate`` or ``window_s`` is not positive.
    """
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if window_s <= 0:
        raise ValueError(f"window_s must be > 0, got {window_s}")
    values = _mono(samples)
    if values.size == 0:
        return []
    weighted = _k_weight(values, rate)
    window = max(1, round(window_s * rate))
    hop = max(1, rate)
    return [_lufs(weighted[start : start + window]) for start in range(0, values.size, hop)]


def per_scene_loudness(
    samples: NDArray[np.number], rate: int, scenes: list[tuple[float, float]]
) -> list[dict[str, float]]:
    """Loudness and peak of each ``(start_s, end_s)`` scene, clipped to the audio.

    Returns one ``{"start_s", "end_s", "lufs", "peak_db"}`` dict per scene, in order, where
    ``start_s``/``end_s`` are the clipped range actually analysed (seconds) and both levels share
    the -70 floor. ``lufs`` uses the same K-weighted approximation as :func:`short_term_lufs`;
    ``peak_db`` is the raw sample peak in dBFS. Scenes past the end of the audio analyse nothing
    and read -70.

    Raises:
        ValueError: if ``rate`` is not positive.
    """
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    values = _mono(samples)
    weighted = _k_weight(values, rate)
    duration_s = values.size / rate
    result: list[dict[str, float]] = []
    for start_s, end_s in scenes:
        start = min(max(float(start_s), 0.0), duration_s)
        end = min(max(float(end_s), start), duration_s)
        lo = min(round(start * rate), values.size)
        hi = min(round(end * rate), values.size)
        result.append(
            {
                "start_s": round(start, 6),
                "end_s": round(end, 6),
                "lufs": _lufs(weighted[lo:hi]),
                "peak_db": _peak_db(values[lo:hi]),
            }
        )
    return result


def waveform_png(
    samples: NDArray[np.number],
    out: str,
    width: int = 1000,
    height: int = 200,
    color: str = "#4c8bf5",
) -> str:
    """Draw a symmetric waveform of ``samples`` and save it as a PNG at ``out``.

    The samples are reduced to at most ``width`` min/max buckets with
    :func:`vicp.core.waveform.from_samples` and each bucket becomes one vertical bar centred on
    the image midline, on a white background. Multichannel input is averaged to mono (integer
    input keeps :func:`from_samples`' 16-bit PCM scaling). Returns ``out``.

    Raises:
        ValueError: if ``width`` or ``height`` is not positive.
    """
    if width < 1 or height < 1:
        raise ValueError(f"need width and height >= 1, got {width}x{height}")
    raw = np.atleast_1d(np.asarray(samples))
    mono: list[int] | list[float]
    if raw.ndim == 1:
        mono = raw.tolist()
    else:
        scaled = raw.astype(np.float64)
        if np.issubdtype(raw.dtype, np.integer):
            scaled /= _PCM_FULL_SCALE
        mono = scaled.mean(axis=tuple(range(1, raw.ndim))).tolist()
    peaks = from_samples(mono, buckets=width)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    mid = height / 2.0
    slot = width / peaks.buckets if peaks.buckets else 0.0
    for i, (lo, hi) in enumerate(zip(peaks.min_values, peaks.max_values, strict=True)):
        x = round(i * slot + slot / 2)
        top = max(0, min(height - 1, round(mid - hi * mid)))
        bottom = max(0, min(height - 1, round(mid - lo * mid)))
        draw.line([(x, top), (x, bottom)], fill=color)
    image.save(out, format="PNG")
    return out


def tracks_at_time(samples: list[NDArray[np.number]], t: float, rate: int) -> list[float]:
    """Sample value of every track at time ``t`` seconds, 0.0 when out of range.

    ``t`` maps to sample index ``floor(t * rate)``. A track may be mono ``(n,)`` or multichannel
    ``(n, channels)``: a multichannel track returns the mean of its channels at that index.
    Empty tracks, indices before 0 and indices past the end of a track read 0.0, so the result
    always has one entry per input track.

    Raises:
        ValueError: if ``rate`` is not positive.
    """
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    index = math.floor(t * rate)
    values: list[float] = []
    for track in samples:
        data = np.asarray(track, dtype=np.float64)
        if data.ndim == 0 or data.size == 0 or not 0 <= index < data.shape[0]:
            values.append(0.0)
            continue
        frame = data[index]
        values.append(float(np.mean(frame)) if frame.size else 0.0)
    return values
