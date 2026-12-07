"""Audio analysis: loudness (LUFS), true peak, clipping and silence (OpenMontage #56)."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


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
