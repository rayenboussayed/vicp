"""Silence cutter: auto-trim silence from audio/video (OpenMontage)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def detect_silence(
    path: str | Path,
    *,
    noise_db: float = -35.0,
    min_silence_s: float = 0.5,
    ffmpeg_bin: str | None = None,
) -> list[dict[str, float]]:
    """Return list of {start, end} silence intervals via ffmpeg silencedetect."""
    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if ffmpeg is None:
        return []
    try:
        out = subprocess.run(
            [ffmpeg, "-i", str(path), "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_s}", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        intervals: list[dict[str, float]] = []
        cur: dict[str, float] | None = None
        for line in (out.stderr or "").splitlines():
            if "silence_start:" in line:
                try:
                    val = float(line.split("silence_start:")[1].split()[0])
                except (ValueError, IndexError):
                    continue
                cur = {"start": val}
            elif "silence_end:" in line and cur is not None:
                try:
                    val = float(line.split("silence_end:")[1].split()[0])
                except (ValueError, IndexError):
                    continue
                cur["end"] = val
                intervals.append(cur)
                cur = None
        return intervals
    except (OSError, subprocess.TimeoutExpired):
        return []


def cut_plan(intervals: list[dict[str, float]], total_duration: float) -> list[tuple[float, float]]:
    """Invert silence intervals into kept (start, end) ranges."""
    if not intervals:
        return [(0.0, total_duration)] if total_duration > 0 else []
    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for iv in sorted(intervals, key=lambda x: x.get("start", 0.0)):
        s = iv.get("start", 0.0)
        e = iv.get("end", s)
        if s > cursor:
            kept.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < total_duration:
        kept.append((cursor, total_duration))
    return [(a, b) for a, b in kept if b - a > 0.05]
