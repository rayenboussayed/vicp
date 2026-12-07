"""Post-render report (OpenMontage #36).

Collects ffprobe facts about a rendered file (duration, fps, resolution, streams,
frame count, integrated loudness), checks the delivery promise and returns a
structured :class:`RenderReport`. Pure stdlib + ffprobe/ffmpeg subprocesses.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RenderReport:
    """Structured facts about a rendered media file."""

    path: str
    ok: bool
    duration_s: float = 0.0
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    has_video: bool = False
    has_audio: bool = False
    frame_count: int = 0
    lufs: float | None = None
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _parse_rate(rate: str | None) -> float | None:
    """Parse an ffprobe rate string like ``'30/1'`` or ``'29.97'``."""
    if not rate or rate in {"0/0", "N/A"}:
        return None
    if "/" in rate:
        num, den = rate.split("/", 1)
        try:
            d = float(den)
            if d == 0:
                return None
            return float(num) / d
        except ValueError:
            return None
    try:
        return float(rate)
    except ValueError:
        return None


def _ffprobe(path: Path) -> dict[str, Any] | None:
    """Run ffprobe; return parsed JSON or ``None`` on failure."""
    binary = shutil.which("ffprobe")
    if binary is None:
        return None
    try:
        out = subprocess.run(
            [binary, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    try:
        data = json.loads(out.stdout or "{}")
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def _measure_lufs(path: Path) -> float | None:
    """Measure integrated loudness (LUFS) via ffmpeg ebur128, or ``None``."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    matches = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", out.stderr or "")
    if not matches:
        return None
    last = matches[-1]
    if last == "-inf":
        return None
    try:
        value = float(last)
    except ValueError:
        return None
    if math.isinf(value) or value <= -69.0:
        return None
    return value


def build_report(
    path: str | Path,
    *,
    expected_duration_s: float | None = None,
    expected_fps: float | None = None,
    has_subtitles: bool = False,
    promise_type: Any = None,
) -> RenderReport:
    """Build a :class:`RenderReport` for ``path`` using ffprobe.

    Missing files or ffprobe failures set ``ok=False`` and populate ``issues``.
    """
    p = Path(path)
    report = RenderReport(path=str(p), ok=True)

    if not p.is_file():
        report.ok = False
        report.issues.append(f"file not found: {p}")
        return report

    info = _ffprobe(p)
    if info is None:
        report.ok = False
        report.issues.append("ffprobe failed or unavailable")
        return report

    fmt = info.get("format", {}) or {}
    streams = info.get("streams", []) or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    report.has_video = bool(video_streams)
    report.has_audio = bool(audio_streams)

    if not report.has_video:
        report.issues.append("no video stream")
    if not report.has_audio:
        report.issues.append("no audio stream")

    vstream = video_streams[0] if video_streams else None
    if vstream is not None:
        w = vstream.get("width")
        h = vstream.get("height")
        report.width = int(w) if w is not None else None
        report.height = int(h) if h is not None else None
        report.fps = _parse_rate(vstream.get("r_frame_rate") or vstream.get("avg_frame_rate"))
        nb = vstream.get("nb_frames")
        if nb is not None and str(nb) not in {"", "N/A"}:
            try:
                report.frame_count = int(nb)
            except (TypeError, ValueError):
                report.frame_count = 0

    dur_raw = fmt.get("duration")
    if dur_raw is None and vstream is not None:
        dur_raw = vstream.get("duration")
    try:
        report.duration_s = float(dur_raw) if dur_raw is not None else 0.0
    except (TypeError, ValueError):
        report.duration_s = 0.0

    if report.frame_count == 0 and report.duration_s > 0 and report.fps:
        report.frame_count = round(report.duration_s * report.fps)

    if expected_duration_s is not None and abs(report.duration_s - expected_duration_s) > 0.5:
        report.issues.append(f"duration {report.duration_s:.2f}s != expected {expected_duration_s:.2f}s")
    if expected_fps is not None and report.fps is not None and abs(report.fps - expected_fps) > 0.5:
        report.issues.append(f"fps {report.fps:.2f} != expected {expected_fps:.2f}")

    lufs = _measure_lufs(p)
    report.lufs = lufs
    if lufs is None:
        report.warnings.append("loudness unavailable")

    if promise_type is not None:
        report.warnings.append(f"promise_type={promise_type}")

    if not has_subtitles:
        report.warnings.append("subtitles not declared")

    report.ok = not report.issues
    return report


def verify_promise(report: RenderReport, min_duration_s: float) -> list[str]:
    """Return a list of promise violations (empty == ok)."""
    violations: list[str] = []
    if not report.ok:
        violations.append("render report not ok")
    if report.duration_s < min_duration_s:
        violations.append(f"duration {report.duration_s:.2f}s < {min_duration_s:.2f}s")
    if not report.has_video:
        violations.append("missing video stream")
    if not report.has_audio:
        violations.append("missing audio stream")
    return violations


def to_dict(report: RenderReport) -> dict[str, Any]:
    """Serialize a :class:`RenderReport` to a plain dict."""
    return asdict(report)
