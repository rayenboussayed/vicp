"""Post-render self-review (OpenMontage): ffprobe + frame extraction + audio levels + promise + subtitles."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vicp.core.audio_analysis import analyze_audio
from vicp.core.delivery_promise import DeliveryPromise, validate_promise


@dataclass
class SelfReviewReport:
    ok: bool
    issues: list[str] = field(default_factory=list)
    ffprobe: dict[str, Any] = field(default_factory=dict)
    frame_count: int = 0
    audio_silence: bool = False
    audio_clipping: bool = False
    subtitle_present: bool = False


def _ffprobe(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return {}
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if out.returncode != 0:
            return {}
        return json.loads(out.stdout or "{}")  # type: ignore[no-any-return]
    except (OSError, json.JSONDecodeError, subprocess.TimeoutExpired):
        return {}


def _frame_count(stream: dict[str, Any], duration_s: float) -> int:
    """Frames in a probed video stream: nb_frames tag, else avg_frame_rate x duration."""
    nb_frames = stream.get("nb_frames")
    try:
        if nb_frames:
            return int(nb_frames)
    except (TypeError, ValueError):
        pass
    rate = str(stream.get("avg_frame_rate", ""))
    try:
        numerator, denominator = rate.split("/", 1)
        fps = int(numerator) / max(1, int(denominator))
    except (ValueError, ZeroDivisionError):
        return 0
    return round(fps * duration_s) if fps > 0 else 0


def self_review(
    path: str | Path,
    *,
    promise: DeliveryPromise | None = None,
    motion_ratio: float = 0.0,
    has_subtitles: bool = False,
    require_subtitles: bool = False,
    min_duration_s: float = 0.0,
) -> SelfReviewReport:
    p = Path(path)
    report = SelfReviewReport(ok=True)
    info = _ffprobe(p)
    report.ffprobe = info
    if not info:
        report.ok = False
        report.issues.append("ffprobe failed")
        return report
    fmt = info.get("format", {}) or {}
    dur = float(fmt.get("duration", 0) or 0)
    if min_duration_s and dur < min_duration_s:
        report.issues.append(f"duration {dur:.2f}s < {min_duration_s:.2f}s")
    streams = info.get("streams", []) or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        report.issues.append("no video stream")
    else:
        report.frame_count = _frame_count(video_streams[0], dur)
    if not audio_streams:
        report.issues.append("no audio stream")
    else:
        # Informational levels (qc.report gates loudness/true-peak for delivery).
        analysis = analyze_audio(p)
        if analysis.ok:
            report.audio_silence = analysis.silence_ratio >= 0.99
            report.audio_clipping = analysis.clipping
    # black-frame / freeze detection via ffmpeg (best effort)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None and p.exists():
        try:
            out = subprocess.run(
                [ffmpeg, "-i", str(p), "-vf", "blackdetect=d=0.5:pix_th=0.10", "-an", "-f", "null", "-"],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if "black_start" in (out.stderr or ""):
                report.issues.append("black frames detected")
        except (OSError, subprocess.TimeoutExpired):
            pass
    if promise is not None:
        issues = validate_promise(promise, motion_ratio=motion_ratio)
        report.issues.extend(issues)
    report.subtitle_present = has_subtitles
    if require_subtitles and not has_subtitles:
        report.issues.append("subtitles missing")
    report.ok = not report.issues
    return report
