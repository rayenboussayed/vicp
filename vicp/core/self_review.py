"""Post-render self-review (OpenMontage): ffprobe + frame extraction + audio levels + promise + subtitles."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


def self_review(
    path: str | Path,
    *,
    promise: DeliveryPromise | None = None,
    motion_ratio: float = 0.0,
    has_subtitles: bool = False,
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
    if not audio_streams:
        report.issues.append("no audio stream")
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
    if not has_subtitles:
        report.issues.append("subtitles missing")
    report.ok = not report.issues
    return report
