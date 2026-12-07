"""Subtitle burn-in: overlay SRT/ASS onto video with ffmpeg (OpenFilm captions #11)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def burn_subtitles(
    video_path: str | Path,
    subtitle_path: str | Path,
    output_path: str | Path,
    *,
    font: str = "DejaVu Sans",
    font_size: int = 24,
    position: str = "bottom",
) -> dict[str, Any]:
    """Burn an SRT/ASS subtitle file into a video with ffmpeg. Returns status dict."""
    _ = position
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return {"ok": False, "error": "ffmpeg not found"}
    vf = f"subtitles='{subtitle_path}':force_style='FontName={font},FontSize={font_size}'"
    try:
        out = subprocess.run(
            [ffmpeg, "-y", "-i", str(video_path), "-vf", vf, str(output_path)],
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        return {"ok": out.returncode == 0, "returncode": out.returncode, "stderr": (out.stderr or "")[-500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
