"""Post-render finishing: apply auto-reframe, silence cuts and audio mixes with ffmpeg.

These are the real ffmpeg invocations that turn the plans produced by
``core.reframe``, ``core.silence_cutter`` and ``core.audio_mixer`` into a new
video file. They are intentionally small, testable wrappers around ffmpeg.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def _ffmpeg(ffmpeg_bin: str | None = None) -> str | None:
    """The configured binary when given, else ffmpeg from PATH."""
    return ffmpeg_bin or shutil.which("ffmpeg")


def apply_reframe(
    input_path: str | Path, output_path: str | Path, crop_filter: str, ffmpeg_bin: str | None = None
) -> dict[str, Any]:
    """Apply a crop/scale filter (from ``ReframePlan.ffmpeg_crop``) to a video."""
    ff = _ffmpeg(ffmpeg_bin)
    if ff is None:
        return {"ok": False, "error": "ffmpeg not found"}
    try:
        out = subprocess.run(
            [ff, "-y", "-i", str(input_path), "-vf", crop_filter, "-c:a", "copy", str(output_path)],
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        return {"ok": out.returncode == 0, "returncode": out.returncode, "stderr": (out.stderr or "")[-500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}


def apply_silence_cut(
    input_path: str | Path,
    output_path: str | Path,
    kept_ranges: list[tuple[float, float]],
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Keep only the given (start, end) ranges, concatenating them into one video."""
    ff = _ffmpeg(ffmpeg_bin)
    if ff is None:
        return {"ok": False, "error": "ffmpeg not found"}
    if not kept_ranges:
        return {"ok": False, "error": "no kept ranges"}
    # Build a filter_complex with trim+concat for each kept range.
    parts: list[str] = []
    labels: list[str] = []
    for i, (a, b) in enumerate(kept_ranges):
        parts.append(f"[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS[v{i}]")
        parts.append(f"[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{i}]")
        labels.append(f"[v{i}][a{i}]")
    parts.append(f"{''.join(labels)}concat=n={len(kept_ranges)}:v=1:a=1[v][a]")
    graph = ";".join(parts)
    try:
        out = subprocess.run(
            [
                ff,
                "-y",
                "-i",
                str(input_path),
                "-filter_complex",
                graph,
                "-map",
                "[v]",
                "-map",
                "[a]",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        return {"ok": out.returncode == 0, "returncode": out.returncode, "stderr": (out.stderr or "")[-500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}


def apply_audio_mix(
    video_path: str | Path,
    tracks: list[tuple[str, float]],
    output_path: str | Path,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Replace a video's audio with a mix of the given (audio_path, gain_db) tracks."""
    ff = _ffmpeg(ffmpeg_bin)
    if ff is None:
        return {"ok": False, "error": "ffmpeg not found"}
    if not tracks:
        return {"ok": False, "error": "no tracks"}
    args: list[str] = [ff, "-y", "-i", str(video_path)]
    for path, _ in tracks:
        args.extend(["-i", str(path)])
    filters: list[str] = []
    labels: list[str] = []
    for i, (_, gain) in enumerate(tracks, start=1):
        filters.append(f"[{i}:a]volume={gain}dB[a{i}]")
        labels.append(f"[a{i}]")
    # normalize=0 keeps the requested gains (amix otherwise divides by the input count),
    # and -shortest keeps the sound inside the picture.
    filters.append(
        f"{''.join(labels)}amix=inputs={len(tracks)}:duration=longest:dropout_transition=2:normalize=0[aout]"
    )
    graph = ";".join(filters)
    args.extend(
        ["-filter_complex", graph, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-shortest", str(output_path)]
    )
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=1800, check=False)
        return {"ok": out.returncode == 0, "returncode": out.returncode, "stderr": (out.stderr or "")[-500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
