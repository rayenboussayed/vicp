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

from .ffmpeg import has_audio as _has_audio_stream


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
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Keep only the given (start, end) ranges, concatenating them into one video.

    A silent input is cut video-only; without ``ffprobe_bin`` the input is
    assumed to have sound (the old behaviour).
    """
    ff = _ffmpeg(ffmpeg_bin)
    if ff is None:
        return {"ok": False, "error": "ffmpeg not found"}
    ranges = [(a, b) for a, b in kept_ranges if b > a]  # zero-length ranges break concat
    if not ranges:
        return {"ok": False, "error": "no kept ranges"}
    try:
        with_sound = _has_audio_stream(ffprobe_bin, Path(input_path)) if ffprobe_bin else True
    except (OSError, RuntimeError, ValueError) as exc:
        return {"ok": False, "error": f"ffprobe failed: {exc}"}
    # Build a filter_complex with trim+concat for each kept range.
    parts: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for i, (a, b) in enumerate(ranges):
        parts.append(f"[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS[v{i}]")
        video_labels.append(f"[v{i}]")
        if with_sound:
            parts.append(f"[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{i}]")
            audio_labels.append(f"[a{i}]")
    parts.append(f"{''.join(video_labels)}concat=n={len(ranges)}:v=1:a=0[v]")
    if with_sound:
        parts.append(f"{''.join(audio_labels)}concat=n={len(ranges)}:v=0:a=1[a]")
    args = [ff, "-y", "-i", str(input_path), "-filter_complex", ";".join(parts), "-map", "[v]"]
    if with_sound:
        args += ["-map", "[a]"]
    args.append(str(output_path))
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=1800, check=False)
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
