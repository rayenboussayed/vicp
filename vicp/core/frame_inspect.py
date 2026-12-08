"""fframes-style frame inspection: probe, strip, frame, onion and audio analyze.

:func:`strip_times` and :func:`onion_times` are pure planning helpers with no
dependencies. :func:`probe`, :func:`extract_frame`, :func:`contact_sheet` and
:func:`audio_analyze` shell out to ffprobe/ffmpeg; Pillow is imported only inside
:func:`contact_sheet`, where a real image is produced.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

_AUDIO_PATTERNS = {
    "integrated_lufs": r"I:\s+(-?[\d.]+|-inf) LUFS",
    "true_peak_dbtp": r"Peak:\s+(-?[\d.]+|-inf) dBFS",
    "lra": r"LRA:\s+(-?[\d.]+|-inf) LU",
}


@dataclass
class FrameSpec:
    """Geometry and timing of a video file.

    Attributes:
        path: The file the values were probed from.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Average frame rate (0.0 when ffprobe reports none).
        duration_s: Container duration in seconds.
    """

    path: str
    width: int
    height: int
    fps: float
    duration_s: float


def _rate(value: object) -> float:
    """Evaluate an ffprobe rational rate such as ``30000/1001``; 0.0 when unusable."""
    num, _, den = str(value or "0/1").partition("/")
    try:
        n, d = float(num), float(den or 1)
    except ValueError:
        return 0.0
    return n / d if d else 0.0


def probe(path: str, ffprobe: str = "ffprobe") -> FrameSpec:
    """Read width, height, fps and duration of ``path`` with ffprobe.

    Raises:
        RuntimeError: when ffprobe is missing, fails, or returns no usable video stream.
    """
    cmd = [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", path]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"ffprobe executable not available: {ffprobe!r}: {exc}") from exc
    if out.returncode != 0:
        detail = (out.stderr or "").strip()[-400:] or f"exit code {out.returncode}"
        raise RuntimeError(f"ffprobe failed on {path!r}: {detail}")
    try:
        data = json.loads(out.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path!r}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"ffprobe returned no JSON object for {path!r}")
    streams = data.get("streams") or []
    video = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), None)
    if video is None or "width" not in video or "height" not in video:
        raise RuntimeError(f"no video stream in {path!r}")
    fmt = data.get("format") or {}
    raw_duration = (fmt.get("duration") if isinstance(fmt, dict) else None) or video.get("duration") or 0.0
    try:
        width, height = int(video["width"]), int(video["height"])
        duration_s = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"ffprobe returned unusable video metadata for {path!r}") from exc
    fps = _rate(video.get("avg_frame_rate"))
    if fps <= 0:
        fps = _rate(video.get("r_frame_rate"))
    return FrameSpec(path=path, width=width, height=height, fps=fps, duration_s=duration_s)


def strip_times(duration_s: float, n: int) -> list[float]:
    """Return ``n`` evenly spaced interior timestamps of a ``duration_s`` clip.

    The endpoints are excluded, so the timestamps sit at
    ``duration_s / (n + 1), ..., n * duration_s / (n + 1)``. Empty when
    ``duration_s`` or ``n`` is not positive.
    """
    if duration_s <= 0 or n <= 0:
        return []
    step = duration_s / (n + 1)
    return [step * (i + 1) for i in range(n)]


def onion_times(center_s: float, duration_s: float, n: int = 5, step_s: float = 0.1) -> list[float]:
    """Return ``n`` timestamps centred on ``center_s``, clamped to ``[0, duration_s]``.

    Neighbours are ``step_s`` apart: ``n = 5`` gives two on each side of the
    centre, an even ``n`` straddles it. Empty when ``duration_s`` or ``n`` is
    not positive.
    """
    if duration_s <= 0 or n <= 0:
        return []
    first = center_s - (n - 1) * step_s / 2
    return [min(max(first + i * step_s, 0.0), duration_s) for i in range(n)]


def extract_frame(path: str, at_s: float, out: str, ffmpeg: str = "ffmpeg") -> str:
    """Write the single frame at ``at_s`` seconds of ``path`` to ``out``; returns ``out``.

    ``-ss`` is placed before ``-i`` for a fast seek, and negative times are
    clamped to zero.

    Raises:
        RuntimeError: when ffmpeg is missing or fails to extract the frame.
    """
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-v", "error", "-ss", f"{max(0.0, at_s):.6f}", "-i", path, "-frames:v", "1", out]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"ffmpeg executable not available: {ffmpeg!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[-400:] or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg failed to extract a frame from {path!r}: {detail}")
    return out


def contact_sheet(path: str, out: str, n: int = 12, cols: int = 4, ffmpeg: str = "ffmpeg") -> str:
    """Tile ``n`` evenly spaced frames of ``path`` into a ``cols``-wide grid at ``out``.

    Frames are extracted to a temporary directory, then pasted left to right,
    top to bottom, with ``ceil(n / cols)`` rows; every tile takes the size of
    the first frame. Returns ``out``.

    Raises:
        ValueError: when ``n`` or ``cols`` is not positive.
        RuntimeError: when the clip has no duration to sample.
    """
    from PIL import Image

    if n <= 0 or cols <= 0:
        raise ValueError(f"n and cols must be positive, got n={n}, cols={cols}")
    times = strip_times(probe(path).duration_s, n)
    if not times:
        raise RuntimeError(f"nothing to sample in {path!r}: duration is zero")
    tiles: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="vicp-strip-") as tmp:
        for i, at_s in enumerate(times):
            frame = str(Path(tmp) / f"frame_{i:03d}.png")
            extract_frame(path, at_s, frame, ffmpeg)
            with Image.open(frame) as img:
                tiles.append(img.convert("RGB"))
    tile_w, tile_h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (0, 0, 0))
    for i, tile in enumerate(tiles):
        sheet.paste(tile.resize((tile_w, tile_h)), ((i % cols) * tile_w, (i // cols) * tile_h))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def _last_number(pattern: str, text: str) -> float:
    """Last finite number matched by ``pattern`` in ``text``; 0.0 when none or ``±inf``."""
    found = re.findall(pattern, text)
    if not found:
        return 0.0
    try:
        value = float(found[-1])
    except ValueError:
        return 0.0
    return value if math.isfinite(value) else 0.0


def audio_analyze(path: str, ffmpeg: str = "ffmpeg") -> dict[str, float]:
    """Measure integrated LUFS, true peak and loudness range with ffmpeg's ebur128.

    Returns ``integrated_lufs``, ``true_peak_dbtp`` and ``lra``; each is 0.0
    when ffmpeg prints no matching summary line (digital silence reports
    ``-inf``). Raises :class:`RuntimeError` when ffmpeg is missing or cannot
    read the file.
    """
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"ffmpeg executable not available: {ffmpeg!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[-400:] or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg ebur128 failed on {path!r}: {detail}")
    log = proc.stderr or ""
    return {name: _last_number(pattern, log) for name, pattern in _AUDIO_PATTERNS.items()}
