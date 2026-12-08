"""Thin, typed wrappers over the ffmpeg and ffprobe command-line tools."""

from __future__ import annotations

import functools
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..cache import cached

# Tried in this order for encoder="auto". A listed encoder may still be unusable (no GPU, no driver), so each
# candidate is proven with a real encode before it is chosen.
HW_ENCODERS = ("h264_nvenc", "h264_qsv", "h264_videotoolbox")
SR = 48_000


class FFmpegError(RuntimeError):
    pass


def run(
    args: list[str], stdin: bytes | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(args, input=stdin, capture_output=True, timeout=timeout, check=False)
    if proc.returncode:
        tail = proc.stderr.decode(errors="replace")[-800:]
        raise FFmpegError(f"{Path(args[0]).name} failed ({proc.returncode}): {tail}")
    return proc


def _run_probe(ffprobe: str, resolved: str) -> dict[str, Any]:
    """One uncached ffprobe run (uncacheable paths and the cached helper share it)."""
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", resolved],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode:
        raise FFmpegError(f"ffprobe could not read {Path(resolved).name}: {out.stderr.strip()[-400:]}")
    data: dict[str, Any] = json.loads(out.stdout)
    return data


@cached(namespace="ffmpeg")
def _probe_cached(ffprobe: str, resolved: str, size: int, mtime_ns: int) -> dict[str, Any]:  # noqa: ARG001
    """ffprobe JSON for a file, keyed by content identity (binary, path, size, mtime).

    Mixes, QC and previews probe the same assets repeatedly; each call used to spawn
    an ffprobe process. Blobs are immutable and test fixtures are stable within a run,
    so caching by size+mtime is safe: an edit changes the key and re-probes.
    Failures raise and are never cached. ``size``/``mtime_ns`` only join the key;
    the probe itself reads ``resolved``.
    """
    return _run_probe(ffprobe, resolved)


def probe(ffprobe: str, path: Path) -> dict[str, Any]:
    """ffprobe JSON for a file, memoized by content identity; unstatable paths run uncached."""
    try:
        stat = path.stat()
    except OSError:
        stat = None
    if stat is None:
        return _run_probe(ffprobe, str(path))
    return _probe_cached(ffprobe, str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def has_audio(ffprobe: str, path: Path) -> bool:
    return any(s.get("codec_type") == "audio" for s in probe(ffprobe, path).get("streams", []))


def encoder_args(encoder: str, crf: int, preset: str) -> list[str]:
    """Quality arguments per encoder, mapped from one CRF-like number."""
    match encoder:
        case "h264_nvenc":
            return ["-preset", "p5", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        case "h264_qsv":
            return ["-global_quality", str(crf)]
        case "h264_videotoolbox":
            return ["-q:v", str(max(1, min(100, 100 - 2 * crf)))]
        case _:
            return ["-preset", preset, "-crf", str(crf)]


@functools.cache
def encoder_works(ffmpeg: str, encoder: str) -> bool:
    try:
        run(
            [
                ffmpeg,
                "-hide_banner",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=256x144:rate=30",
                "-frames:v",
                "8",
                "-c:v",
                encoder,
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            timeout=60,
        )
    except (FFmpegError, subprocess.TimeoutExpired):
        return False
    return True


def pick_encoder(ffmpeg: str, preference: str) -> str:
    if preference != "auto":
        return preference
    return next((e for e in HW_ENCODERS if encoder_works(ffmpeg, e)), "libx264")


def concat(ffmpeg: str, parts: list[Path], out: Path) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
    run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out)])


def decode_audio(
    ffmpeg: str, path: Path, sr: int = SR, channels: int = 2, start_s: float = 0.0, duration_s: float | None = None
) -> NDArray[np.float32]:
    """Decode any audio (or a video's sound track) to float32 samples shaped (n, channels)."""
    args = [ffmpeg, "-v", "error", "-ss", f"{start_s:.6f}", "-i", str(path)]
    if duration_s is not None:
        args += ["-t", f"{duration_s:.6f}"]
    raw = run([*args, "-vn", "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"]).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def write_wav(ffmpeg: str, path: Path, samples: NDArray[np.float32], sr: int = SR) -> None:
    run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            str(samples.shape[1]),
            "-i",
            "-",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        stdin=np.ascontiguousarray(samples, np.float32).tobytes(),
    )


def measure_loudness(ffmpeg: str, wav: Path, target: float) -> dict[str, str] | None:
    """First loudnorm pass. None for digital silence, which has no loudness to normalise."""
    out = run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(wav),
            "-af",
            f"loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ]
    )
    log = out.stderr.decode(errors="replace")
    stats: dict[str, str] = json.loads(re.findall(r"\{[^{}]+\}", log)[-1])
    return None if "inf" in stats["input_i"] else stats


def mux(
    ffmpeg: str, video: Path, wav: Path, out: Path, duration_s: float, target_lufs: float, normalize: bool = True
) -> None:
    """Join picture and sound: second loudnorm pass, AAC at 48 kHz, cut to the exact video length, faststart.

    ``normalize`` False skips the loudness pass, keeping the mixed levels as they are (draft previews).
    """
    m = measure_loudness(ffmpeg, wav, target_lufs) if normalize else None
    af = (
        [
            f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
            f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:"
            "linear=true"
        ]
        if m
        else []
    )
    run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(video),
            "-i",
            str(wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            *(["-af", ",".join(af)] if af else []),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(SR),
            "-t",
            f"{duration_s:.6f}",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )


def frame_png(ffmpeg: str, video: Path, t: float, width: int | None = None) -> bytes:
    scale = ["-vf", f"scale={width}:-2"] if width else []
    png = run(
        [
            ffmpeg,
            "-v",
            "error",
            "-ss",
            f"{t:.4f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            *scale,
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-",
        ]
    ).stdout
    if not png:
        raise FFmpegError(f"no frame at {t:.3f} s in {video.name} (past the last frame?)")
    return png
