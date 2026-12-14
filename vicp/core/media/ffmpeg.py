"""Thin, typed wrappers over the ffmpeg and ffprobe command-line tools."""

from __future__ import annotations

import functools
import json
import re
import subprocess
from collections.abc import Iterator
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


def display_size(stream: dict[str, Any]) -> tuple[int, int]:
    """Coded width/height with the display-matrix rotation applied.

    Phone videos are often stored landscape with a 90/270 rotation tag; ffmpeg
    autorotates on decode, so any planning (crop, reframe) must use the display
    size. Both the modern ``side_data_list`` rotation and the legacy
    ``tags.rotate`` are honoured.
    """
    width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
    rotation = 0
    for side_data in stream.get("side_data_list") or []:
        if isinstance(side_data, dict) and side_data.get("rotation") is not None:
            rotation = _rotation(side_data["rotation"])
    tags = stream.get("tags")
    if not rotation and isinstance(tags, dict) and tags.get("rotate") is not None:
        # The legacy tag is only a fallback: the display matrix is authoritative.
        rotation = _rotation(tags["rotate"])
    if rotation % 180 == 90:  # only quarter turns swap the axes
        width, height = height, width
    return width, height


def _rotation(raw: object) -> int:
    """Whole degrees from ffprobe's rotation value; unreadable values count as none."""
    try:
        return round(float(str(raw)))
    except ValueError:
        return 0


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


def mux(ffmpeg: str, video: Path, wav: Path, out: Path, duration_s: float, target_lufs: float) -> None:
    """Join picture and sound: second loudnorm pass, AAC at 48 kHz, cut to the exact video length, faststart."""
    m = measure_loudness(ffmpeg, wav, target_lufs)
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


def _fps_from_rate(rate: str) -> float:
    """Parse an ffprobe frame-rate rational like ``30/1``; 0.0 when unusable."""
    try:
        numerator, denominator = rate.split("/", 1)
        return int(numerator) / max(1, int(denominator))
    except (ValueError, ZeroDivisionError):
        return 0.0


class VideoFrameReader:
    """Random-access RGB frame reader over an ffmpeg rawvideo pipe.

    Sequential playback streams without restarting the process; backward or
    far jumps restart it with an accurate input seek. This replaces the old
    MoviePy VideoFileClip dependency (which capped Pillow < 12).
    """

    def __init__(self, ffmpeg: str, ffprobe: str, path: Path) -> None:
        self._ffmpeg = ffmpeg
        info = probe(ffprobe, path)
        video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        if video is None:
            raise FFmpegError(f"no video stream in {path.name}")
        self.width = int(video["width"])
        self.height = int(video["height"])
        self.fps = _fps_from_rate(str(video.get("avg_frame_rate") or video.get("r_frame_rate") or ""))
        fmt_duration = (info.get("format") or {}).get("duration")
        self.duration = float(fmt_duration) if fmt_duration is not None else float(video.get("duration", 0) or 0)
        self._path = path
        self._proc: subprocess.Popen[bytes] | None = None
        self._next_index = 0
        self._last: NDArray[np.uint8] | None = None

    def _open(self, start_index: int) -> None:
        self.close()
        # _last intentionally survives restarts: a seek past EOF freezes on it.
        # -threads 1: threaded rawvideo encoder init fails under the sandbox
        # worker's RLIMIT_AS (moviepy's reader also decoded single-threaded).
        args = [self._ffmpeg, "-v", "error", "-threads", "1"]
        if start_index > 0 and self.fps > 0:
            args += ["-ss", f"{start_index / self.fps:.6f}"]
        args += ["-i", str(self._path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self._proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        self._next_index = start_index

    def _read_frame(self) -> NDArray[np.uint8] | None:
        assert self._proc is not None
        assert self._proc.stdout is not None
        raw = self._proc.stdout.read(self.width * self.height * 3)
        if len(raw) < self.width * self.height * 3:
            return None
        self._next_index += 1
        frame = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3).copy()
        self._last = frame
        return frame

    def frame_at(self, t: float) -> NDArray[np.uint8]:
        """Frame shown at source time ``t`` seconds (floor to the frame grid)."""
        if self.fps <= 0:
            raise FFmpegError(f"unknown frame rate for {self._path.name}")
        index = max(0, int(t * self.fps))
        if self._proc is None or index < self._next_index or index - self._next_index > 120:
            self._open(index)
        while self._next_index < index and self._read_frame() is not None:
            pass
        frame = self._read_frame()
        if frame is not None:
            return frame
        if self._last is not None:  # past the last frame: freeze-frame clamp
            return self._last
        raise FFmpegError(f"no frame at {t:.3f} s in {self._path.name}")

    def iter_frames(self) -> Iterator[NDArray[np.uint8]]:
        """Yield every frame from the start, sequentially (single pipe)."""
        if self._proc is None:
            self._open(0)
        while (frame := self._read_frame()) is not None:
            yield frame

    def close(self) -> None:
        if self._proc is not None:
            assert self._proc.stdout is not None
            self._proc.stdout.close()
            self._proc.terminate()
            self._proc.wait()
            self._proc = None

    def __enter__(self) -> VideoFrameReader:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class RawVideoWriter:
    """Encode raw RGB frames piped to ffmpeg stdin (replaces MoviePy's writer)."""

    def __init__(
        self,
        ffmpeg: str,
        out: Path,
        size: tuple[int, int],
        fps: int,
        encoder: str,
        crf: int,
        preset: str,
        threads: int = 0,
        extra_args: list[str] | None = None,
    ) -> None:
        args = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{size[0]}x{size[1]}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            encoder,
            *encoder_args(encoder, crf, preset),
        ]
        if threads > 0:
            args += ["-threads", str(threads)]
        args += [*(extra_args or []), "-pix_fmt", "yuv420p", str(out)]
        self._proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._closed = False

    def write_frame(self, frame: NDArray[np.uint8]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame[..., :3], np.uint8).tobytes())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
        returncode = self._proc.wait()
        if returncode:
            raise FFmpegError(f"ffmpeg encode failed ({returncode}): {stderr[-800:]}")

    def __enter__(self) -> RawVideoWriter:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def guard_output(sources: list[Path], dest: Path, overwrite: bool = False) -> None:
    """Refuse to clobber an input or an existing output (ffmpeg-skill safety rule).

    Every file-producing operation in ffmpeg_tools/picture_ops/audio_tools
    runs this first: ``dest`` resolving to any source is always refused, and
    an existing ``dest`` needs explicit ``overwrite=True`` consent.
    """
    resolved_dest = dest.resolve()
    if any(resolved_dest == source.resolve() for source in sources):
        raise ValueError(f"refusing to overwrite input file: {dest}")
    if dest.exists() and not overwrite:
        raise ValueError(f"output already exists (pass overwrite=True to replace): {dest}")


def probe_summary(ffprobe: str, path: Path) -> dict[str, Any]:
    """Compact probe of a written file for tool results (duration/size/fps/streams)."""
    info = probe(ffprobe, path)
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    summary: dict[str, Any] = {
        "duration_s": round(float((info.get("format") or {}).get("duration", 0) or 0), 3),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "streams": [
            {"index": s.get("index"), "kind": s.get("codec_type"), "codec": s.get("codec_name")}
            for s in info.get("streams", [])
        ],
    }
    if video is not None:
        summary["width"] = video.get("width")
        summary["height"] = video.get("height")
        summary["fps"] = round(_fps_from_rate(str(video.get("avg_frame_rate") or "")), 3) or None
    return summary


_FILTER_LINE_RE = re.compile(r"^\s\S{3}\s+([A-Za-z0-9_]+)\s+")


@functools.cache
def _filter_names(ffmpeg: str) -> frozenset[str]:
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True, check=False)
    except OSError:
        return frozenset()
    if out.returncode:
        return frozenset()
    # Filter lines start with a 3-char flags field; legend lines ("T.. = ...")
    # do not match because their second field is punctuation, not a name.
    return frozenset(match.group(1) for line in out.stdout.splitlines() if (match := _FILTER_LINE_RE.match(line)))


def has_filter(ffmpeg: str, name: str) -> bool:
    """True when this ffmpeg build provides a named filter (capability probe)."""
    return name in _filter_names(ffmpeg)


@functools.cache
def _encoder_names(ffmpeg: str) -> frozenset[str]:
    """Video/audio encoders listed by ``ffmpeg -encoders`` (listing only)."""
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    except OSError:
        return frozenset()
    if out.returncode:
        return frozenset()
    names = set()
    for line in out.stdout.splitlines():
        parts = line.split()
        # Encoder lines start with a capability field like "V.....", "A....D";
        # legend lines ("V..... = Video") have "=" as the second field.
        if len(parts) >= 2 and parts[0][:1] in {"V", "A"} and parts[1] != "=":
            names.add(parts[1])
    return frozenset(names)


def has_encoder(ffmpeg: str, name: str) -> bool:
    """True when this ffmpeg build lists a named encoder (a GPU one may still refuse a job)."""
    return name in _encoder_names(ffmpeg)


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
