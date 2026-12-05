"""Render a timeline to an MP4: parallel segments, stream-copy concat, audio mix, loudness-normalised mux.

Frames are a pure function of the frame index, so the frame range splits into contiguous segments rendered by
separate processes (true parallelism, no GIL) and joined without re-encoding. Workers are plain
``python -m vicp.media.render`` subprocesses rather than multiprocessing children: they never re-import the
host program's ``__main__``, a crash surfaces with its traceback instead of hanging a pool, and cancelling a job
terminates them at once. Each segment is encoded through MoviePy's ffmpeg writer with the encoder chosen at
start-up (a GPU encoder when one really works, else x264).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from moviepy.video.io import ffmpeg_writer

from ..schemas import Timeline
from . import audio, ffmpeg
from .compositor import Compositor

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class RenderSpec:
    """Everything a worker needs, as plain data."""

    timeline_json: str
    assets: dict[str, str]  # asset ref -> file path, resolved by the caller
    ffmpeg: str
    ffprobe: str
    encoder: str
    crf: int
    preset: str
    workers: int
    work_dir: str
    loudness_lufs: float = -14.0  # used when the timeline does not set its own target
    start_f: int = 0
    end_f: int | None = None


def _resolver(assets: dict[str, str]) -> Callable[[str], Path]:
    return lambda ref: Path(assets[ref])


def render_segment(spec: RenderSpec, a: int, b: int, out: Path, threads: int, progress: Path | None = None) -> None:
    """Encode frames [a, b) to ``out``; the number of frames done is written to ``progress`` as it goes."""
    tl = Timeline.model_validate_json(spec.timeline_json)
    ffmpeg_writer.FFMPEG_BINARY = spec.ffmpeg  # moviepy reads its binary from a module global
    comp = Compositor(tl, _resolver(spec.assets), spec.ffmpeg)
    params = [
        *ffmpeg.encoder_args(spec.encoder, spec.crf, spec.preset),
        "-g",
        str(tl.fps * 2),
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]
    writer = ffmpeg_writer.FFMPEG_VideoWriter(
        str(out),
        (tl.width, tl.height),
        tl.fps,
        codec=spec.encoder,
        preset=spec.preset,
        threads=threads,
        ffmpeg_params=params,
        pixel_format="yuv420p",
    )
    try:
        for f in range(a, b):
            writer.write_frame(comp.frame(f))
            if progress is not None and ((f - a) % 5 == 4 or f == b - 1):
                progress.write_text(str(f - a + 1))
    finally:
        writer.close()
        comp.close()


def split(start: int, end: int, parts: int, min_len: int) -> list[tuple[int, int]]:
    """Contiguous ranges covering [start, end), at most ``parts`` of them, none shorter than ``min_len``."""
    n = max(1, min(parts, (end - start) // max(min_len, 1)))
    edges = [start + round(i * (end - start) / n) for i in range(n + 1)]
    return list(itertools.pairwise(edges))


def _done(path: Path) -> int:
    try:
        return int(path.read_text() or 0)
    except (FileNotFoundError, ValueError):
        return 0


def render_video(spec: RenderSpec, start: int, end: int, work: Path, progress: Progress) -> tuple[Path, int]:
    """Render frames [start, end) in parallel workers and join them; returns the silent video and segment count."""
    spec_file = work / "spec.json"
    spec_file.write_text(json.dumps(dataclasses.asdict(spec)), encoding="utf-8")
    segments = split(start, end, spec.workers, min_len=Timeline.model_validate_json(spec.timeline_json).fps)
    threads = max(1, (os.cpu_count() or 2) // len(segments))
    parts = [work / f"seg{i:03d}.mp4" for i in range(len(segments))]
    counters = [p.with_suffix(".progress") for p in parts]
    logs = [p.with_suffix(".log") for p in parts]
    procs = []
    for (a, b), part, counter, log in zip(segments, parts, counters, logs, strict=True):
        with log.open("wb") as err:
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "vicp.media.render",
                        str(spec_file),
                        str(a),
                        str(b),
                        str(part),
                        str(threads),
                        str(counter),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=err,
                )
            )
    total = end - start
    try:
        while any(p.poll() is None for p in procs):
            done = sum(_done(c) for c in counters)
            progress(0.9 * done / total, f"frame {done}/{total}")  # raises when the job is cancelled
            time.sleep(0.2)
    finally:
        for p in procs:
            p.terminate()
            p.wait()
    failed = [
        log.read_text(encoding="utf-8", errors="replace") or f"exit code {p.returncode}"
        for p, log in zip(procs, logs, strict=True)
        if p.returncode
    ]
    if failed:
        raise RuntimeError(f"render worker failed:\n{failed[0][-1500:]}")
    video = work / "video.mp4"
    ffmpeg.concat(spec.ffmpeg, parts, video)
    return video, len(segments)


def render(spec: RenderSpec, out: Path, progress: Progress) -> dict[str, Any]:
    tl = Timeline.model_validate_json(spec.timeline_json)
    start, end = spec.start_f, min(spec.end_f or tl.duration_f, tl.duration_f)
    if end <= start:
        raise ValueError("empty frame range")
    work = Path(spec.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    video, segments = render_video(spec, start, end, work, progress)
    render_s = time.monotonic() - began
    progress(0.9, "mixing audio")
    total, duration = end - start, (end - start) / tl.fps
    full = audio.mix(tl.model_copy(update={"duration_f": end}), _resolver(spec.assets), spec.ffmpeg, spec.ffprobe)
    wav = work / "mix.wav"
    ffmpeg.write_wav(spec.ffmpeg, wav, full[round(start / tl.fps * audio.SR) :])
    progress(0.95, "loudness and mux")
    target = spec.loudness_lufs if tl.loudness_lufs is None else tl.loudness_lufs
    ffmpeg.mux(spec.ffmpeg, video, wav, out, duration, target)
    return {
        "frames": total,
        "duration_s": round(duration, 3),
        "fps": tl.fps,
        "size": [tl.width, tl.height],
        "segments": segments,
        "encoder": spec.encoder,
        "render_s": round(render_s, 2),
        "frames_per_s": round(total / render_s, 1),
        "realtime_x": round(duration / render_s, 2),
    }


def main(argv: list[str]) -> None:
    spec_file, a, b, out, threads, counter = argv
    spec = RenderSpec(**json.loads(Path(spec_file).read_text(encoding="utf-8")))
    render_segment(spec, int(a), int(b), Path(out), int(threads), Path(counter))


if __name__ == "__main__":
    main(sys.argv[1:])
