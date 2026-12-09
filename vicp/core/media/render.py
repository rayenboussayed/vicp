"""Render a timeline to an MP4: parallel segments, stream-copy concat, audio mix, loudness-normalised mux.

Frames are a pure function of the frame index, so the frame range splits into contiguous segments rendered by
separate processes (true parallelism, no GIL) and joined without re-encoding. Workers are plain
``python -m vicp.media.render`` subprocesses rather than multiprocessing children: they never re-import the
host program's ``__main__``, a crash surfaces with its traceback instead of hanging a pool, and cancelling a job
terminates them at once. Each segment is encoded through MoviePy's ffmpeg writer with the encoder chosen at
start-up (a GPU encoder when one really works, else x264).

Each output frame can also be accumulated from several sub-frame samples (motion blur) and rendered at a
multiple of the output size before a LANCZOS downscale (supersampling); both are off by default, so the plain
path is unchanged. A range render can resume: finished segment files from an interrupted run of the same range
are reused instead of rendered again.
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
from typing import Any, NamedTuple

import numpy as np
from moviepy.video.io import ffmpeg_writer
from numpy.typing import NDArray
from PIL import Image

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
    motion_blur_samples: int = 1  # sub-frame samples averaged per output frame; 1 = off
    supersample: int = 1  # render scale before the LANCZOS downscale; 1 = off
    resume: bool = False  # reuse finished segment files of an interrupted render of the same range
    draft: bool = False  # half resolution, ultrafast x264 preset, crf 28, no loudness pass - for quick previews only

    def __post_init__(self) -> None:
        if self.motion_blur_samples < 1:
            raise ValueError("motion_blur_samples must be >= 1")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")


def _halve(n: int) -> int:
    """Half of ``n``, rounded down to an even number and never below 2 (yuv420p needs even sizes)."""
    return max(2, (n // 2) - (n // 2) % 2)


def effective_spec(spec: RenderSpec) -> RenderSpec:
    """The spec as it will actually render: a draft is half size at crf 28 with the ultrafast preset.

    Draft mode only trades quality for speed, for quick previews; the default spec is returned unchanged,
    so a normal render keeps its exact output.
    """
    if not spec.draft:
        return spec
    tl = Timeline.model_validate_json(spec.timeline_json)
    small = tl.model_copy(update={"width": _halve(tl.width), "height": _halve(tl.height)})
    return dataclasses.replace(spec, timeline_json=small.model_dump_json(), preset="ultrafast", crf=28)


def _resolver(assets: dict[str, str]) -> Callable[[str], Path]:
    return lambda ref: Path(assets[ref])


def _scaled(tl: Timeline, supersample: int) -> Timeline:
    """The timeline at ``supersample`` times the pixel size; fraction-based layout keeps its shape."""
    if supersample == 1:
        return tl
    return tl.model_copy(update={"width": tl.width * supersample, "height": tl.height * supersample})


def render_frame(comp: Compositor, f: int, samples: int = 1) -> NDArray[np.uint8]:
    """Frame ``f`` as the mean of ``samples`` sub-frame shutter positions (1 = the plain frame).

    Sample ``i`` sits at ``t + i / samples`` of a frame. The compositor is frame-discrete, so each sample is
    the linear blend of the two whole frames around it - every sample lies in ``[f, f + 1)`` - and the mean is
    accumulated in float before rounding back to uint8. ``samples=1`` returns the frame untouched, which keeps
    the default output byte-identical.
    """
    if samples == 1:
        return comp.frame(f)
    first = comp.frame(f).astype(np.float32)
    second = comp.frame(f + 1).astype(np.float32)  # every sub-frame sample lies in [f, f + 1)
    acc = np.zeros_like(first)
    for i in range(samples):
        frac = i / samples
        acc += (1 - frac) * first + frac * second
    return np.round(acc / samples).astype(np.uint8)


def _downscale(frame: NDArray[np.uint8], width: int, height: int) -> NDArray[np.uint8]:
    """LANCZOS-resize a supersampled frame back to the output size."""
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS))


def render_segment(spec: RenderSpec, a: int, b: int, out: Path, threads: int, progress: Path | None = None) -> None:
    """Encode frames [a, b) to ``out``; the number of frames done is written to ``progress`` as it goes.

    Frames are optionally accumulated from sub-frame samples and rendered supersampled (see
    :class:`RenderSpec`); with both options at 1 the compositor's frame is encoded unchanged.
    """
    tl = Timeline.model_validate_json(spec.timeline_json)
    ffmpeg_writer.FFMPEG_BINARY = spec.ffmpeg  # moviepy reads its binary from a module global
    comp = Compositor(_scaled(tl, spec.supersample), _resolver(spec.assets), spec.ffmpeg)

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
            frame = render_frame(comp, f, spec.motion_blur_samples)
            if spec.supersample > 1:
                frame = _downscale(frame, tl.width, tl.height)
            writer.write_frame(frame)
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


class _Segment(NamedTuple):
    """One contiguous frame range of a render, with the files its worker reads and writes."""

    a: int
    b: int
    part: Path
    counter: Path
    log: Path

    @property
    def frames(self) -> int:
        return self.b - self.a


def _complete(seg: _Segment, fps: int, ffprobe: str) -> bool:
    """True when the segment file is finished: non-empty and holding exactly its frame count."""
    if not seg.part.exists() or seg.part.stat().st_size == 0:
        return False
    try:
        stream = ffmpeg.probe(ffprobe, seg.part)["streams"][0]
    except (ffmpeg.FFmpegError, KeyError, IndexError):
        return False
    if (count := stream.get("nb_frames")) not in (None, "N/A"):
        return int(count) == seg.frames
    return float(stream.get("duration", 0.0)) * fps >= seg.frames - 0.5


def _spawn_segment(spec_file: Path, seg: _Segment, threads: int) -> subprocess.Popen[bytes]:
    """Start the worker for one segment; its stderr goes to the segment log."""
    with seg.log.open("wb") as err:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vicp.media.render",
                str(spec_file),
                str(seg.a),
                str(seg.b),
                str(seg.part),
                str(threads),
                str(seg.counter),
            ],
            stdout=subprocess.DEVNULL,
            stderr=err,
        )


def render_video(spec: RenderSpec, start: int, end: int, work: Path, progress: Progress) -> tuple[Path, int]:
    """Render frames [start, end) in parallel workers and join them; returns the silent video and segment count.

    With ``spec.resume`` a segment whose file already exists complete is reused, so an interrupted
    render of the same range only renders the missing segments.
    """
    spec_file = work / "spec.json"
    spec_file.write_text(json.dumps(dataclasses.asdict(spec)), encoding="utf-8")
    tl = Timeline.model_validate_json(spec.timeline_json)
    segments = split(start, end, spec.workers, min_len=tl.fps)
    parts = [work / f"seg{i:03d}.mp4" for i in range(len(segments))]
    planned = [
        _Segment(a, b, part, part.with_suffix(".progress"), part.with_suffix(".log"))
        for (a, b), part in zip(segments, parts, strict=True)
    ]
    jobs = [seg for seg in planned if not (spec.resume and _complete(seg, tl.fps, spec.ffprobe))]
    threads = max(1, (os.cpu_count() or 2) // max(1, len(jobs)))
    procs = [_spawn_segment(spec_file, seg, threads) for seg in jobs]
    total = end - start
    reused = total - sum(seg.frames for seg in jobs)
    try:
        while any(p.poll() is None for p in procs):
            done = reused + sum(_done(seg.counter) for seg in jobs)
            progress(0.9 * done / total, f"frame {done}/{total}")  # raises when the job is cancelled
            time.sleep(0.2)
    finally:
        for p in procs:
            p.terminate()
            p.wait()
    failed = [
        seg.log.read_text(encoding="utf-8", errors="replace") or f"exit code {p.returncode}"
        for p, seg in zip(procs, jobs, strict=True)
        if p.returncode
    ]
    if failed:
        raise RuntimeError(f"render worker failed:\n{failed[0][-1500:]}")
    video = work / "video.mp4"
    ffmpeg.concat(spec.ffmpeg, parts, video)
    return video, len(segments)


def _grade_output(ungraded: Path, lut_path: str, out: Path) -> None:
    """Apply the timeline's LUT to an encoded video; a failure raises instead of shipping it ungraded."""
    from ..color_grade import apply_lut

    result = apply_lut(ungraded, lut_path, out)
    if not result.get("ok"):
        out.unlink(missing_ok=True)  # never leave a half-written file where a finished video is expected
        detail = result.get("error") or str(result.get("stderr") or "").strip()[-500:] or "unknown ffmpeg error"
        raise RuntimeError(f"grade failed for LUT {lut_path!r}: {detail}")


def render(spec: RenderSpec, out: Path, progress: Progress) -> dict[str, Any]:
    spec = effective_spec(spec)  # a draft renders half size at the fastest settings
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
    grade = tl.grade
    if grade is None:
        ffmpeg.mux(spec.ffmpeg, video, wav, out, duration, target, normalize=not spec.draft)
    else:
        # Encode first, then grade the encoded picture with the LUT stored on the timeline.
        ungraded = work / "ungraded.mp4"
        ffmpeg.mux(spec.ffmpeg, video, wav, ungraded, duration, target, normalize=not spec.draft)
        progress(0.97, "applying grade")
        _grade_output(ungraded, grade, out)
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
        "graded": grade is not None,
    }


def main(argv: list[str]) -> None:
    spec_file, a, b, out, threads, counter = argv
    spec = RenderSpec(**json.loads(Path(spec_file).read_text(encoding="utf-8")))
    render_segment(spec, int(a), int(b), Path(out), int(threads), Path(counter))


if __name__ == "__main__":
    main(sys.argv[1:])
