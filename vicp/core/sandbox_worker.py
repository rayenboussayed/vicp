"""Child process that runs one custom function. Started by :func:`vicp.sandbox.execute`; reads a JSON job on
stdin and prints one JSON line. The trusted code here does all file I/O; the user's ``run`` only ever sees
arrays, numbers and dicts, under restricted builtins and resource limits set before it is compiled.
"""

from __future__ import annotations

import builtins
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vicp.core.sandbox import ALLOWED_IMPORTS

SAFE_BUILTINS = (
    "abs",
    "all",
    "any",
    "bool",
    "bytes",
    "chr",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "hash",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "type",
    "zip",
    "ArithmeticError",
    "AssertionError",
    "Exception",
    "IndexError",
    "KeyError",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
    "StopIteration",
    "True",
    "False",
    "None",
)


def limit_resources(memory_mb: int, cpu_s: int) -> bool:
    """Cap memory, CPU time and file size. False where rlimits do not exist (Windows: the timeout still applies)."""
    try:
        import resource
    except ImportError:
        return False
    resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 << 30, 4 << 30))
    return True


def guarded_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level or name not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed")
    return importlib.__import__(name, globals_, locals_, fromlist, level)


def load(source: str) -> Any:
    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS} | {"__import__": guarded_import}
    scope: dict[str, Any] = {"__builtins__": safe, "__name__": "custom"}
    exec(compile(source, "<custom>", "exec"), scope)  # noqa: S102 - the point of this module; see vicp.sandbox
    return scope["run"]


def _as_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    arr = np.asarray(value)
    if arr.dtype != np.uint8 or arr.ndim not in (2, 3):
        raise TypeError("an image must be a PIL image or a uint8 array shaped HxW, HxWx3 or HxWx4")
    return Image.fromarray(arr)


def run_job(job: dict[str, Any]) -> Any:
    run = load(job["source"])
    params, kind = job["params"], job["kind"]
    if kind == "data":
        return run(params)
    out = Path(job["output"])
    if kind == "image":
        img = _as_image(run(params))
        img.save(out)
        return {"width": img.width, "height": img.height}
    if kind == "audio":
        from vicp.core.media import ffmpeg

        x = ffmpeg.decode_audio(job["ffmpeg"], Path(job["input"]))
        y = np.asarray(run(x, ffmpeg.SR, params), np.float32)
        y = y[:, None] if y.ndim == 1 else y
        ffmpeg.write_wav(job["ffmpeg"], out, np.clip(y, -1, 1))
        return {"seconds": round(len(y) / ffmpeg.SR, 3), "channels": y.shape[1]}
    return run_frames(run, params, Path(job["input"]), out, job["ffmpeg"])


def run_frames(run: Any, params: dict[str, Any], src: Path, out: Path, ffmpeg_bin: str) -> dict[str, Any]:
    if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"):
        frame = np.array(Image.open(src).convert("RGBA"))  # a writable copy: functions may edit in place
        _as_image(_checked(run(frame, 0.0, params), frame.shape)).save(out)
        return {"frames": 1}
    from moviepy import VideoFileClip
    from moviepy.video.io import ffmpeg_writer

    ffmpeg_writer.FFMPEG_BINARY = ffmpeg_bin
    with VideoFileClip(str(src), audio=False) as clip:
        size, n = clip.size, 0
        writer = ffmpeg_writer.FFMPEG_VideoWriter(
            str(out),
            size,
            clip.fps,
            codec="libx264",
            preset="veryfast",
            ffmpeg_params=["-crf", "18"],
            pixel_format="yuv420p",
        )
        try:
            for i, frame in enumerate(clip.iter_frames()):
                result = _checked(run(np.array(frame), i / clip.fps, params), frame.shape)
                writer.write_frame(result[..., :3])
                n += 1
        finally:
            writer.close()
    return {"frames": n, "fps": clip.fps}


def _checked(value: Any, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    arr = np.asarray(value)
    if arr.dtype != np.uint8 or arr.shape[:2] != shape[:2] or arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise TypeError(f"run must return a uint8 array shaped {shape[0]}x{shape[1]}x3|4, got {arr.dtype} {arr.shape}")
    return arr


def main() -> None:
    job = json.load(sys.stdin)
    limit_resources(job["memory_mb"], job["cpu_s"])
    out = json.dumps(run_job(job))
    # M2: a data-kind function can `return "x" * 10**9`; the parent buffers the
    # whole line, so cap the child print instead of OOMing the server.
    if len(out.encode()) > 16 * 1024 * 1024:
        raise MemoryError("custom function returned more than 16 MiB")
    print(out)


if __name__ == "__main__":
    main()
