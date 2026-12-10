"""Child process that runs one custom function. Started by :func:`vicp.sandbox.execute`; reads a JSON job on
stdin and prints one JSON line. The trusted code here does all file I/O; the user's ``run`` only ever sees
arrays, numbers and dicts, under restricted builtins and resource limits set before it is compiled.
"""

from __future__ import annotations

import builtins
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vicp.core.sandbox import ALLOWED_IMPORTS, DENIED_ATTRS, DENIED_NAMES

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


class _ModuleProxy(types.ModuleType):
    """Mediated view of an imported module handed to custom functions.

    Attribute access delegates to the real module (so lazy package
    ``__getattr__`` hooks such as scipy's run in trusted code), except:

    * names in ``DENIED_ATTRS`` are refused, and
    * submodule attributes are refused unless ``"parent.attr"`` is itself in
      ``ALLOWED_IMPORTS`` - this closes assignment walks like
      ``s = scipy; io = s.io`` reaching ``scipy.io.wavfile`` file I/O, which
      no static check can see once the import name is bound.
    """

    def __init__(self, real: types.ModuleType) -> None:
        super().__init__(real.__name__)
        self.__dict__["_real"] = real

    def __getattr__(self, item: str) -> Any:
        if item in DENIED_ATTRS:
            raise AttributeError(item)
        real = self.__dict__["_real"]
        value = getattr(real, item)
        if isinstance(value, types.ModuleType) and f"{real.__name__}.{item}" not in ALLOWED_IMPORTS:
            raise AttributeError(item)
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        setattr(self.__dict__["_real"], key, value)

    def __repr__(self) -> str:
        return repr(self.__dict__["_real"])


_PROXIES: dict[int, _ModuleProxy] = {}


def _mediate(real: types.ModuleType) -> _ModuleProxy:
    """Wrap a real module in its (cached) proxy, preserving module identity."""
    proxy = _PROXIES.get(id(real))
    if proxy is None:
        proxy = _PROXIES[id(real)] = _ModuleProxy(real)
    return proxy


def guarded_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level or name not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed")
    # Defense in depth behind validate(): a from-import binds each fromlist
    # name directly, so deny traversal/file primitives and dunder names here too.
    for imported in fromlist or ():
        if (
            not isinstance(imported, str)
            or imported == "*"
            or imported.startswith("_")
            or "__" in imported
            or imported in DENIED_NAMES
            or imported in DENIED_ATTRS
        ):
            raise ImportError(f"import of {imported!r} is not allowed")
    real = importlib.__import__(name, globals_, locals_, fromlist, level)
    # A from-import may smuggle a submodule the allowlist never approved
    # (from PIL import ImageFont binds the submodule, not a class). Refuse
    # module-valued fromlist entries unless "parent.attr" is allowlisted.
    for imported in fromlist or ():
        value = getattr(real, imported, None)
        if isinstance(value, types.ModuleType) and f"{name}.{imported}" not in ALLOWED_IMPORTS:
            raise ImportError(f"import of {imported!r} is not allowed")
    return _mediate(real)


def load(source: str) -> Any:
    safe = {k: getattr(builtins, k) for k in SAFE_BUILTINS} | {"__import__": guarded_import}
    # Cap total printed output: the parent buffers captured stdout in memory,
    # so an unbounded print() loop is a server memory DoS within the timeout.
    budget = [16 * 1024 * 1024]

    def _capped_print(*args: Any, sep: str = " ", end: str = "\n", flush: bool = False) -> None:
        text = sep.join(str(arg) for arg in args) + end
        if len(text) > budget[0]:
            return
        budget[0] -= len(text)
        sys.stdout.write(text)
        if flush:
            sys.stdout.flush()

    safe["print"] = _capped_print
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
    return run_frames(run, params, Path(job["input"]), out, job["ffmpeg"], job["ffprobe"])


def run_frames(
    run: Any, params: dict[str, Any], src: Path, out: Path, ffmpeg_bin: str, ffprobe_bin: str
) -> dict[str, Any]:
    if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"):
        frame = np.array(Image.open(src).convert("RGBA"))  # a writable copy: functions may edit in place
        _as_image(_checked(run(frame, 0.0, params), frame.shape)).save(out)
        return {"frames": 1}
    from vicp.core.media.ffmpeg import RawVideoWriter, VideoFrameReader

    reader = VideoFrameReader(ffmpeg_bin, ffprobe_bin, src)
    try:
        writer = RawVideoWriter(
            ffmpeg_bin,
            out,
            (reader.width, reader.height),
            round(reader.fps) or 1,
            "libx264",
            18,
            "veryfast",
        )
        n = 0
        try:
            for i, frame in enumerate(reader.iter_frames()):
                result = _checked(run(np.array(frame), i / reader.fps, params), frame.shape)
                writer.write_frame(result[..., :3])
                n += 1
        finally:
            writer.close()
    finally:
        reader.close()
    return {"frames": n, "fps": reader.fps}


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
