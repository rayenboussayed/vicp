"""Screen capture plan and bounded recording (OpenMontage #92).

A small, dependency-free description of how a screen should be captured:
which capture backend to use, which region of the screen, the frame rate,
whether the cursor is recorded and whether audio is included.  The planning
functions are pure data: :func:`ffmpeg_command` turns a plan into the argv
list that an ffmpeg invocation needs, so callers (and tests) can inspect it
without shelling out.  :func:`record` is the one function that runs ffmpeg,
bounded by the requested duration and a hard subprocess timeout, and
:func:`record_available` says whether the host can capture at all.

Supported backends mirror FFmpeg's native capture devices plus a Playwright
option for browser-based capture:

* ``ffmpeg_x11grab``      -- Linux X11 (``x11grab``)
* ``ffmpeg_avfoundation`` -- macOS (``avfoundation``)
* ``ffmpeg_gdigrab``      -- Windows (``gdigrab``)
* ``playwright``          -- browser-driven capture (no ffmpeg argv)
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "METHODS",
    "ScreenCapturePlan",
    "ffmpeg_command",
    "plan",
    "record",
    "record_available",
    "to_dict",
    "validate",
]

METHODS: list[str] = [
    "ffmpeg_x11grab",
    "ffmpeg_avfoundation",
    "ffmpeg_gdigrab",
    "playwright",
]


@dataclass
class ScreenCapturePlan:
    """Configuration for one screen capture.

    Attributes:
        method: Capture backend name (one of :data:`METHODS`).
        region: Optional ``(x, y, width, height)`` capture rectangle in
            pixels. ``None`` means the whole screen.
        fps: Frames per second to capture.
        cursor: Whether the cursor should be recorded.
        audio: Whether audio should be captured alongside the video.
    """

    method: str = "ffmpeg_x11grab"
    region: tuple[int, int, int, int] | None = None
    fps: int = 30
    cursor: bool = True
    audio: bool = False


def plan(
    method: str = "ffmpeg_x11grab",
    region: tuple[int, int, int, int] | None = None,
    fps: int = 30,
    cursor: bool = True,
    audio: bool = False,
) -> ScreenCapturePlan:
    """Build and validate a :class:`ScreenCapturePlan`.

    Args:
        method: Capture backend name.
        region: Optional ``(x, y, width, height)`` rectangle.
        fps: Frames per second.
        cursor: Record the cursor.
        audio: Capture audio.

    Returns:
        A validated :class:`ScreenCapturePlan`.

    Raises:
        ValueError: if ``method`` is unknown or ``fps`` is not positive.
    """
    if method not in METHODS:
        raise ValueError(f"unknown capture method {method!r}; expected one of {', '.join(METHODS)}")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"fps must be a positive int, got {fps!r}")

    normalised_region: tuple[int, int, int, int] | None = None
    if region is not None:
        if not isinstance(region, (tuple, list)) or len(region) != 4:
            raise ValueError(f"region must be a 4-tuple (x, y, width, height), got {region!r}")
        x, y, w, h = region
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (x, y, w, h)):
            raise ValueError(f"region values must be ints, got {region!r}")
        if w <= 0 or h <= 0:
            raise ValueError(f"region width and height must be positive, got {region!r}")
        if x < 0 or y < 0:
            raise ValueError(f"region offsets must not be negative, got {region!r}")
        normalised_region = (int(x), int(y), int(w), int(h))

    return ScreenCapturePlan(
        method=method,
        region=normalised_region,
        fps=fps,
        cursor=bool(cursor),
        audio=bool(audio),
    )


def validate(plan: Any) -> list[str]:
    """Return every problem with ``plan``; an empty list means it is usable."""
    errors: list[str] = []
    if plan.method not in METHODS:
        errors.append(f"unknown method {plan.method!r}; expected one of {', '.join(METHODS)}")
    if isinstance(plan.fps, bool) or not isinstance(plan.fps, int) or plan.fps <= 0:
        errors.append(f"fps must be a positive int, got {plan.fps!r}")
    if plan.region is not None:
        if not isinstance(plan.region, (tuple, list)) or len(plan.region) != 4:
            errors.append(f"region must be a 4-tuple (x, y, width, height), got {plan.region!r}")
        else:
            x, y, w, h = plan.region
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (x, y, w, h)):
                errors.append(f"region values must be ints, got {plan.region!r}")
            elif w <= 0 or h <= 0:
                errors.append(f"region width and height must be positive, got {plan.region!r}")
            elif x < 0 or y < 0:
                errors.append(f"region offsets must not be negative, got {plan.region!r}")
    if not isinstance(plan.cursor, bool):
        errors.append(f"cursor must be a bool, got {plan.cursor!r}")
    if not isinstance(plan.audio, bool):
        errors.append(f"audio must be a bool, got {plan.audio!r}")
    return errors


def _encoding_args(audio: bool) -> list[str]:
    args = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"]
    if audio:
        args += ["-c:a", "aac", "-b:a", "128k"]
    args += ["-pix_fmt", "yuv420p"]
    return args


def ffmpeg_command(plan: Any, output: str) -> list[str]:
    """Return the ffmpeg argv list that captures according to ``plan``.

    ``playwright`` plans have no ffmpeg command and yield an empty list.
    """
    errors = validate(plan)
    if errors:
        raise ValueError("; ".join(errors))
    if plan.method == "playwright":
        return []

    fps = plan.fps
    region = plan.region
    audio = plan.audio
    cursor = plan.cursor

    if plan.method == "ffmpeg_x11grab":
        cmd: list[str] = ["ffmpeg", "-y", "-f", "x11grab", "-framerate", str(fps)]
        if not cursor:
            cmd += ["-draw_mouse", "0"]
        if region is not None:
            x, y, w, h = region
            cmd += ["-video_size", f"{w}x{h}"]
            cmd += ["-i", f":0.0+{x},{y}"]
        else:
            cmd += ["-i", ":0.0"]
        if audio:
            cmd += ["-f", "pulse", "-i", "default"]
        cmd += _encoding_args(audio)
        cmd += [output]
        return cmd

    if plan.method == "ffmpeg_gdigrab":
        cmd = ["ffmpeg", "-y", "-f", "gdigrab", "-framerate", str(fps)]
        if not cursor:
            cmd += ["-draw_mouse", "0"]
        if region is not None:
            x, y, w, h = region
            cmd += ["-offset_x", str(x), "-offset_y", str(y), "-video_size", f"{w}x{h}"]
        cmd += ["-i", "desktop"]
        if audio:
            cmd += ["-f", "dshow", "-i", "audio=default"]
        cmd += _encoding_args(audio)
        cmd += [output]
        return cmd

    if plan.method == "ffmpeg_avfoundation":
        cmd = ["ffmpeg", "-y", "-f", "avfoundation", "-framerate", str(fps)]
        audio_idx = "0" if audio else "none"
        if region is not None:
            x, y, w, h = region
            cmd += ["-i", f"0:{audio_idx}"]
            cmd += ["-vf", f"crop={w}:{h}:{x}:{y}"]
        else:
            cmd += ["-i", f"0:{audio_idx}"]
        cmd += _encoding_args(audio)
        cmd += [output]
        return cmd

    return []


def _seconds(value: Any, name: str) -> tuple[float, str | None]:
    """Normalise ``value`` to a finite positive float, or explain why not."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
        return 0.0, f"{name} must be a positive number of seconds, got {value!r}"
    return float(value), None


def record(
    plan: ScreenCapturePlan,
    out: str,
    duration_s: float,
    *,
    timeout_s: float | None = None,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Run the planned capture for ``duration_s`` seconds, writing ``out``.

    The argv from :func:`ffmpeg_command` is bounded with ``-t duration_s`` and
    a hard subprocess timeout (``duration_s + 30`` seconds unless ``timeout_s``
    is given), so a stuck capture can never outlive its request.  ``ffmpeg`` is
    the binary to run.  Nothing is raised: every failure (invalid plan or
    duration, missing binary, non-zero exit, timeout) comes back in the result
    mapping ``{ok, out, duration_s, error}`` with ``error`` ``None`` on success.
    """
    duration, error = _seconds(duration_s, "duration_s")
    if error is not None:
        return {"ok": False, "out": out, "duration_s": duration_s, "error": error}
    timeout, error = _seconds(duration + 30.0 if timeout_s is None else timeout_s, "timeout_s")
    if error is not None:
        return {"ok": False, "out": out, "duration_s": duration, "error": error}
    try:
        command = ffmpeg_command(plan, out)
    except ValueError as exc:
        return {"ok": False, "out": out, "duration_s": duration, "error": str(exc)}
    if not command:
        error = f"no ffmpeg command for method {plan.method!r}"
        return {"ok": False, "out": out, "duration_s": duration, "error": error}
    command = [ffmpeg, *command[1:-1], "-t", str(duration), command[-1]]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "out": out, "duration_s": duration, "error": f"capture timed out after {timeout:g} s"}
    except OSError as exc:
        return {"ok": False, "out": out, "duration_s": duration, "error": str(exc)}
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[-500:]
        return {
            "ok": False,
            "out": out,
            "duration_s": duration,
            "error": detail or f"ffmpeg exited with code {proc.returncode}",
        }
    return {"ok": True, "out": out, "duration_s": duration, "error": None}


def _module_available(name: str) -> bool:
    """True when the optional module ``name`` can be imported on this host."""
    return importlib.util.find_spec(name) is not None


_PLATFORM_BY_METHOD: dict[str, str] = {
    "ffmpeg_x11grab": "linux",
    "ffmpeg_avfoundation": "macos",
    "ffmpeg_gdigrab": "windows",
}


def _host_platform() -> str:
    """The capture platform name for this host: ``linux``, ``macos`` or ``windows``."""
    if sys.platform.startswith("darwin"):
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    return "linux"


def record_available(plan: ScreenCapturePlan) -> tuple[bool, str]:
    """Whether ``plan`` can be recorded on this host, with the reason.

    ``playwright`` plans need the module; the ffmpeg methods need the ffmpeg
    binary and the matching platform (``x11grab`` Linux with ``DISPLAY`` set,
    ``avfoundation`` macOS, ``gdigrab`` Windows).
    """
    errors = validate(plan)
    if errors:
        return False, "; ".join(errors)
    if plan.method == "playwright":
        if not _module_available("playwright"):
            return False, "the playwright module is not installed"
        return True, "playwright capture is available"
    required = _PLATFORM_BY_METHOD[plan.method]
    host = _host_platform()
    if host != required:
        return False, f"{plan.method} needs {required}, this host is {host}"
    if plan.method == "ffmpeg_x11grab" and not os.environ.get("DISPLAY"):
        return False, "x11grab needs DISPLAY to be set"
    if shutil.which("ffmpeg") is None:
        return False, "ffmpeg was not found on PATH"
    return True, f"{plan.method} is available"


def to_dict(plan: ScreenCapturePlan) -> dict[str, Any]:
    """Serialize ``plan`` to a plain mapping."""
    return asdict(plan)
