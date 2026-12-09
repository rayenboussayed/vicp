"""Local text-to-video generation (OpenMontage #60).

A thin, dependency-free planning layer for running open text-to-video models
(WAN, HunyuanVideo, CogVideoX, LTX-Video) on this machine. Everything ML is
lazy and optional: this module never imports ``torch``/``diffusers`` and never
downloads weights. :func:`plan` validates a generation request,
:func:`available` probes whether the ML stack is installed, and
:func:`generate` either delegates to an injected diffusion pipeline (a
callable the caller builds) and saves its frames, or reports a dry run.
:func:`encode_args` turns saved PNG frames into an ffmpeg command line.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Default HuggingFace checkpoints per model family. These are only defaults:
# the caller may pick another checkpoint by building their own pipeline, and
# nothing here is ever downloaded automatically.
MODELS: dict[str, str] = {
    "ltx-video": "Lightricks/LTX-Video",
    "cogvideo": "THUDM/CogVideoX-2b",
    "wan": "Wan-AI/Wan2.1-T2V-1.3B",
    "hunyuan-video": "tencent/HunyuanVideo",
}

#: Pattern of the PNG frames written by :func:`generate` and read by :func:`encode_args`.
FRAME_PATTERN = "frame_%04d.png"

#: Hint returned by :func:`available` when the ML stack is missing.
INSTALL_HINT = "install torch and diffusers (e.g. pip install torch diffusers) plus a model-specific extra"


@dataclass
class LocalGenPlan:
    """One validated local text-to-video request.

    ``prompt`` is the positive text condition, ``negative`` the text to steer
    away from, ``width``/``height`` the frame size in pixels (both even),
    ``frames`` the number of frames at ``fps``, ``model`` a key of
    :data:`MODELS` and ``seed`` the sampler seed for reproducible runs.
    """

    prompt: str
    negative: str
    width: int
    height: int
    frames: int
    fps: int
    model: str
    seed: int


def plan(
    prompt: str,
    *,
    negative: str = "",
    width: int = 704,
    height: int = 480,
    frames: int = 49,
    fps: int = 8,
    model: str = "ltx-video",
    seed: int = 0,
) -> LocalGenPlan:
    """Validate a generation request and return it as a :class:`LocalGenPlan`.

    Raises:
        ValueError: if a dimension is not a positive even number, ``frames`` is
            not positive, ``fps`` is outside 1..60 or ``model`` is unknown.
    """
    if width <= 0 or width % 2:
        raise ValueError(f"width must be a positive even number, got {width}")
    if height <= 0 or height % 2:
        raise ValueError(f"height must be a positive even number, got {height}")
    if frames <= 0:
        raise ValueError(f"frames must be positive, got {frames}")
    if not 1 <= fps <= 60:
        raise ValueError(f"fps must be between 1 and 60, got {fps}")
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {', '.join(sorted(MODELS))}")
    return LocalGenPlan(
        prompt=prompt,
        negative=negative,
        width=width,
        height=height,
        frames=frames,
        fps=fps,
        model=model,
        seed=seed,
    )


def available() -> tuple[bool, str]:
    """Probe whether local generation can run here.

    Returns ``(True, "")`` when both ``torch`` and ``diffusers`` are importable,
    otherwise ``(False, hint)`` naming what is missing. Only checks that the
    modules exist; nothing is imported or downloaded.
    """
    missing = [name for name in ("torch", "diffusers") if importlib.util.find_spec(name) is None]
    if missing:
        return False, f"missing {', '.join(missing)}: {INSTALL_HINT}"
    return True, ""


def generate(
    plan: LocalGenPlan,
    out_dir: str,
    *,
    pipeline: Callable[[LocalGenPlan], list[Any]] | None = None,
) -> dict[str, Any]:
    """Run ``plan`` through an injected ``pipeline`` and save its frames as PNGs.

    ``pipeline`` is the caller-built diffusion callable (so this module stays
    free of torch). It must return exactly ``plan.frames`` PIL images, which
    are written to ``out_dir`` as ``frame_0001.png``, ``frame_0002.png``, ...
    Without a pipeline nothing runs: a dry-run dict is returned instead.

    Raises:
        ValueError: if the pipeline returns a different number of frames than
            the plan asked for (nothing is written in that case).
    """
    if pipeline is None:
        return {
            "ok": True,
            "dry_run": True,
            "plan": asdict(plan),
            "reason": "no local diffusion pipeline available",
        }
    frames = pipeline(plan)
    if len(frames) != plan.frames:
        raise ValueError(f"pipeline returned {len(frames)} frames, expected {plan.frames}")
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for index, frame in enumerate(frames, start=1):
        path = directory / (FRAME_PATTERN % index)
        frame.save(path, format="PNG")
        saved.append(str(path))
    return {"ok": True, "dry_run": False, "plan": asdict(plan), "frames": saved, "out_dir": str(directory)}


def encode_args(out_dir: str, out: str, fps: int) -> list[str]:
    """Return the ffmpeg arguments that encode the frames in ``out_dir`` to ``out``.

    The caller prepends the ffmpeg binary, e.g.
    ``subprocess.run([ffmpeg, *encode_args(out_dir, "clip.mp4", 24)])``.
    Frames are read from ``frame_0001.png`` onwards at ``fps``.

    Raises:
        ValueError: if ``fps`` is not positive.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return [
        "-y",
        "-framerate",
        str(fps),
        "-start_number",
        "1",
        "-i",
        str(Path(out_dir) / FRAME_PATTERN),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        out,
    ]
