"""Local avatar backends: which talking-head engines this host can run.

The builtin engine is pure Python (numpy + Pillow) and always available. The
ML backends are optional: they are reported as available only when their
module can be found, and they are never imported at module top here.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

BUILTIN = "lipsync-2d"
RUNNER_ENTRY = "render_talking_head"


@dataclass(frozen=True)
class AvatarBackend:
    """One talking-head engine and how to enable it."""

    name: str
    kind: str  # "builtin" | "ml"
    module: str | None = None  # python import name for ML backends
    capabilities: tuple[str, ...] = ()
    install: str = ""  # how to enable it
    weights: tuple[str, ...] = ()  # model files it needs

    def available(self) -> bool:
        if self.kind == "builtin":
            return True
        return self.module is not None and importlib.util.find_spec(self.module) is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "available": self.available(),
            "capabilities": list(self.capabilities),
            "install": self.install,
            "weights": list(self.weights),
        }


BACKENDS: tuple[AvatarBackend, ...] = (
    AvatarBackend(
        BUILTIN,
        "builtin",
        capabilities=("lipsync", "portrait_warp"),
        install="built in (numpy + Pillow + ffmpeg)",
    ),
    AvatarBackend(
        "sadtalker",
        "ml",
        module="sadtalker",
        capabilities=("lipsync", "head_motion", "gaze"),
        install="pip install its package and download the SadTalker checkpoints (see its README)",
        weights=("SadTalker", "GFPGAN"),
    ),
    AvatarBackend(
        "musetalk",
        "ml",
        module="musetalk",
        capabilities=("lipsync", "photoreal"),
        install="pip install its package and download the MuseTalk weights (see its README)",
        weights=("MuseTalk", "whisper"),
    ),
    AvatarBackend(
        "wav2lip",
        "ml",
        module="wav2lip",
        capabilities=("lipsync",),
        install="pip install its package and download wav2lip_gan.pth (see its README)",
        weights=("wav2lip_gan",),
    ),
)


def available_backends() -> list[dict[str, Any]]:
    """Every known backend with its availability, capabilities and install hint."""
    return [backend.as_dict() for backend in BACKENDS]


def select_backend(preferred: str | None = None) -> str:
    """The engine to render with: the builtin, or a requested ML backend when installed.

    An unknown or uninstalled request raises instead of silently switching engines.
    """
    if preferred is None or preferred == BUILTIN:
        return BUILTIN
    for backend in BACKENDS:
        if backend.name == preferred:
            if not backend.available():
                raise ValueError(f"avatar backend {preferred!r} is not installed: {backend.install}")
            return backend.name
    raise ValueError(f"unknown avatar backend: {preferred!r}")


def load_runner(name: str) -> Callable[[Any, Any, Any], dict[str, Any]]:
    """The render function an ML backend exposes: ``<module>.render_talking_head``.

    The backend package owns its weights and inference; vicp only requires that
    the function accepts ``(image, audio, out)``, writes the video to ``out`` and
    returns a facts dict.
    """
    if name == BUILTIN:
        raise ValueError(f"backend {name!r} is built in, not an ML runner")
    for backend in BACKENDS:
        if backend.name != name:
            continue
        if not backend.available():
            raise ValueError(f"avatar backend {name!r} is not installed: {backend.install}")
        module = importlib.import_module(backend.module or name)
        runner = getattr(module, RUNNER_ENTRY, None)
        if not callable(runner):
            raise ValueError(f"avatar backend {name!r} does not expose {RUNNER_ENTRY}(image, audio, out)")
        return cast(Callable[[Any, Any, Any], dict[str, Any]], runner)
    raise ValueError(f"unknown avatar backend: {name!r}")
