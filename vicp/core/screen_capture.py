"""Screen capture method selection (OpenMontage #93).

Pure-Python selector that picks a screen capture backend based on the host
platform and the set of methods that are actually available. No framework
dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Platform = Literal["linux", "macos", "windows", "all"]


@dataclass
class CaptureMethod:
    """A candidate screen capture backend.

    ``platform`` is the OS the method targets (``"all"`` means cross-platform).
    ``available`` reflects whether the backend is installed/usable, and
    ``priority`` is higher-is-better when several methods apply.
    """

    name: str
    platform: str
    available: bool
    priority: int


METHODS: list[CaptureMethod] = [
    CaptureMethod(name="ffmpeg_x11grab", platform="linux", available=True, priority=100),
    CaptureMethod(name="ffmpeg_avfoundation", platform="macos", available=True, priority=100),
    CaptureMethod(name="ffmpeg_gdigrab", platform="windows", available=True, priority=100),
    CaptureMethod(name="playwright", platform="all", available=True, priority=50),
]


_VALID_PLATFORMS = frozenset({"linux", "macos", "windows"})


def _platform_matches(method: CaptureMethod, platform: str) -> bool:
    if platform not in _VALID_PLATFORMS and platform != "all":
        return False
    return method.platform in (platform, "all")


def select_method(
    platform: str,
    available: list[str] | None = None,
) -> CaptureMethod | None:
    """Return the highest-priority available capture method for ``platform``.

    ``available`` is an optional allow-list of method names that are actually
    usable in the current environment; when ``None`` every method's own
    ``available`` flag is consulted. Returns ``None`` when nothing applies.
    """
    allowed: set[str] | None = set(available) if available is not None else None
    candidates: list[CaptureMethod] = []
    for method in METHODS:
        if not _platform_matches(method, platform):
            continue
        if not method.available:
            continue
        if allowed is not None and method.name not in allowed:
            continue
        candidates.append(method)
    if not candidates:
        return None
    return max(candidates, key=lambda m: m.priority)


def list_methods(platform: str | None = None) -> list[CaptureMethod]:
    """Return capture methods, optionally filtered to a platform.

    Methods whose platform is ``"all"`` are included for any platform filter.
    """
    if platform is None:
        return list(METHODS)
    return [m for m in METHODS if _platform_matches(m, platform)]


def validate_method(name: str) -> bool:
    """Return ``True`` when ``name`` is a known capture method."""
    return any(m.name == name for m in METHODS)
