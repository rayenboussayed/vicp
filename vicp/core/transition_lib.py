"""Transition presets for cut assembly (OpenMontage/OpenFilm).

Pure data plus helpers that translate a preset into an ffmpeg ``xfade`` filter.
Durations are integer frames at a fixed fps; :func:`ffmpeg_filter` converts a
preset's frame duration to seconds for the filter graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Family = Literal["dissolve", "wipe", "slide", "zoom", "glitch", "light"]
Direction = Literal["left", "right", "up", "down", "in", "none"]

DEFAULT_FPS = 30


@dataclass(frozen=True)
class TransitionSpec:
    """One named transition: family, frame length, motion and its ffmpeg xfade equivalent."""

    name: str
    family: Family
    duration_f: int
    direction: Direction = "none"
    ease: str = "ease_in_out"
    xfade: str = "fade"


TRANSITIONS: dict[str, TransitionSpec] = {
    "crossfade": TransitionSpec("crossfade", "dissolve", 12),
    "dip_black": TransitionSpec("dip_black", "dissolve", 16, ease="ease_in_out", xfade="fadeblack"),
    "whip_pan": TransitionSpec("whip_pan", "slide", 8, "left", "ease_out", "smoothleft"),
    "wipe_left": TransitionSpec("wipe_left", "wipe", 10, "left", "linear", "wipeleft"),
    "wipe_up": TransitionSpec("wipe_up", "wipe", 10, "up", "linear", "wipeup"),
    "iris": TransitionSpec("iris", "wipe", 14, "in", "ease_in_out", "circleopen"),
    "zoom_punch": TransitionSpec("zoom_punch", "zoom", 6, "in", "ease_in", "zoomin"),
    "glitch_rgb": TransitionSpec("glitch_rgb", "glitch", 6, "none", "linear", "pixelize"),
    "light_leak": TransitionSpec("light_leak", "light", 18, "right", "ease_in_out", "fadewhite"),
    "flash": TransitionSpec("flash", "light", 4, "none", "ease_out", "fadewhite"),
    "slide_push": TransitionSpec("slide_push", "slide", 12, "left", "ease_in_out", "slideleft"),
    "blur_dissolve": TransitionSpec("blur_dissolve", "dissolve", 14, "none", "ease_in_out", "hblur"),
}


def get_transition(name: str) -> TransitionSpec | None:
    """Return the preset named ``name``, or ``None`` when unknown."""
    return TRANSITIONS.get(name)


def list_transitions() -> list[str]:
    """Return every preset name in alphabetical order."""
    return sorted(TRANSITIONS)


def by_family(family: str) -> list[TransitionSpec]:
    """Return every preset in ``family``, in curated order."""
    return [spec for spec in TRANSITIONS.values() if spec.family == family]


def ffmpeg_filter(spec: TransitionSpec, offset_s: float, fps: int = DEFAULT_FPS) -> str:
    """Render the ``xfade`` filter for ``spec`` starting at ``offset_s`` seconds.

    ``fps`` must be positive; it converts ``spec.duration_f`` to the seconds
    ``xfade`` expects.
    """
    duration_s = round(spec.duration_f / fps, 3)
    return f"xfade=transition={spec.xfade}:duration={duration_s:g}:offset={round(offset_s, 3):g}"
