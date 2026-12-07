"""Shot list parser and serialiser (OpenMontage storyboard #17).

A tiny, framework-free parser for the markdown-ish shot lists used by the
storyboard pipeline. Each shot occupies one line of the form::

    N. description (dur: Xs) [camera]

Duration and camera are optional and may appear in any order; missing values
fall back to sensible defaults so partially-specified lists still parse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_DURATION_RE = re.compile(r"\(\s*dur(?:ation)?\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*s?\s*\)", re.IGNORECASE)
_CAMERA_RE = re.compile(r"\[\s*([^\]]+?)\s*\]")
_NUMBER_RE = re.compile(r"^\s*(\d+)[.)]\s*")


@dataclass
class Shot:
    """One shot in a shot list.

    Attributes:
        index: 1-based shot number.
        description: Free-text description of the shot.
        duration_s: Duration in seconds (0.0 when unspecified).
        camera: Camera/lens hint (empty string when unspecified).
        notes: Optional free-text notes.
    """

    index: int
    description: str
    duration_s: float = 0.0
    camera: str = ""
    notes: str = field(default="")


def _strip_tokens(line: str) -> tuple[str, float, str]:
    """Extract duration and camera from ``line`` and return the leftover text."""
    duration = 0.0
    match = _DURATION_RE.search(line)
    if match is not None:
        try:
            duration = float(match.group(1))
        except ValueError:
            duration = 0.0
        line = line[: match.start()] + line[match.end() :]

    camera = ""
    match = _CAMERA_RE.search(line)
    if match is not None:
        camera = match.group(1).strip()
        line = line[: match.start()] + line[match.end() :]

    return " ".join(line.split()), duration, camera


def parse_shot_list(text: str) -> list[Shot]:
    """Parse a markdown-ish shot list into :class:`Shot` objects.

    Blank lines are skipped. Each non-blank line may be numbered (``N.`` or
    ``N)``); unnumbered lines are assigned sequential indices. Duration and
    camera are pulled from ``(dur: Xs)`` and ``[camera]`` tokens anywhere in
    the line; everything else becomes the description.
    """
    shots: list[Shot] = []
    for position, raw_line in enumerate(text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        index = position + 1
        number_match = _NUMBER_RE.match(line)
        if number_match is not None:
            index = int(number_match.group(1))
            line = line[number_match.end() :]
        description, duration, camera = _strip_tokens(line)
        shots.append(Shot(index=index, description=description, duration_s=duration, camera=camera))
    return shots


def to_markdown(shots: list[Shot]) -> str:
    """Serialise ``shots`` back into the canonical shot-list markdown form."""
    lines: list[str] = []
    for shot in shots:
        parts = [f"{shot.index}. {shot.description}"]
        parts.append(f"(dur: {shot.duration_s:g}s)")
        if shot.camera:
            parts.append(f"[{shot.camera}]")
        if shot.notes:
            parts.append(f"(notes: {shot.notes})")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def total_duration(shots: list[Shot]) -> float:
    """Return the sum of all shot durations in seconds."""
    return float(sum(shot.duration_s for shot in shots))
