"""Chapter markers and YouTube timestamps for long-form publishing (OpenFilm).

Transcript cues become chapters at natural sentence boundaries: the first
chapter always starts at 0, and every later one begins at least ``min_gap_s``
after the previous one, so a viewer gets a scannable timeline instead of one
marker per subtitle cue.
"""

from __future__ import annotations

from dataclasses import dataclass

_INTRO_TITLE = "Intro"


@dataclass
class Chapter:
    """One chapter marker: a start time in seconds and a short title."""

    start_s: float
    title: str


def _title(text: str) -> str:
    """Collapse whitespace so a cue's text becomes a single-line chapter title."""
    return " ".join(text.split())


def build_chapters(cues: list[tuple[float, float, str]], min_gap_s: float = 30.0) -> list[Chapter]:
    """Turn transcript ``cues`` of ``(start_s, end_s, text)`` into chapter markers.

    The first chapter starts at 0 and takes the title of the earliest cue; each
    later chapter starts on the first cue that begins at least ``min_gap_s``
    after the previous chapter's start. Cues with blank text cannot title a
    chapter and are skipped, apart from the opening cue, which falls back to
    ``"Intro"``. Empty ``cues`` yield no chapters. ``min_gap_s`` must not be
    negative.
    """
    if min_gap_s < 0:
        raise ValueError(f"min_gap_s must be >= 0, got {min_gap_s!r}")
    ordered = sorted(cues, key=lambda cue: cue[0])
    if not ordered:
        return []
    chapters = [Chapter(0.0, _title(ordered[0][2]) or _INTRO_TITLE)]
    last_start = 0.0
    for start_s, _end_s, text in ordered[1:]:
        if start_s <= last_start or start_s - last_start < min_gap_s:
            continue
        title = _title(text)
        if title:
            chapters.append(Chapter(start_s, title))
            last_start = start_s
    return chapters


def format_timestamp(seconds: float) -> str:
    """Format ``seconds`` as ``m:ss``, or ``h:mm:ss`` once it reaches an hour.

    Fractions round down so a marker never points past its chapter start, and
    negative values clamp to ``0:00``.
    """
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def youtube_timestamps(chapters: list[Chapter]) -> str:
    """Render ``chapters`` as YouTube description lines such as ``0:00 Intro``."""
    return "\n".join(f"{format_timestamp(chapter.start_s)} {chapter.title}" for chapter in chapters)


def validate_chapters(chapters: list[Chapter], duration_s: float) -> list[str]:
    """Return every problem with ``chapters`` for a video lasting ``duration_s``.

    Checks that the first chapter starts at 0, that start times strictly
    increase and never repeat, and that every start lies in
    ``[0, duration_s)`` because a chapter at the very end would have no content.
    An empty chapter list is valid; an empty result means no problems.
    """
    errors: list[str] = []
    if chapters and chapters[0].start_s != 0:
        errors.append(f"chapter 0 must start at 0.0s, got {chapters[0].start_s!r}s")
    seen: set[float] = set()
    previous: float | None = None
    for index, chapter in enumerate(chapters):
        start_s = chapter.start_s
        if not 0.0 <= start_s < duration_s:
            errors.append(f"chapter {index} starts at {start_s!r}s, outside [0.0, {duration_s!r})")
        if start_s in seen:
            errors.append(f"chapter {index} repeats the start time {start_s!r}s")
        seen.add(start_s)
        if previous is not None and start_s < previous:
            errors.append(f"chapter {index} starts at {start_s!r}s, before chapter {index - 1} at {previous!r}s")
        previous = start_s
    return errors
