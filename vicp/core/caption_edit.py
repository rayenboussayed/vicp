"""Editing operations on timed captions: shift, split, merge, retime, overlap repair and SRT I/O.

``Cue`` is reused from :mod:`vicp.core.subtitle_sync` so captions edited here can be fed straight into
``check_sync``. Every operation is pure: it returns new cues and never mutates its input.
"""

from __future__ import annotations

import itertools
import re

from vicp.core.subtitle_sync import Cue

_TIME_RE = re.compile(r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{1,3})")


def shift(cues: list[Cue], delta_s: float) -> list[Cue]:
    """Move every cue by ``delta_s`` seconds, keeping its duration.

    Starts are clamped at zero, so shifting a cue before the beginning of the video pins it to 0.
    """
    shifted: list[Cue] = []
    for cue in cues:
        start = max(0.0, cue.start_s + delta_s)
        shifted.append(Cue(start, start + (cue.end_s - cue.start_s), cue.text))
    return shifted


def split(cue: Cue, at_s: float) -> list[Cue]:
    """Split ``cue`` at ``at_s``, dividing its words in proportion to the elapsed time.

    A split point outside the cue, a zero-length cue or a one-word cue cannot be split and returns
    a copy of the cue as a single-element list.
    """
    duration = cue.end_s - cue.start_s
    words = cue.text.split()
    if duration <= 0 or not cue.start_s < at_s < cue.end_s or len(words) < 2:
        return [Cue(cue.start_s, cue.end_s, cue.text)]
    fraction = (at_s - cue.start_s) / duration
    cut = min(max(1, round(len(words) * fraction)), len(words) - 1)
    return [
        Cue(cue.start_s, at_s, " ".join(words[:cut])),
        Cue(at_s, cue.end_s, " ".join(words[cut:])),
    ]


def merge(cues: list[Cue], max_gap_s: float = 0.0) -> list[Cue]:
    """Merge adjacent cues whose gap is at most ``max_gap_s``, joining text with a space.

    Cues are expected in chronological order; overlapping neighbours have a negative gap and merge
    too, keeping the later end time.
    """
    merged: list[Cue] = []
    for cue in cues:
        if merged and cue.start_s - merged[-1].end_s <= max_gap_s:
            previous = merged[-1]
            text = " ".join(part for part in (previous.text.strip(), cue.text.strip()) if part)
            merged[-1] = Cue(previous.start_s, max(previous.end_s, cue.end_s), text)
        else:
            merged.append(Cue(cue.start_s, cue.end_s, cue.text))
    return merged


def retime(cues: list[Cue], speed: float) -> list[Cue]:
    """Scale timestamps by ``speed``: speeds above 1 shorten the captions, below 1 stretch them.

    Raises:
        ValueError: if ``speed`` is not positive.
    """
    if speed <= 0:
        raise ValueError(f"speed must be positive, got {speed}")
    return [Cue(cue.start_s / speed, cue.end_s / speed, cue.text) for cue in cues]


def fix_overlaps(cues: list[Cue]) -> list[Cue]:
    """Trim each cue's end to the next cue's start, dropping cues left empty.

    The cues are ordered by start time first; a cue fully covered by the next one disappears.
    """
    ordered = sorted(cues, key=lambda cue: cue.start_s)
    fixed: list[Cue] = []
    for index, cue in enumerate(ordered):
        end = cue.end_s if index + 1 == len(ordered) else min(cue.end_s, ordered[index + 1].start_s)
        if end > cue.start_s:
            fixed.append(Cue(cue.start_s, end, cue.text))
    return fixed


def search_replace(cues: list[Cue], query: str, replacement: str) -> list[Cue]:
    """Replace every occurrence of ``query`` in each cue's text.

    An empty query matches nothing, so the cues come back unchanged.
    """
    if not query:
        return [Cue(cue.start_s, cue.end_s, cue.text) for cue in cues]
    return [Cue(cue.start_s, cue.end_s, cue.text.replace(query, replacement)) for cue in cues]


def validate(cues: list[Cue]) -> list[str]:
    """Return one human-readable error per problem: negative times, end <= start, overlaps, empty text."""
    errors: list[str] = []
    for index, cue in enumerate(cues):
        if cue.start_s < 0 or cue.end_s < 0:
            errors.append(f"cue {index}: negative time ({cue.start_s}, {cue.end_s})")
        if cue.end_s <= cue.start_s:
            errors.append(f"cue {index}: end {cue.end_s} is not after start {cue.start_s}")
        if not cue.text.strip():
            errors.append(f"cue {index}: empty text")
    ordered = sorted(cues, key=lambda cue: cue.start_s)
    for previous, following in itertools.pairwise(ordered):
        if previous.end_s > following.start_s:
            errors.append(f"overlap: {previous.start_s}-{previous.end_s} and {following.start_s}-{following.end_s}")
    return errors


def _format_time(seconds: float) -> str:
    """Format seconds as an SRT timestamp, rounding to the nearest millisecond."""
    total_ms = max(0, round(seconds * 1000))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _parse_time(token: str) -> float:
    """Parse the first ``[HH:]MM:SS[,mmm]`` timestamp in ``token``; 0.0 when there is none."""
    match = _TIME_RE.search(token)
    if match is None:
        return 0.0
    hours = int(match.group(1) or 0)
    millis = int(match.group(4).ljust(3, "0"))
    return hours * 3600 + int(match.group(2)) * 60 + int(match.group(3)) + millis / 1000.0


def to_srt(cues: list[Cue]) -> str:
    """Serialise cues to SRT: numbered blocks, ``HH:MM:SS,mmm`` timestamps, a blank line between blocks."""
    blocks: list[str] = []
    for index, cue in enumerate(cues, start=1):
        timing = f"{_format_time(cue.start_s)} --> {_format_time(cue.end_s)}"
        blocks.append(f"{index}\n{timing}\n{cue.text}")
    return "\n\n".join(blocks) + "\n" if blocks else ""


def from_srt(text: str) -> list[Cue]:
    """Parse SRT text into cues, joining multi-line captions with spaces.

    Blocks without a timing line or without text are skipped rather than raising.
    """
    normalised = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalised:
        return []
    cues: list[Cue] = []
    for block in re.split(r"\n{2,}", normalised):
        lines = block.split("\n")
        timing_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_index is None:
            continue
        start_token, end_token = lines[timing_index].split("-->", 1)
        body = " ".join(line.strip() for line in lines[timing_index + 1 :] if line.strip())
        if not body:
            continue
        cues.append(Cue(_parse_time(start_token), _parse_time(end_token), body))
    return cues
