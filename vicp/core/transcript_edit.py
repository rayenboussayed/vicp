"""Text-based video editing (Descript-style): edit the video by editing its transcript.

Words carry timings, deleted words become cut ranges, and the surviving ranges turn
into an ffmpeg trim/concat filter. :class:`WordSpan` mirrors
:class:`vicp.core.transcript.TimedWord` (``text`` instead of ``w``) so transcript word
timings can be carried straight into edit decisions; :class:`EditDecision` is the
keep/cut decision list consumed by :func:`keep_ranges` and :func:`ffmpeg_trim_filter`.
Pure Python, no framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class WordSpan:
    """One spoken word with its time span in seconds."""

    text: str
    start_s: float
    end_s: float


@dataclass
class EditDecision:
    """A keep/cut decision over the half-open time range ``[start_s, end_s)``.

    ``reason`` is a short human-readable note (``"kept speech"``, ``"removed 2 word(s)"``)
    so a review UI can explain why a range was kept or dropped.
    """

    keep: bool
    start_s: float
    end_s: float
    reason: str


def words_from_cues(cues: list[tuple[float, float, str]]) -> list[WordSpan]:
    """Split ``(start_s, end_s, text)`` cues into evenly timed words.

    Each cue's duration is shared equally between its whitespace-separated tokens, so
    ``(0.0, 2.0, "hello world")`` yields ``hello`` at 0-1 s and ``world`` at 1-2 s.
    Cues with no text are skipped; a zero- or negative-length cue gives every word the
    cue's start time.
    """
    words: list[WordSpan] = []
    for start_s, end_s, text in cues:
        tokens = text.split()
        if not tokens:
            continue
        step = max(0.0, end_s - start_s) / len(tokens)
        words.extend(
            WordSpan(
                text=token,
                start_s=round(start_s + index * step, 3),
                end_s=round(start_s + (index + 1) * step, 3),
            )
            for index, token in enumerate(tokens)
        )
    return words


def delete_words(words: list[WordSpan], remove: set[int], padding_s: float = 0.05) -> list[EditDecision]:
    """Turn a set of word indices to remove into a tiling list of keep/cut decisions.

    ``words`` must be in transcript order (as produced by :func:`words_from_cues`).
    Consecutive removed words merge into one cut; each cut is expanded by
    ``padding_s`` on both sides so clipped consonants do not survive, but never past
    the neighbouring kept word, so kept speech is never overlapped. Decisions are
    ordered, non-overlapping and cover the timeline from 0 s to the last word (plus
    tail padding when the final words are removed).
    """
    if not words:
        return []
    padding = max(0.0, padding_s)
    timeline_end = max(word.end_s for word in words)
    decisions: list[EditDecision] = []
    cursor = 0.0
    index = 0
    while index < len(words):
        if index not in remove:
            index += 1
            continue
        last = index
        while last + 1 < len(words) and (last + 1) in remove:
            last += 1
        floor = max(cursor, words[index - 1].end_s) if index > 0 else cursor
        start = max(floor, words[index].start_s - padding)
        start = min(start, words[index].start_s)
        end = words[last].end_s + padding
        if last + 1 < len(words):
            end = min(end, words[last + 1].start_s)
        end = max(end, words[last].end_s)
        if start > cursor:
            decisions.append(EditDecision(keep=True, start_s=cursor, end_s=start, reason="kept speech"))
        if decisions and not decisions[-1].keep and start <= decisions[-1].end_s:
            previous = decisions[-1]
            decisions[-1] = EditDecision(
                keep=False,
                start_s=previous.start_s,
                end_s=max(previous.end_s, end),
                reason=f"removed {last - index + 1} word(s)",
            )
        else:
            decisions.append(
                EditDecision(keep=False, start_s=start, end_s=end, reason=f"removed {last - index + 1} word(s)")
            )
        cursor = max(cursor, end)
        index = last + 1
    if cursor < timeline_end:
        decisions.append(EditDecision(keep=True, start_s=cursor, end_s=timeline_end, reason="kept speech"))
    return decisions


def keep_ranges(decisions: list[EditDecision]) -> list[tuple[float, float]]:
    """The kept ``(start_s, end_s)`` ranges, sorted and with touching ranges merged."""
    ranges: list[tuple[float, float]] = []
    for decision in sorted(decisions, key=lambda item: item.start_s):
        if not decision.keep or decision.end_s <= decision.start_s:
            continue
        if ranges and decision.start_s <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], decision.end_s))
        else:
            ranges.append((decision.start_s, decision.end_s))
    return ranges


def total_kept_s(decisions: list[EditDecision]) -> float:
    """Total duration of kept material in seconds."""
    return sum(end - start for start, end in keep_ranges(decisions))


def _fmt(seconds: float) -> str:
    """Compact ffmpeg number: ``1.0 -> "1"``, ``1.25 -> "1.25"``."""
    text = f"{max(0.0, seconds):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def ffmpeg_trim_filter(ranges: list[tuple[float, float]]) -> str:
    """Build a ``filter_complex`` string that trims and concatenates ``ranges``.

    Video and audio are trimmed in parallel (``trim``/``atrim`` with reset timestamps)
    and joined with ``concat``; the result feeds ``-map "[vout]" -map "[aout]"``.
    Empty or inverted ranges are dropped, and no ranges yields an empty string.
    """
    valid: list[tuple[float, float]] = []
    for start_s, end_s in ranges:
        start = max(0.0, start_s)
        if end_s > start:
            valid.append((start, end_s))
    if not valid:
        return ""
    parts: list[str] = []
    inputs: list[str] = []
    for index, (start, end) in enumerate(valid):
        parts.append(f"[0:v]trim=start={_fmt(start)}:end={_fmt(end)},setpts=PTS-STARTPTS[v{index}]")
        parts.append(f"[0:a]atrim=start={_fmt(start)}:end={_fmt(end)},asetpts=PTS-STARTPTS[a{index}]")
        inputs.append(f"[v{index}][a{index}]")
    parts.append(f"{''.join(inputs)}concat=n={len(valid)}:v=1:a=1[vout][aout]")
    return ";".join(parts)


def to_dict(decisions: list[EditDecision]) -> list[dict[str, Any]]:
    """Serialise decisions to plain dicts for JSON output."""
    return [
        {"keep": decision.keep, "start_s": decision.start_s, "end_s": decision.end_s, "reason": decision.reason}
        for decision in decisions
    ]
