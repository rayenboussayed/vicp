"""Subtitle synchronisation checks (OpenFilm captions #11): timing, overlap, reading speed."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Cue:
    start_s: float
    end_s: float
    text: str


@dataclass
class SyncReport:
    cues: int
    overlaps: list[tuple[int, int]] = field(default_factory=list)
    too_short: list[int] = field(default_factory=list)
    too_fast: list[int] = field(default_factory=list)
    gaps: list[tuple[float, float]] = field(default_factory=list)
    ok: bool = True


def check_sync(cues: list[Cue], *, min_duration_s: float = 0.6, max_cps: float = 25.0) -> SyncReport:
    """Flag overlapping cues, too-short cues, fast reading and large gaps."""
    report = SyncReport(cues=len(cues))
    ordered = sorted(cues, key=lambda c: c.start_s)
    for i, cue in enumerate(ordered):
        duration = cue.end_s - cue.start_s
        if duration < min_duration_s:
            report.too_short.append(i)
        chars = len(cue.text.strip())
        if duration > 0 and chars / duration > max_cps:
            report.too_fast.append(i)
        if i + 1 < len(ordered) and cue.end_s > ordered[i + 1].start_s:
            report.overlaps.append((i, i + 1))
        if i + 1 < len(ordered):
            gap = ordered[i + 1].start_s - cue.end_s
            if gap > 2.0:
                report.gaps.append((cue.end_s, ordered[i + 1].start_s))
    report.ok = not (report.overlaps or report.too_short or report.too_fast)
    return report


_VTT_TIME_RE = re.compile(r"(?:(\d+):)?(\d{2}):(\d{2})\.(\d{3})")
_VTT_SKIP_BLOCKS = frozenset({"NOTE", "STYLE", "REGION"})


def _parse_vtt_time(token: str) -> float:
    """Parse the first ``[HH:]MM:SS.mmm`` timestamp in ``token``; 0.0 when there is none."""
    match = _VTT_TIME_RE.search(token)
    if match is None:
        return 0.0
    hours = int(match.group(1) or 0)
    return hours * 3600 + int(match.group(2)) * 60 + int(match.group(3)) + int(match.group(4)) / 1000.0


def _format_vtt_time(seconds: float) -> str:
    """Format seconds as a WebVTT timestamp, clamping at zero and rounding to the nearest millisecond."""
    total_ms = max(0, round(seconds * 1000))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def parse_vtt(text: str) -> list[Cue]:
    """Parse WebVTT into cues, joining multi-line cue text with a space.

    The ``WEBVTT`` header, cue identifiers and timestamp settings are handled;
    ``NOTE``/``STYLE``/``REGION`` blocks and cues without text are skipped.
    """
    normalised = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip()
    if not normalised:
        return []
    cues: list[Cue] = []
    for block in re.split(r"\n{2,}", normalised):
        lines = [line for line in block.split("\n") if line.strip()]
        if lines and lines[0].strip().startswith("WEBVTT"):
            lines = lines[1:]
        if not lines or lines[0].split()[0] in _VTT_SKIP_BLOCKS:
            continue
        timing_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_index is None:
            continue
        start_token, end_token = lines[timing_index].split("-->", 1)
        body = " ".join(line.strip() for line in lines[timing_index + 1 :] if line.strip())
        if not body:
            continue
        cues.append(Cue(round(_parse_vtt_time(start_token), 3), round(_parse_vtt_time(end_token), 3), body))
    return cues


def cue_at(cues: list[Cue], t: float) -> Cue | None:
    """Return the cue covering ``t`` seconds, or ``None`` outside every cue.

    Both ends are inclusive, so a time exactly on a join belongs to both
    neighbours; the last matching cue in the list wins, as in playback.
    """
    for cue in reversed(cues):
        if cue.start_s <= t <= cue.end_s:
            return cue
    return None


def cues_in(cues: list[Cue], start: float, end: float) -> list[Cue]:
    """Return the cues overlapping ``[start, end]`` seconds, in the given order.

    Both ends are inclusive: a cue ending exactly at ``start`` (or starting
    exactly at ``end``) counts as overlapping.
    """
    return [cue for cue in cues if cue.start_s <= end and cue.end_s >= start]


def subtitle_phrase(cues: list[Cue], t: float, lookahead_s: float = 1.5) -> str:
    """Join the text of the cues around ``t``: what is on screen plus what starts soon.

    The fframes ``get_subtitle_phrase`` analog. Cues overlapping
    ``[t, t + lookahead_s]`` are joined in start order with single spaces, so a
    phrase split over several short cues comes back as one line. An empty
    string means nothing is showing.
    """
    window_end = t + max(0.0, lookahead_s)
    selected = sorted(cues_in(cues, t, window_end), key=lambda cue: cue.start_s)
    return " ".join(cue.text.strip() for cue in selected if cue.text.strip())


def to_vtt(cues: list[Cue]) -> str:
    """Serialise cues to WebVTT in their given order, one cue per block."""
    blocks = ["WEBVTT"]
    for cue in cues:
        timing = f"{_format_vtt_time(cue.start_s)} --> {_format_vtt_time(cue.end_s)}"
        blocks.append(f"{timing}\n{cue.text}")
    return "\n\n".join(blocks) + "\n"
