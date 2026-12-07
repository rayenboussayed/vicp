"""Subtitle synchronisation checks (OpenFilm captions #11): timing, overlap, reading speed."""

from __future__ import annotations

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
