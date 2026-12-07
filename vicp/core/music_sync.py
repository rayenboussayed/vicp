"""Music sync: align cut points to a beat grid (OpenFilm music-and-mix)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CutPlan:
    cuts_s: list[float]
    beats_used: list[float]
    off_beat: list[float]
    snapped: bool


def snap_cuts_to_beats(cuts: list[float], beats: list[float], max_snap_s: float = 0.25) -> CutPlan:
    """Snap each cut to the nearest beat if within ``max_snap_s``, else keep it."""
    snapped_cuts: list[float] = []
    used: list[float] = []
    off: list[float] = []
    for c in cuts:
        if not beats:
            snapped_cuts.append(c)
            off.append(c)
            continue
        nearest = min(beats, key=lambda b: abs(b - c))
        if abs(nearest - c) <= max_snap_s:
            snapped_cuts.append(round(nearest, 3))
            used.append(nearest)
        else:
            snapped_cuts.append(round(c, 3))
            off.append(c)
    return CutPlan(cuts_s=snapped_cuts, beats_used=used, off_beat=off, snapped=bool(used))


def beat_aligned_durations(beats: list[float], total_s: float) -> list[float]:
    """Durations between consecutive beats, clamped to ``total_s``."""
    if not beats:
        return []
    bs = sorted({b for b in beats if 0 <= b <= total_s})
    if not bs:
        return []
    edges = [0.0, *bs, total_s]
    return [round(max(0.0, edges[i + 1] - edges[i]), 3) for i in range(len(edges) - 1)]


def nearest_beat_for_cuts(cuts: list[float], beats: list[float]) -> dict[str, float]:
    """Map each cut to its nearest beat and distance."""
    out: dict[str, float] = {}
    for c in cuts:
        if not beats:
            out[str(c)] = 0.0
            continue
        nearest = min(beats, key=lambda b: abs(b - c))
        out[str(c)] = round(abs(nearest - c), 3)
    return out
