"""Thumbnail/poster frame selection (OpenFilm look/inspection #17).

Pure planning helper: no decoding, no rendering. Candidates are timestamps only;
a caller grabs the frame at the chosen time (e.g. with ffmpeg) and inspects it.
"""

from __future__ import annotations

from dataclasses import dataclass

# The poster frame sits near the end of the first third, where a film has usually
# finished establishing its subject but has not yet started resolving.
POSTER_FRACTION = 0.3


@dataclass
class ThumbnailPlan:
    """Candidate poster times plus the picked frame and why it was picked."""

    candidate_times: list[float]
    chosen_s: float
    score: float
    reason: str


def candidate_frames(duration_s: float, n: int = 5) -> list[float]:
    """Return ``n`` evenly spaced interior timestamps across ``duration_s``.

    Each sample is the midpoint of an equal slice, so no candidate lands on a
    black first or last frame. Non-positive inputs yield an empty list.
    """
    if duration_s <= 0.0 or n <= 0:
        return []
    step = duration_s / n
    return [round((i + 0.5) * step, 6) for i in range(n)]


def choose(candidates: list[float], duration_s: float) -> tuple[float, str]:
    """Pick the candidate nearest the 30% poster point, returning it and a reason.

    Ties resolve to the earlier timestamp. Empty input or zero duration returns
    a safe fallback with an explanatory reason instead of raising.
    """
    if not candidates:
        return 0.0, "no candidates"
    if duration_s <= 0.0:
        return candidates[0], "zero duration; first candidate"
    target = duration_s * POSTER_FRACTION
    best = min(candidates, key=lambda t: (abs(t - target), t))
    return best, f"nearest {POSTER_FRACTION:.0%} poster point ({target:.3f}s)"


def plan_thumbnail(
    duration_s: float,
    scenes: list[tuple[float, float]] | None = None,
    n: int = 5,
) -> ThumbnailPlan:
    """Plan a poster frame from scene midpoints, or evenly spaced fallbacks.

    ``score`` is the proximity of the chosen frame to the 30% poster point,
    normalised to ``[0, 1]`` (1.0 means the pick is exactly on target).
    """
    if scenes:
        limit = max(duration_s, 0.0)
        candidates = sorted({min(max((start + end) / 2.0, 0.0), limit) for start, end in scenes})
    else:
        candidates = candidate_frames(duration_s, n)

    chosen_s, reason = choose(candidates, duration_s)
    if duration_s <= 0.0 or not candidates:
        score = 0.0
    else:
        distance = abs(chosen_s - duration_s * POSTER_FRACTION)
        score = max(0.0, 1.0 - distance / duration_s)
    return ThumbnailPlan(candidate_times=candidates, chosen_s=chosen_s, score=score, reason=reason)
