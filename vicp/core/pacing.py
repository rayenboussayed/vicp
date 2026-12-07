"""Pacing analysis (OpenMontage analysis #56): cut rhythm and shot-length stats."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PacingReport:
    shots: int
    total_s: float
    avg_shot_s: float
    min_shot_s: float
    max_shot_s: float
    cuts_per_minute: float
    rhythm: str  # slow | medium | fast
    issues: list[str] = field(default_factory=list)


def analyze_pacing(shot_durations: list[float]) -> PacingReport:
    """Summarise shot lengths and flag dead air or hyper-cutting."""
    durations = [max(0.0, float(d)) for d in shot_durations if float(d) > 0]
    if not durations:
        return PacingReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, "unknown", ["no shots"])
    total = sum(durations)
    avg = total / len(durations)
    cpm = (len(durations) / total) * 60.0 if total else 0.0
    if avg >= 6.0:
        rhythm = "slow"
    elif avg >= 2.0:
        rhythm = "medium"
    else:
        rhythm = "fast"
    issues: list[str] = []
    if max(durations) > 20.0:
        issues.append("long hold (>20s) risks dead air")
    if avg < 0.8:
        issues.append("hyper-cutting (<0.8s avg) may be unreadable")
    return PacingReport(
        shots=len(durations),
        total_s=round(total, 3),
        avg_shot_s=round(avg, 3),
        min_shot_s=round(min(durations), 3),
        max_shot_s=round(max(durations), 3),
        cuts_per_minute=round(cpm, 2),
        rhythm=rhythm,
        issues=issues,
    )
