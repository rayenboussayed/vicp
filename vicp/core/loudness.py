"""Loudness normalization profiles (OpenMontage platform output #37).

A :class:`LoudnessProfile` bundles the three targets of ffmpeg's ``loudnorm`` filter — integrated
loudness in LUFS, true peak in dBTP and loudness range in LU — for one delivery destination, so
render, QC and export code share the same numbers. :func:`loudnorm_filter` turns a profile into
the filter string and :func:`validate_profile` reports values ffmpeg would reject. Nothing here
measures or processes audio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# loudnorm's documented option ranges: I -70..-5 LUFS, TP -9..0 dBTP, LRA 0..50 LU.
_LUFS_RANGE = (-70.0, -5.0)
_TRUE_PEAK_RANGE = (-9.0, 0.0)
_LRA_RANGE = (0.0, 50.0)


@dataclass(frozen=True)
class LoudnessProfile:
    """Delivery targets for one destination.

    ``target_lufs`` is the integrated loudness the filter aims for, ``true_peak_db`` the maximum
    true-peak level after normalization and ``lra`` the loudness range it may preserve.
    """

    name: str
    target_lufs: float
    true_peak_db: float
    lra: float


PROFILES: dict[str, LoudnessProfile] = {
    "youtube": LoudnessProfile("youtube", -14.0, -1.0, 11.0),
    "youtube_shorts": LoudnessProfile("youtube_shorts", -14.0, -1.0, 11.0),
    "tiktok": LoudnessProfile("tiktok", -14.0, -1.0, 11.0),
    "instagram": LoudnessProfile("instagram", -14.0, -1.0, 11.0),
    "podcast": LoudnessProfile("podcast", -16.0, -1.0, 11.0),
    "broadcast_ebu": LoudnessProfile("broadcast_ebu", -23.0, -1.0, 15.0),
    "broadcast_atsc": LoudnessProfile("broadcast_atsc", -24.0, -2.0, 7.0),
    "cinema": LoudnessProfile("cinema", -27.0, -2.0, 20.0),
}


def get_profile(name: str) -> LoudnessProfile | None:
    """Return the preset called ``name``, or ``None`` when it does not exist."""
    return PROFILES.get(name)


def list_profiles() -> list[str]:
    """Return every preset name in alphabetical order."""
    return sorted(PROFILES)


def loudnorm_filter(profile: LoudnessProfile) -> str:
    """Return an ffmpeg ``loudnorm`` filter string with I, TP and LRA from ``profile``."""
    return (
        f"loudnorm=I={_format_number(profile.target_lufs)}"
        f":TP={_format_number(profile.true_peak_db)}"
        f":LRA={_format_number(profile.lra)}"
    )


def validate_profile(profile: LoudnessProfile) -> list[str]:
    """Return one error per invalid value in ``profile`` (empty when it is usable)."""
    errors: list[str] = []
    if not profile.name.strip():
        errors.append("name must not be empty")
    if not _within(profile.target_lufs, _LUFS_RANGE):
        errors.append(f"target_lufs {profile.target_lufs:g} outside {_LUFS_RANGE[0]:g}..{_LUFS_RANGE[1]:g} LUFS")
    if not _within(profile.true_peak_db, _TRUE_PEAK_RANGE):
        errors.append(
            f"true_peak_db {profile.true_peak_db:g} outside {_TRUE_PEAK_RANGE[0]:g}..{_TRUE_PEAK_RANGE[1]:g} dBTP"
        )
    if not _within(profile.lra, _LRA_RANGE):
        errors.append(f"lra {profile.lra:g} outside {_LRA_RANGE[0]:g}..{_LRA_RANGE[1]:g} LU")
    return errors


def _within(value: float, bounds: tuple[float, float]) -> bool:
    """True when ``value`` is finite and inside the inclusive ``bounds``."""
    return math.isfinite(value) and bounds[0] <= value <= bounds[1]


def _format_number(value: float) -> str:
    """Render an ffmpeg option value without trailing zeros."""
    return f"{value:.4f}".rstrip("0").rstrip(".")
