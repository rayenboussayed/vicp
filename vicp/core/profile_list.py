"""Platform output profiles (OpenMontage profile list #38)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """One platform delivery preset."""

    name: str
    width: int
    height: int
    fps: int
    codec: str
    audio_codec: str
    crf: int
    max_size_mb: float | None
    max_duration_s: float | None
    caption_format: str


PROFILES: dict[str, Profile] = {
    "youtube_1080p": Profile("youtube_1080p", 1920, 1080, 30, "libx264", "aac", 18, 256000.0, 43200.0, "srt"),
    "youtube_4k": Profile("youtube_4k", 3840, 2160, 30, "libx264", "aac", 18, 256000.0, 43200.0, "srt"),
    "youtube_shorts": Profile("youtube_shorts", 1080, 1920, 30, "libx264", "aac", 20, 256.0, 60.0, "srt"),
    "instagram_reels": Profile("instagram_reels", 1080, 1920, 30, "libx264", "aac", 20, 250.0, 90.0, "srt"),
    "instagram_feed": Profile("instagram_feed", 1080, 1080, 30, "libx264", "aac", 20, 250.0, 60.0, "srt"),
    "tiktok": Profile("tiktok", 1080, 1920, 30, "libx264", "aac", 20, 287.0, 180.0, "srt"),
    "linkedin": Profile("linkedin", 1920, 1080, 30, "libx264", "aac", 20, 5120.0, 600.0, "srt"),
    "cinematic_21_9": Profile("cinematic_21_9", 2560, 1080, 24, "libx264", "aac", 16, None, None, "srt"),
}


def get_profile(name: str) -> Profile | None:
    """Return the preset called ``name``, or ``None`` when it does not exist."""
    return PROFILES.get(name)


def list_profiles() -> list[str]:
    """Return every preset name in alphabetical order."""
    return sorted(PROFILES)


def ffmpeg_output_args(profile: Profile) -> list[str]:
    """Return the ffmpeg output arguments encoding ``profile``."""
    return [
        "-s",
        f"{profile.width}x{profile.height}",
        "-r",
        str(profile.fps),
        "-c:v",
        profile.codec,
        "-crf",
        str(profile.crf),
        "-c:a",
        profile.audio_codec,
    ]


def validate_profile(profile: Profile) -> list[str]:
    """Return one error per invalid value in ``profile`` (empty when usable)."""
    errors: list[str] = []
    if not profile.name.strip():
        errors.append("name must not be empty")
    if profile.width <= 0:
        errors.append(f"width must be positive, got {profile.width}")
    if profile.height <= 0:
        errors.append(f"height must be positive, got {profile.height}")
    if profile.fps <= 0:
        errors.append(f"fps must be positive, got {profile.fps}")
    if not profile.codec.strip():
        errors.append("codec must not be empty")
    if not profile.audio_codec.strip():
        errors.append("audio_codec must not be empty")
    if not 0 <= profile.crf <= 51:
        errors.append(f"crf must be between 0 and 51, got {profile.crf}")
    if profile.max_size_mb is not None and (not math.isfinite(profile.max_size_mb) or profile.max_size_mb <= 0):
        errors.append(f"max_size_mb must be positive, got {profile.max_size_mb}")
    if profile.max_duration_s is not None and (
        not math.isfinite(profile.max_duration_s) or profile.max_duration_s <= 0
    ):
        errors.append(f"max_duration_s must be positive, got {profile.max_duration_s}")
    if not profile.caption_format.strip():
        errors.append("caption_format must not be empty")
    return errors
