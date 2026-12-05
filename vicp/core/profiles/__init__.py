"""Platform output profiles (resolution, aspect, codec, loudness)."""

from __future__ import annotations

from dataclasses import dataclass

PROFILES: dict[str, Profile] = {}


@dataclass(frozen=True)
class Profile:
    name: str
    width: int
    height: int
    fps: int
    aspect: str
    codec: str = "h264"
    audio_codec: str = "aac"
    loudness_lufs: float = -14.0
    true_peak_dbtp: float = -1.0


def _register(p: Profile) -> None:
    PROFILES[p.name] = p


for p in (
    Profile("youtube_1080p", 1920, 1080, 30, "16:9"),
    Profile("youtube_4k", 3840, 2160, 30, "16:9"),
    Profile("youtube_shorts", 1080, 1920, 30, "9:16"),
    Profile("instagram_reels", 1080, 1920, 30, "9:16"),
    Profile("instagram_feed", 1080, 1080, 30, "1:1"),
    Profile("tiktok", 1080, 1920, 30, "9:16"),
    Profile("linkedin", 1920, 1080, 30, "16:9"),
    Profile("cinematic", 2560, 1080, 24, "21:9"),
    Profile("square", 1080, 1080, 30, "1:1"),
):
    _register(p)


def get_profile(name: str) -> Profile | None:
    return PROFILES.get(name)


def list_profiles() -> list[str]:
    return sorted(PROFILES)
