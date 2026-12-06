"""Platform output profiles (OpenMontage media_profiles).

Named render configs per platform with resolution, codec, audio, CRF, pixel
format, max file size/duration and caption format. ``ffmpeg_output_args()``
returns the ffmpeg output args for a profile.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MediaProfile:
    name: str
    width: int
    height: int
    fps: int
    video_codec: str
    audio_codec: str
    crf: int
    pixel_format: str
    max_file_size_mb: float | None = None
    max_duration_s: float | None = None
    caption_format: str = "srt"  # srt | vtt | ass | none

    def ffmpeg_output_args(self) -> list[str]:
        return [
            "-c:v",
            self.video_codec,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            self.pixel_format,
            "-r",
            str(self.fps),
            "-c:a",
            self.audio_codec,
        ]


PROFILES: dict[str, MediaProfile] = {
    "youtube_landscape": MediaProfile(
        "youtube_landscape", 1920, 1080, 30, "libx264", "aac", 18, "yuv420p", 256000, 43200, "srt"
    ),
    "youtube_4k": MediaProfile("youtube_4k", 3840, 2160, 30, "libx264", "aac", 18, "yuv420p", 256000, 43200, "srt"),
    "youtube_shorts": MediaProfile("youtube_shorts", 1080, 1920, 30, "libx264", "aac", 20, "yuv420p", 256, 60, "srt"),
    "ig_reels": MediaProfile("ig_reels", 1080, 1920, 30, "libx264", "aac", 20, "yuv420p", 250, 90, "srt"),
    "ig_feed": MediaProfile("ig_feed", 1080, 1080, 30, "libx264", "aac", 20, "yuv420p", 250, 60, "srt"),
    "tiktok": MediaProfile("tiktok", 1080, 1920, 30, "libx264", "aac", 20, "yuv420p", 287, 180, "srt"),
    "linkedin": MediaProfile("linkedin", 1920, 1080, 30, "libx264", "aac", 20, "yuv420p", 5120, 600, "srt"),
    "cinematic_21_9": MediaProfile(
        "cinematic_21_9", 2560, 1080, 24, "libx264", "aac", 16, "yuv420p", None, None, "srt"
    ),
}


def get_profile(name: str) -> MediaProfile | None:
    return PROFILES.get(name)


def list_profiles() -> list[str]:
    return sorted(PROFILES)
