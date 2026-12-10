"""Delivery platform specs and export presets (adapted from ffmpeg-skill's table, MIT).

One table drives both sides: ``export_preset`` writes a platform's frame/codecs
and ``delivery_check`` measures a finished file against the same spec, so an
export cannot pass a check its preset never targeted. Upload limits (duration,
file size) are guidance - reported as WARN, never FAIL - while encoding facts
(codecs, aspect, loudness, true peak) are requirements.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SafeMargins:
    """Fraction of each frame edge a platform's own UI covers."""

    top: float
    bottom: float
    left: float
    right: float


_SAFE_5 = SafeMargins(0.05, 0.05, 0.05, 0.05)
_NO_SAFE = SafeMargins(0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class DeliveryPlatform:
    """Compliance spec for one destination."""

    name: str
    title: str
    width: int | None
    height: int | None
    fps: float | None
    aspects: tuple[tuple[int, int], ...]
    min_height: int
    fps_max: float | None
    codecs: tuple[str, ...]
    max_duration_s: float | None
    max_bytes: int | None
    target_lufs: float | None
    lufs_tolerance: float
    true_peak_db: float
    sdr_only: bool
    safe: SafeMargins


PLATFORMS: dict[str, DeliveryPlatform] = {
    "tiktok": DeliveryPlatform(
        "tiktok",
        "TikTok",
        1080,
        1920,
        30,
        ((9, 16), (1, 1)),
        1080,
        60,
        ("h264", "hevc"),
        600,
        4 * 1024**3,
        -14.0,
        2.0,
        -1.0,
        True,
        SafeMargins(0.125, 0.22, 0.06, 0.17),
    ),
    "reels": DeliveryPlatform(
        "reels",
        "Instagram Reels",
        1080,
        1920,
        30,
        ((9, 16), (4, 5), (1, 1)),
        1080,
        60,
        ("h264", "hevc"),
        90,
        4 * 1024**3,
        -14.0,
        2.0,
        -1.0,
        True,
        SafeMargins(0.13, 0.22, 0.06, 0.17),
    ),
    "shorts": DeliveryPlatform(
        "shorts",
        "YouTube Shorts",
        1080,
        1920,
        30,
        ((9, 16), (1, 1)),
        1080,
        60,
        ("h264", "hevc"),
        180,
        256 * 1024**3,
        -14.0,
        2.0,
        -1.0,
        False,
        SafeMargins(0.15, 0.22, 0.05, 0.15),
    ),
    "youtube": DeliveryPlatform(
        "youtube",
        "YouTube",
        1920,
        1080,
        None,
        ((16, 9), (9, 16), (1, 1), (4, 3)),
        720,
        60,
        ("h264", "hevc", "prores", "av1", "vp9"),
        12 * 3600,
        256 * 1024**3,
        -14.0,
        2.0,
        -1.0,
        False,
        _SAFE_5,
    ),
    "x": DeliveryPlatform(
        "x",
        "X (Twitter)",
        1280,
        720,
        30,
        ((16, 9), (1, 1), (9, 16)),
        720,
        60,
        ("h264",),
        140,
        512 * 1024**2,
        -14.0,
        3.0,
        -1.0,
        True,
        _SAFE_5,
    ),
    "linkedin": DeliveryPlatform(
        "linkedin",
        "LinkedIn",
        1080,
        1080,
        30,
        ((16, 9), (1, 1), (9, 16), (4, 5)),
        720,
        60,
        ("h264",),
        600,
        5 * 1024**3,
        -14.0,
        3.0,
        -1.0,
        True,
        _SAFE_5,
    ),
    "facebook": DeliveryPlatform(
        "facebook",
        "Facebook",
        1920,
        1080,
        30,
        ((16, 9), (1, 1), (9, 16), (4, 5)),
        720,
        60,
        ("h264", "hevc"),
        240 * 60,
        4 * 1024**3,
        -14.0,
        2.0,
        -1.0,
        True,
        _SAFE_5,
    ),
    "podcast": DeliveryPlatform(
        "podcast",
        "Podcast (audio)",
        None,
        None,
        None,
        (),
        0,
        None,
        (),
        None,
        None,
        -16.0,
        1.0,
        -1.0,
        False,
        _NO_SAFE,
    ),
    "broadcast": DeliveryPlatform(
        "broadcast",
        "Broadcast (EBU R128)",
        1920,
        1080,
        None,
        ((16, 9),),
        1080,
        60,
        ("prores", "dnxhd", "h264", "hevc", "mpeg2video"),
        None,
        None,
        -23.0,
        1.0,
        -1.0,
        False,
        _SAFE_5,
    ),
    "custom": DeliveryPlatform(
        "custom",
        "Custom",
        None,
        None,
        None,
        (),
        0,
        None,
        (),
        None,
        None,
        None,
        2.0,
        -1.0,
        False,
        _NO_SAFE,
    ),
}

PLATFORM_ALIASES: dict[str, str] = {
    "youtube-shorts": "shorts",
    "yt-shorts": "shorts",
    "yt": "youtube",
    "instagram": "reels",
    "ig": "reels",
    "twitter": "x",
    "fb": "facebook",
}


def resolve_platform(name: str) -> str:
    """Canonical platform name for a spelling or alias; ValueError when unknown."""
    key = name.strip().lower()
    canonical = PLATFORM_ALIASES.get(key, key)
    if canonical not in PLATFORMS:
        choices = ", ".join(sorted([*PLATFORMS, *PLATFORM_ALIASES]))
        raise ValueError(f"unknown platform {name!r}; choices: {choices}")
    return canonical


def list_platforms() -> list[str]:
    """Canonical platform names, sorted."""
    return sorted(PLATFORMS)


def safe_margins_px(name: str, width: int, height: int) -> dict[str, int]:
    """Safe-zone margins in whole pixels for a frame of ``width`` x ``height``."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    safe = PLATFORMS[resolve_platform(name)].safe
    return {
        "top": round(safe.top * height),
        "bottom": round(safe.bottom * height),
        "left": round(safe.left * width),
        "right": round(safe.right * width),
    }


@dataclass(frozen=True)
class ExportPreset:
    """One encoder line plus the frame it targets (None dimensions keep the source's)."""

    name: str
    width: int | None
    height: int | None
    fps: float | None
    video_args: tuple[str, ...]
    audio_args: tuple[str, ...]
    platform: str | None
    copy_stream: bool = False


_H264_SLOW = ("-c:v", "libx264", "-preset", "slow", "-crf", "18", "-profile:v", "high", "-pix_fmt", "yuv420p")
_AAC_192 = ("-c:a", "aac", "-b:a", "192k", "-ar", "48000")
_AAC_128 = ("-c:a", "aac", "-b:a", "128k", "-ar", "48000")


def _social(crf: int = 20) -> tuple[str, ...]:
    return (
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
    )


PRESETS: dict[str, ExportPreset] = {
    "youtube": ExportPreset("youtube", 1920, 1080, None, _H264_SLOW, _AAC_192, "youtube"),
    "youtube4k": ExportPreset("youtube4k", 3840, 2160, None, _H264_SLOW, _AAC_192, "youtube"),
    "youtube-av1": ExportPreset(
        "youtube-av1",
        1920,
        1080,
        None,
        ("-c:v", "libsvtav1", "-preset", "8", "-crf", "28", "-pix_fmt", "yuv420p"),
        _AAC_192,
        "youtube",
    ),
    "reels": ExportPreset("reels", 1080, 1920, 30, _social(), _AAC_128, "reels"),
    "tiktok": ExportPreset("tiktok", 1080, 1920, 30, _social(), _AAC_128, "tiktok"),
    "shorts": ExportPreset("shorts", 1080, 1920, 30, _social(), _AAC_128, "shorts"),
    "linkedin": ExportPreset("linkedin", 1080, 1080, 30, _social(), _AAC_128, "linkedin"),
    "facebook": ExportPreset("facebook", 1920, 1080, 30, _social(21), _AAC_128, "facebook"),
    "x": ExportPreset("x", 1280, 720, 30, _social(22), ("-c:a", "aac", "-b:a", "128k", "-ar", "44100"), "x"),
    "h265": ExportPreset(
        "h265",
        None,
        None,
        None,
        ("-c:v", "libx265", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"),
        ("-c:a", "aac", "-b:a", "160k", "-ar", "48000"),
        None,
    ),
    "prores": ExportPreset(
        "prores",
        None,
        None,
        None,
        ("-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"),
        ("-c:a", "pcm_s16le", "-ar", "48000"),
        None,
    ),
    "copy": ExportPreset("copy", None, None, None, ("-c:v", "copy"), ("-c:a", "copy"), None, copy_stream=True),
}

PRESET_ALIASES: dict[str, str] = {**PLATFORM_ALIASES, "yt": "youtube"}


def get_preset(name: str) -> ExportPreset:
    """Export preset by name or platform alias; ValueError when unknown."""
    key = name.strip().lower()
    canonical = PRESET_ALIASES.get(key, key)
    preset = PRESETS.get(canonical)
    if preset is None:
        choices = ", ".join(sorted([*PRESETS, *PRESET_ALIASES]))
        raise ValueError(f"unknown export preset {name!r}; choices: {choices}")
    return preset


def list_presets() -> list[str]:
    """Canonical export preset names, sorted."""
    return sorted(PRESETS)
