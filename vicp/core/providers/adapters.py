"""Provider adapters (OpenMontage-style): capabilities, cost, latency per provider.

Each adapter is a thin, typed descriptor; real HTTP calls live in engines and
in :mod:`vicp.core.providers.http_adapters`. ``env_key`` names the environment
variable holding a provider's API key -- the key value itself is never stored
on a spec, logged, or returned here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from vicp.core.providers.selector import ProviderSpec

# Video generation providers
VIDEO_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="fal",
        capabilities={"video_gen", "image_gen"},
        quality=0.85,
        cost_per_unit=0.05,
        latency_ms=30000,
        continuity=0.7,
        env_key="FAL_KEY",
        agent_skills=["fal"],
    ),
    ProviderSpec(
        name="atlas",
        capabilities={"video_gen", "image_gen"},
        quality=0.82,
        cost_per_unit=0.04,
        latency_ms=25000,
        continuity=0.7,
        env_key="ATLASCLOUD_API_KEY",
        agent_skills=["atlas"],
    ),
    ProviderSpec(
        name="kling",
        capabilities={"video_gen", "image_gen", "tts", "avatar", "lipsync"},
        quality=0.88,
        cost_per_unit=0.06,
        latency_ms=40000,
        continuity=0.8,
        env_key="KLING_API_KEY",
        agent_skills=["kling"],
    ),
    ProviderSpec(
        name="heygen",
        capabilities={"video_gen", "avatar", "tts", "translate"},
        quality=0.8,
        cost_per_unit=0.07,
        latency_ms=35000,
        continuity=0.75,
        env_key="HEYGEN_API_KEY",
        agent_skills=["heygen"],
    ),
    ProviderSpec(
        name="runway",
        capabilities={"video_gen"},
        quality=0.9,
        cost_per_unit=0.10,
        latency_ms=45000,
        continuity=0.85,
        env_key="RUNWAY_API_KEY",
        agent_skills=["runway"],
    ),
    ProviderSpec(
        name="ark",
        capabilities={"video_gen"},
        quality=0.86,
        cost_per_unit=0.05,
        latency_ms=30000,
        continuity=0.75,
        env_key="ARK_API_KEY",
        agent_skills=["ark"],
    ),
    ProviderSpec(
        name="veo",
        capabilities={"video_gen"},
        quality=0.91,
        cost_per_unit=0.12,
        latency_ms=60000,
        continuity=0.85,
        env_key="GOOGLE_API_KEY",
        agent_skills=["veo"],
    ),
    ProviderSpec(
        name="seedance",
        capabilities={"video_gen", "image_gen"},
        quality=0.89,
        cost_per_unit=0.06,
        latency_ms=45000,
        continuity=0.82,
        env_key="ARK_API_KEY",
        agent_skills=["seedance"],
    ),
    ProviderSpec(
        name="grok",
        capabilities={"video_gen", "image_gen"},
        quality=0.83,
        cost_per_unit=0.05,
        latency_ms=30000,
        continuity=0.72,
        env_key="XAI_API_KEY",
        agent_skills=["grok"],
    ),
    ProviderSpec(
        name="minimax",
        capabilities={"video_gen", "tts"},
        quality=0.87,
        cost_per_unit=0.05,
        latency_ms=35000,
        continuity=0.78,
        # Minimax is reached through the fal gateway here, so it shares FAL_KEY.
        env_key="FAL_KEY",
        agent_skills=["minimax"],
    ),
    ProviderSpec(
        name="higgsfield",
        capabilities={"video_gen"},
        quality=0.88,
        cost_per_unit=0.07,
        latency_ms=40000,
        continuity=0.8,
        # Higgsfield is reached through the fal gateway here, so it shares FAL_KEY.
        env_key="FAL_KEY",
        agent_skills=["higgsfield"],
    ),
    ProviderSpec(
        name="local_wan",
        capabilities={"video_gen"},
        quality=0.78,
        cost_per_unit=0.0,
        latency_ms=120000,
        continuity=0.7,
        env_key=None,
        agent_skills=["local_wan"],
    ),
]

# Image generation providers
IMAGE_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="fal_flux",
        capabilities={"image_gen"},
        quality=0.85,
        cost_per_unit=0.02,
        latency_ms=10000,
        continuity=0.6,
        env_key="FAL_KEY",
    ),
    ProviderSpec(
        name="atlas_seedream",
        capabilities={"image_gen"},
        quality=0.83,
        cost_per_unit=0.015,
        latency_ms=8000,
        continuity=0.6,
        env_key="ATLASCLOUD_API_KEY",
    ),
    ProviderSpec(
        name="openai_gpt_image",
        capabilities={"image_gen"},
        quality=0.9,
        cost_per_unit=0.04,
        latency_ms=15000,
        continuity=0.7,
        env_key="OPENAI_API_KEY",
    ),
    ProviderSpec(
        name="google_imagen",
        capabilities={"image_gen"},
        quality=0.87,
        cost_per_unit=0.03,
        latency_ms=12000,
        continuity=0.7,
        env_key="GOOGLE_API_KEY",
    ),
    ProviderSpec(
        name="fal_flux_pro",
        capabilities={"image_gen"},
        quality=0.88,
        cost_per_unit=0.04,
        latency_ms=12000,
        continuity=0.7,
        env_key="FAL_KEY",
    ),
    ProviderSpec(
        name="recraft",
        capabilities={"image_gen"},
        quality=0.86,
        cost_per_unit=0.03,
        latency_ms=10000,
        continuity=0.65,
        env_key="RECRAFT_API_KEY",
    ),
    ProviderSpec(
        name="local_diffusion",
        capabilities={"image_gen"},
        quality=0.8,
        cost_per_unit=0.0,
        latency_ms=20000,
        continuity=0.6,
        env_key=None,
    ),
]

# TTS providers
TTS_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="coqui",
        capabilities={"tts"},
        quality=0.75,
        cost_per_unit=0.0,
        latency_ms=5000,
        continuity=0.5,
        env_key=None,
    ),
    ProviderSpec(
        name="elevenlabs",
        capabilities={"tts", "sfx", "music"},
        quality=0.92,
        cost_per_unit=0.03,
        latency_ms=3000,
        continuity=0.8,
        env_key="ELEVENLABS_API_KEY",
    ),
    ProviderSpec(
        name="openai_tts",
        capabilities={"tts"},
        quality=0.85,
        cost_per_unit=0.02,
        latency_ms=4000,
        continuity=0.7,
        env_key="OPENAI_API_KEY",
    ),
    ProviderSpec(
        name="google_tts",
        capabilities={"tts"},
        quality=0.8,
        cost_per_unit=0.01,
        latency_ms=4000,
        continuity=0.7,
        env_key="GOOGLE_API_KEY",
    ),
    ProviderSpec(
        name="piper",
        capabilities={"tts"},
        quality=0.7,
        cost_per_unit=0.0,
        latency_ms=2000,
        continuity=0.5,
        env_key=None,
    ),
    ProviderSpec(
        name="azure_tts",
        capabilities={"tts"},
        quality=0.84,
        cost_per_unit=0.01,
        latency_ms=4000,
        continuity=0.7,
        env_key="AZURE_SPEECH_KEY",
    ),
    ProviderSpec(
        name="fish_audio",
        capabilities={"tts"},
        quality=0.86,
        cost_per_unit=0.02,
        latency_ms=5000,
        continuity=0.72,
        env_key="FISH_AUDIO_API_KEY",
    ),
    ProviderSpec(
        name="dashscope_tts",
        capabilities={"tts"},
        quality=0.82,
        cost_per_unit=0.01,
        latency_ms=4000,
        continuity=0.7,
        env_key="DASHSCOPE_API_KEY",
    ),
]

# Music providers
MUSIC_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="suno",
        capabilities={"music"},
        quality=0.9,
        cost_per_unit=0.05,
        latency_ms=60000,
        continuity=0.8,
        env_key="SUNO_API_KEY",
    ),
    ProviderSpec(
        name="elevenlabs_music",
        capabilities={"music"},
        quality=0.88,
        cost_per_unit=0.04,
        latency_ms=30000,
        continuity=0.75,
        env_key="ELEVENLABS_API_KEY",
    ),
]

# Stock footage providers
STOCK_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="pexels",
        capabilities={"stock"},
        quality=0.7,
        cost_per_unit=0.0,
        latency_ms=2000,
        continuity=0.5,
        env_key="PEXELS_API_KEY",
    ),
    ProviderSpec(
        name="pixabay",
        capabilities={"stock"},
        quality=0.68,
        cost_per_unit=0.0,
        latency_ms=2000,
        continuity=0.5,
        env_key="PIXABAY_API_KEY",
    ),
    ProviderSpec(
        name="unsplash",
        capabilities={"stock"},
        quality=0.72,
        cost_per_unit=0.0,
        latency_ms=2000,
        continuity=0.5,
        env_key="UNSPLASH_ACCESS_KEY",
    ),
    ProviderSpec(
        name="archive_org",
        capabilities={"stock"},
        quality=0.6,
        cost_per_unit=0.0,
        latency_ms=3000,
        continuity=0.4,
        env_key=None,
    ),
    ProviderSpec(
        name="nasa",
        capabilities={"stock"},
        quality=0.75,
        cost_per_unit=0.0,
        latency_ms=3000,
        continuity=0.5,
        env_key=None,
    ),
    ProviderSpec(
        name="wikimedia",
        capabilities={"stock"},
        quality=0.65,
        cost_per_unit=0.0,
        latency_ms=3000,
        continuity=0.4,
        env_key=None,
    ),
]


def all_providers() -> list[ProviderSpec]:
    return VIDEO_PROVIDERS + IMAGE_PROVIDERS + TTS_PROVIDERS + MUSIC_PROVIDERS + STOCK_PROVIDERS


def providers_for(capability: str) -> list[ProviderSpec]:
    return [p for p in all_providers() if capability in p.capabilities]


def support_envelope() -> dict[str, list[str]]:
    """Capability -> provider names, from the existing catalog.

    Keys are sorted; names within each capability keep catalog order.
    """
    envelope: dict[str, list[str]] = {}
    for spec in all_providers():
        for capability in sorted(spec.capabilities):
            envelope.setdefault(capability, []).append(spec.name)
    return {capability: envelope[capability] for capability in sorted(envelope)}


def get_available(capability: str, *, env: Mapping[str, str] | None = None) -> list[ProviderSpec]:
    """Providers for ``capability`` usable with the given environment.

    Keyless specs (``env_key is None``) are always available; keyed specs need
    their env var present with a non-empty value. ``env=None`` reads
    ``os.environ`` at call time -- never at import time. Only the presence of
    a key is checked; key values are never returned or logged.
    """
    available_env: Mapping[str, str] = os.environ if env is None else env
    return [spec for spec in providers_for(capability) if spec.env_key is None or bool(available_env.get(spec.env_key))]
