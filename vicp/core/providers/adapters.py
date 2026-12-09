"""Provider adapters (OpenMontage-style): capabilities, cost, latency per provider.

Each adapter is a thin, typed descriptor; real HTTP calls live in engines.
"""

from __future__ import annotations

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
        agent_skills=["fal"],
    ),
    ProviderSpec(
        name="atlas",
        capabilities={"video_gen", "image_gen"},
        quality=0.82,
        cost_per_unit=0.04,
        latency_ms=25000,
        continuity=0.7,
        agent_skills=["atlas"],
    ),
    ProviderSpec(
        name="kling",
        capabilities={"video_gen", "image_gen", "tts", "avatar", "lipsync"},
        quality=0.88,
        cost_per_unit=0.06,
        latency_ms=40000,
        continuity=0.8,
        agent_skills=["kling"],
    ),
    ProviderSpec(
        name="heygen",
        capabilities={"video_gen", "avatar", "tts", "translate"},
        quality=0.8,
        cost_per_unit=0.07,
        latency_ms=35000,
        continuity=0.75,
        agent_skills=["heygen"],
    ),
    ProviderSpec(
        name="runway",
        capabilities={"video_gen"},
        quality=0.9,
        cost_per_unit=0.10,
        latency_ms=45000,
        continuity=0.85,
        agent_skills=["runway"],
    ),
    ProviderSpec(
        name="ark",
        capabilities={"video_gen"},
        quality=0.86,
        cost_per_unit=0.05,
        latency_ms=30000,
        continuity=0.75,
        agent_skills=["ark"],
    ),
    ProviderSpec(
        name="veo",
        capabilities={"video_gen"},
        quality=0.91,
        cost_per_unit=0.12,
        latency_ms=60000,
        continuity=0.85,
        agent_skills=["veo"],
    ),
    ProviderSpec(
        name="seedance",
        capabilities={"video_gen", "image_gen"},
        quality=0.89,
        cost_per_unit=0.06,
        latency_ms=45000,
        continuity=0.82,
        agent_skills=["seedance"],
    ),
    ProviderSpec(
        name="grok",
        capabilities={"video_gen", "image_gen"},
        quality=0.83,
        cost_per_unit=0.05,
        latency_ms=30000,
        continuity=0.72,
        agent_skills=["grok"],
    ),
    ProviderSpec(
        name="minimax",
        capabilities={"video_gen", "tts"},
        quality=0.87,
        cost_per_unit=0.05,
        latency_ms=35000,
        continuity=0.78,
        agent_skills=["minimax"],
    ),
    ProviderSpec(
        name="higgsfield",
        capabilities={"video_gen"},
        quality=0.88,
        cost_per_unit=0.07,
        latency_ms=40000,
        continuity=0.8,
        agent_skills=["higgsfield"],
    ),
    ProviderSpec(
        name="luma",
        capabilities={"video_gen"},
        quality=0.88,
        cost_per_unit=0.08,
        latency_ms=40000,
        continuity=0.8,
        agent_skills=["luma"],
    ),
    ProviderSpec(
        name="pika",
        capabilities={"video_gen"},
        quality=0.86,
        cost_per_unit=0.06,
        latency_ms=45000,
        continuity=0.78,
        agent_skills=["pika"],
    ),
    ProviderSpec(
        name="sora",
        capabilities={"video_gen"},
        quality=0.92,
        cost_per_unit=0.12,
        latency_ms=60000,
        continuity=0.86,
        agent_skills=["sora"],
    ),
    ProviderSpec(
        name="vidu",
        capabilities={"video_gen"},
        quality=0.85,
        cost_per_unit=0.05,
        latency_ms=45000,
        continuity=0.76,
        agent_skills=["vidu"],
    ),
    ProviderSpec(
        name="hunyuan",
        capabilities={"video_gen"},
        quality=0.86,
        cost_per_unit=0.04,
        latency_ms=60000,
        continuity=0.78,
        agent_skills=["hunyuan"],
    ),
    ProviderSpec(
        name="cogvideo",
        capabilities={"video_gen"},
        quality=0.8,
        cost_per_unit=0.03,
        latency_ms=60000,
        continuity=0.7,
        agent_skills=["cogvideo"],
    ),
    ProviderSpec(
        name="ltx",
        capabilities={"video_gen"},
        quality=0.84,
        cost_per_unit=0.04,
        latency_ms=50000,
        continuity=0.72,
        agent_skills=["ltx"],
    ),
    ProviderSpec(
        name="mochi",
        capabilities={"video_gen"},
        quality=0.82,
        cost_per_unit=0.05,
        latency_ms=60000,
        continuity=0.75,
        agent_skills=["mochi"],
    ),
    ProviderSpec(
        name="wan",
        capabilities={"video_gen"},
        quality=0.84,
        cost_per_unit=0.03,
        latency_ms=60000,
        continuity=0.76,
        agent_skills=["wan"],
    ),
    ProviderSpec(
        name="local_wan",
        capabilities={"video_gen"},
        quality=0.78,
        cost_per_unit=0.0,
        latency_ms=120000,
        continuity=0.7,
        agent_skills=["local_wan"],
    ),
]

# Image generation providers
IMAGE_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="fal_flux", capabilities={"image_gen"}, quality=0.85, cost_per_unit=0.02, latency_ms=10000, continuity=0.6
    ),
    ProviderSpec(
        name="atlas_seedream",
        capabilities={"image_gen"},
        quality=0.83,
        cost_per_unit=0.015,
        latency_ms=8000,
        continuity=0.6,
    ),
    ProviderSpec(
        name="openai_gpt_image",
        capabilities={"image_gen"},
        quality=0.9,
        cost_per_unit=0.04,
        latency_ms=15000,
        continuity=0.7,
    ),
    ProviderSpec(
        name="google_imagen",
        capabilities={"image_gen"},
        quality=0.87,
        cost_per_unit=0.03,
        latency_ms=12000,
        continuity=0.7,
    ),
    ProviderSpec(
        name="fal_flux_pro",
        capabilities={"image_gen"},
        quality=0.88,
        cost_per_unit=0.04,
        latency_ms=12000,
        continuity=0.7,
    ),
    ProviderSpec(
        name="recraft", capabilities={"image_gen"}, quality=0.86, cost_per_unit=0.03, latency_ms=10000, continuity=0.65
    ),
    ProviderSpec(
        name="local_diffusion",
        capabilities={"image_gen"},
        quality=0.8,
        cost_per_unit=0.0,
        latency_ms=20000,
        continuity=0.6,
    ),
    ProviderSpec(
        name="bfl_flux",
        capabilities={"image_gen"},
        quality=0.89,
        cost_per_unit=0.04,
        latency_ms=9000,
        continuity=0.68,
    ),
    ProviderSpec(
        name="grok_imagine",
        capabilities={"image_gen"},
        quality=0.84,
        cost_per_unit=0.03,
        latency_ms=9000,
        continuity=0.65,
    ),
    ProviderSpec(
        name="nano_banana",
        capabilities={"image_gen"},
        quality=0.91,
        cost_per_unit=0.04,
        latency_ms=11000,
        continuity=0.78,
    ),
    ProviderSpec(
        name="ideogram_v3",
        capabilities={"image_gen"},
        quality=0.87,
        cost_per_unit=0.03,
        latency_ms=10000,
        continuity=0.66,
    ),
    ProviderSpec(
        name="qwen_image",
        capabilities={"image_gen"},
        quality=0.85,
        cost_per_unit=0.02,
        latency_ms=9000,
        continuity=0.65,
    ),
    ProviderSpec(
        name="luma_photon",
        capabilities={"image_gen"},
        quality=0.84,
        cost_per_unit=0.025,
        latency_ms=8000,
        continuity=0.64,
    ),
    ProviderSpec(
        name="stability_sd3",
        capabilities={"image_gen"},
        quality=0.82,
        cost_per_unit=0.02,
        latency_ms=9000,
        continuity=0.6,
    ),
    ProviderSpec(
        name="hidream_i1",
        capabilities={"image_gen"},
        quality=0.86,
        cost_per_unit=0.025,
        latency_ms=12000,
        continuity=0.66,
    ),
]

# TTS providers
TTS_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(name="coqui", capabilities={"tts"}, quality=0.75, cost_per_unit=0.0, latency_ms=5000, continuity=0.5),
    ProviderSpec(
        name="elevenlabs",
        capabilities={"tts", "sfx", "music"},
        quality=0.92,
        cost_per_unit=0.03,
        latency_ms=3000,
        continuity=0.8,
    ),
    ProviderSpec(
        name="openai_tts", capabilities={"tts"}, quality=0.85, cost_per_unit=0.02, latency_ms=4000, continuity=0.7
    ),
    ProviderSpec(
        name="google_tts", capabilities={"tts"}, quality=0.8, cost_per_unit=0.01, latency_ms=4000, continuity=0.7
    ),
    ProviderSpec(name="piper", capabilities={"tts"}, quality=0.7, cost_per_unit=0.0, latency_ms=2000, continuity=0.5),
    ProviderSpec(
        name="azure_tts", capabilities={"tts"}, quality=0.84, cost_per_unit=0.01, latency_ms=4000, continuity=0.7
    ),
    ProviderSpec(
        name="fish_audio", capabilities={"tts"}, quality=0.86, cost_per_unit=0.02, latency_ms=5000, continuity=0.72
    ),
    ProviderSpec(
        name="dashscope_tts", capabilities={"tts"}, quality=0.82, cost_per_unit=0.01, latency_ms=4000, continuity=0.7
    ),
    ProviderSpec(
        name="cartesia", capabilities={"tts"}, quality=0.9, cost_per_unit=0.03, latency_ms=2000, continuity=0.78
    ),
    ProviderSpec(
        name="playht", capabilities={"tts"}, quality=0.85, cost_per_unit=0.02, latency_ms=2500, continuity=0.72
    ),
    ProviderSpec(
        name="amazon_polly", capabilities={"tts"}, quality=0.82, cost_per_unit=0.01, latency_ms=3000, continuity=0.7
    ),
    ProviderSpec(name="kokoro", capabilities={"tts"}, quality=0.78, cost_per_unit=0.0, latency_ms=1500, continuity=0.6),
]

# Music providers
MUSIC_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="suno", capabilities={"music"}, quality=0.9, cost_per_unit=0.05, latency_ms=60000, continuity=0.8
    ),
    ProviderSpec(
        name="elevenlabs_music",
        capabilities={"music"},
        quality=0.88,
        cost_per_unit=0.04,
        latency_ms=30000,
        continuity=0.75,
    ),
    ProviderSpec(
        name="mureka", capabilities={"music"}, quality=0.84, cost_per_unit=0.03, latency_ms=45000, continuity=0.7
    ),
    ProviderSpec(
        name="local_musicgen", capabilities={"music"}, quality=0.75, cost_per_unit=0.0, latency_ms=60000, continuity=0.6
    ),
    ProviderSpec(
        name="stable_audio",
        capabilities={"music", "sfx"},
        quality=0.86,
        cost_per_unit=0.03,
        latency_ms=25000,
        continuity=0.7,
    ),
    ProviderSpec(
        name="lyria", capabilities={"music"}, quality=0.89, cost_per_unit=0.04, latency_ms=20000, continuity=0.72
    ),
]

# Stock footage providers
STOCK_PROVIDERS: list[ProviderSpec] = [
    ProviderSpec(
        name="pexels", capabilities={"stock"}, quality=0.7, cost_per_unit=0.0, latency_ms=2000, continuity=0.5
    ),
    ProviderSpec(
        name="pixabay", capabilities={"stock"}, quality=0.68, cost_per_unit=0.0, latency_ms=2000, continuity=0.5
    ),
    ProviderSpec(
        name="unsplash", capabilities={"stock"}, quality=0.72, cost_per_unit=0.0, latency_ms=2000, continuity=0.5
    ),
    ProviderSpec(
        name="archive_org", capabilities={"stock"}, quality=0.6, cost_per_unit=0.0, latency_ms=3000, continuity=0.4
    ),
    ProviderSpec(name="nasa", capabilities={"stock"}, quality=0.75, cost_per_unit=0.0, latency_ms=3000, continuity=0.5),
    ProviderSpec(
        name="wikimedia", capabilities={"stock"}, quality=0.65, cost_per_unit=0.0, latency_ms=3000, continuity=0.4
    ),
    ProviderSpec(
        name="openverse", capabilities={"stock"}, quality=0.64, cost_per_unit=0.0, latency_ms=3000, continuity=0.4
    ),
    ProviderSpec(
        name="mixkit", capabilities={"stock"}, quality=0.66, cost_per_unit=0.0, latency_ms=3000, continuity=0.45
    ),
    ProviderSpec(
        name="coverr", capabilities={"stock"}, quality=0.67, cost_per_unit=0.0, latency_ms=3000, continuity=0.45
    ),
]


def all_providers() -> list[ProviderSpec]:
    return VIDEO_PROVIDERS + IMAGE_PROVIDERS + TTS_PROVIDERS + MUSIC_PROVIDERS + STOCK_PROVIDERS


def providers_for(capability: str) -> list[ProviderSpec]:
    return [p for p in all_providers() if capability in p.capabilities]
