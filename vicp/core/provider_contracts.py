"""Provider contracts (OpenMontage #59): typed model/pricing/capability contracts.

Each contract describes a provider family, its models, pricing and capability
tags. Contracts are data, not code: agents and the selector can inspect them
without importing provider SDKs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelContract:
    id: str
    capability: str
    cost_per_unit: float
    unit: str = "call"  # call | second | image | 1k_tokens
    max_duration_s: float | None = None
    max_resolution: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class ProviderContract:
    provider: str
    display_name: str
    requires_key: bool
    capabilities: tuple[str, ...]
    models: tuple[ModelContract, ...] = field(default_factory=tuple)
    base_url: str | None = None


CONTRACTS: dict[str, ProviderContract] = {
    "fal": ProviderContract(
        provider="fal",
        display_name="fal.ai",
        requires_key=True,
        capabilities=("video_gen", "image_gen"),
        models=(
            ModelContract("fal-ai/kling-video", "video_gen", 0.05, "second", 10, "1080p"),
            ModelContract("fal-ai/flux/schnell", "image_gen", 0.003, "image", None, "1024"),
        ),
        base_url="https://fal.run",
    ),
    "atlas": ProviderContract(
        provider="atlas",
        display_name="Atlas Cloud",
        requires_key=True,
        capabilities=("video_gen", "image_gen"),
        models=(
            ModelContract("seedance-2.0", "video_gen", 0.04, "second", 12, "1080p"),
            ModelContract("seedream-5.0", "image_gen", 0.02, "image", None, "2k"),
        ),
        base_url="https://api.atlascloud.ai",
    ),
    "kling": ProviderContract(
        provider="kling",
        display_name="Kling",
        requires_key=True,
        capabilities=("video_gen", "image_gen", "tts", "avatar", "lipsync"),
        models=(
            ModelContract("kling-v2", "video_gen", 0.06, "second", 10, "1080p"),
            ModelContract("kling-avatar", "avatar", 0.10, "second", 60, "1080p"),
        ),
    ),
    "heygen": ProviderContract(
        provider="heygen",
        display_name="HeyGen",
        requires_key=True,
        capabilities=("avatar", "tts", "translate", "video_gen"),
        models=(
            ModelContract("avatar-v", "avatar", 0.10, "second", 300, "1080p"),
            ModelContract("starfish-tts", "tts", 0.01, "1k_tokens"),
        ),
    ),
    "elevenlabs": ProviderContract(
        provider="elevenlabs",
        display_name="ElevenLabs",
        requires_key=True,
        capabilities=("tts", "sfx", "music"),
        models=(
            ModelContract("eleven_multilingual_v2", "tts", 0.03, "1k_tokens"),
            ModelContract("sound-effects-v2", "sfx", 0.01, "call"),
        ),
    ),
    "piper": ProviderContract(
        provider="piper",
        display_name="Piper (local)",
        requires_key=False,
        capabilities=("tts",),
        models=(ModelContract("piper-en", "tts", 0.0, "1k_tokens", notes="offline"),),
    ),
    "pexels": ProviderContract(
        provider="pexels",
        display_name="Pexels",
        requires_key=False,
        capabilities=("stock",),
        models=(ModelContract("pexels-video", "stock", 0.0, "call", notes="free license"),),
    ),
    "nasa": ProviderContract(
        provider="nasa",
        display_name="NASA",
        requires_key=False,
        capabilities=("stock",),
        models=(ModelContract("nasa-image", "stock", 0.0, "call", notes="public domain"),),
    ),
    "local_wan": ProviderContract(
        provider="local_wan",
        display_name="WAN (local GPU)",
        requires_key=False,
        capabilities=("video_gen",),
        models=(ModelContract("wan-2.2", "video_gen", 0.0, "second", 5, "720p", notes="local GPU"),),
    ),
}


def list_contracts() -> list[str]:
    return sorted(CONTRACTS)


def get_contract(provider: str) -> ProviderContract | None:
    return CONTRACTS.get(provider)


def contracts_for(capability: str) -> list[ProviderContract]:
    return [c for c in CONTRACTS.values() if capability in c.capabilities]


def cheapest(capability: str) -> ProviderContract | None:
    candidates = [c for c in contracts_for(capability) if c.models]
    if not candidates:
        return None
    return min(candidates, key=lambda c: min(m.cost_per_unit for m in c.models))


def to_dict(contract: ProviderContract) -> dict[str, Any]:
    return {
        "provider": contract.provider,
        "display_name": contract.display_name,
        "requires_key": contract.requires_key,
        "capabilities": list(contract.capabilities),
        "base_url": contract.base_url,
        "models": [
            {
                "id": m.id,
                "capability": m.capability,
                "cost_per_unit": m.cost_per_unit,
                "unit": m.unit,
                "max_duration_s": m.max_duration_s,
                "max_resolution": m.max_resolution,
                "notes": m.notes,
            }
            for m in contract.models
        ],
    }
