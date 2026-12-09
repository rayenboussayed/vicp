"""Provider contracts (OpenMontage #59): typed model/pricing/capability contracts.

Each contract describes a provider family, its models, pricing and capability
tags. Contracts are data, not code: agents and the selector can inspect them
without importing provider SDKs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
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

# Every capability string declared by the shipped contracts; a catalog may not invent new ones.
KNOWN_CAPABILITIES: frozenset[str] = frozenset(
    {capability for contract in CONTRACTS.values() for capability in contract.capabilities}
    | {model.capability for contract in CONTRACTS.values() for model in contract.models}
)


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


def _parse_model(provider: str, model_id: Any, spec: Any) -> ModelContract:
    """Validate one catalog model entry and turn it into a ModelContract (raises ValueError)."""
    if not isinstance(model_id, str) or not model_id:
        raise ValueError(f"{provider}: model ids must be non-empty strings")
    label = f"{provider}/{model_id}"
    if not isinstance(spec, dict):
        raise ValueError(f"{label}: model entry must be an object")
    price = spec.get("unit_price_usd")
    if isinstance(price, bool) or not isinstance(price, (int, float)):
        raise ValueError(f"{label}: unit_price_usd must be a number")
    price_usd = float(price)
    if not math.isfinite(price_usd) or price_usd < 0:
        raise ValueError(f"{label}: unit_price_usd must be finite and >= 0")
    capabilities = spec.get("capabilities")
    if not isinstance(capabilities, list) or not capabilities:
        raise ValueError(f"{label}: capabilities must be a non-empty list")
    capability = capabilities[0]
    if not isinstance(capability, str) or capability not in KNOWN_CAPABILITIES:
        raise ValueError(f"{label}: unknown capability {capability!r}")
    for extra in capabilities[1:]:
        if not isinstance(extra, str) or extra not in KNOWN_CAPABILITIES:
            raise ValueError(f"{label}: unknown capability {extra!r}")
    return ModelContract(id=model_id, capability=capability, cost_per_unit=price_usd)


def refresh(source: dict[str, Any]) -> dict[str, Any]:
    """Merge a catalog document into CONTRACTS and report what changed.

    Catalog shape::

        {"providers": {name: {"models": {model_id: {"unit_price_usd": 1.0,
                                                   "capabilities": ["video_gen"]}}}}}

    Merge policy: the source wins per model - its price and primary capability
    replace the stored ones - while models absent from the source are kept, so
    a partial catalog (one provider, a price sheet) can never delete a
    contract. Provider-level metadata of a known provider is untouched; an
    unknown provider is added minimally (its name as display name, no key
    required, capabilities derived from its models). A ModelContract holds one
    capability, so when the catalog lists several the first is stored after
    all of them are validated. Invalid entries go to ``errors`` and are never
    applied.

    Returns ``{"providers": int, "models_added": int, "models_updated": int,
    "errors": [str, ...]}``: ``providers`` counts the provider entries processed
    from the source, and ``models_updated`` counts only models whose price or
    capability actually changed, so refreshing an unchanged catalog is a no-op.
    """
    report: dict[str, Any] = {"providers": 0, "models_added": 0, "models_updated": 0, "errors": []}
    errors: list[str] = report["errors"]
    providers = source.get("providers") if isinstance(source, dict) else None
    if not isinstance(providers, dict):
        errors.append("catalog: 'providers' must be an object")
        return report
    for name, entry in providers.items():
        if not isinstance(name, str) or not name:
            errors.append("catalog: provider names must be non-empty strings")
            continue
        if not isinstance(entry, dict):
            errors.append(f"{name}: provider entry must be an object")
            continue
        models = entry.get("models", {})
        if not isinstance(models, dict):
            errors.append(f"{name}: 'models' must be an object")
            continue
        report["providers"] += 1
        known = CONTRACTS.get(name)
        merged: list[ModelContract] = list(known.models) if known is not None else []
        positions = {model.id: index for index, model in enumerate(merged)}
        for model_id, spec in models.items():
            try:
                parsed = _parse_model(name, model_id, spec)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            index = positions.get(parsed.id)
            if index is None:
                positions[parsed.id] = len(merged)
                merged.append(parsed)
                report["models_added"] += 1
                continue
            current = merged[index]
            if (current.capability, current.cost_per_unit) != (parsed.capability, parsed.cost_per_unit):
                merged[index] = replace(current, capability=parsed.capability, cost_per_unit=parsed.cost_per_unit)
                report["models_updated"] += 1
        merged_models = tuple(merged)
        if known is None:
            CONTRACTS[name] = ProviderContract(
                provider=name,
                display_name=name,
                requires_key=False,
                capabilities=tuple(sorted({model.capability for model in merged_models})),
                models=merged_models,
            )
        elif merged_models != known.models:
            CONTRACTS[name] = replace(known, models=merged_models)
    return report


def load_catalog(path: str) -> dict[str, Any]:
    """Read a JSON catalog document from ``path``.

    Raises ValueError for an unreadable file, invalid JSON, a document that is
    not a JSON object, or one without a ``providers`` object.
    """
    try:
        document: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read catalog {path!r}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"catalog {path!r} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"catalog {path!r} must contain a JSON object")
    if not isinstance(document.get("providers"), dict):
        raise ValueError(f"catalog {path!r} must contain a 'providers' object")
    return document


def to_catalog() -> dict[str, Any]:
    """Serialise the current contracts in the catalog shape refresh() reads."""
    return {
        "providers": {
            name: {
                "models": {
                    model.id: {"unit_price_usd": model.cost_per_unit, "capabilities": [model.capability]}
                    for model in contract.models
                }
            }
            for name, contract in CONTRACTS.items()
        }
    }
