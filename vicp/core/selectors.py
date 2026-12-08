"""Provider selectors with fallback chains (OpenMontage-style).

A capability (``tts``, ``image``, ``video``, ``music``, ``stock`` ...) maps to
an ordered list of provider names. :func:`select` picks the best available
provider honouring an optional user preference; :func:`find_fallback` walks the
chain when the current provider becomes unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vicp.core.providers.adapters import (
    IMAGE_PROVIDERS,
    MUSIC_PROVIDERS,
    STOCK_PROVIDERS,
    TTS_PROVIDERS,
    VIDEO_PROVIDERS,
)


@dataclass
class FallbackChain:
    """Ordered fallback chain for one capability."""

    capability: str
    providers: list[str] = field(default_factory=list)


def _names(providers: list[Any]) -> list[str]:
    return [str(p.name) for p in providers]


FALLBACKS: dict[str, FallbackChain] = {
    "tts": FallbackChain("tts", _names(TTS_PROVIDERS)),
    "image": FallbackChain("image", _names(IMAGE_PROVIDERS)),
    "video": FallbackChain("video", _names(VIDEO_PROVIDERS)),
    "music": FallbackChain("music", _names(MUSIC_PROVIDERS)),
    "stock": FallbackChain("stock", _names(STOCK_PROVIDERS)),
}


def select(
    capability: str,
    available: list[str],
    *,
    user_pref: str | None = None,
) -> str | None:
    """Return the best available provider for ``capability``.

    ``user_pref`` wins when it is available; otherwise the first provider in the
    capability's fallback chain that is available is returned. ``None`` when no
    candidate is available.
    """
    available_set = set(available)
    if user_pref is not None and user_pref in available_set:
        return user_pref
    chain = FALLBACKS.get(capability)
    if chain is None:
        return None
    for provider in chain.providers:
        if provider in available_set:
            return provider
    return None


def find_fallback(
    capability: str,
    current: str,
    available: list[str],
) -> str | None:
    """Return the next available provider after ``current`` in the chain."""
    chain = FALLBACKS.get(capability)
    if chain is None:
        return None
    available_set = set(available)
    try:
        start = chain.providers.index(current) + 1
    except ValueError:
        return None
    for provider in chain.providers[start:]:
        if provider in available_set:
            return provider
    return None


def register(capability: str, providers: list[str]) -> None:
    """Add or replace the fallback chain for ``capability``."""
    FALLBACKS[capability] = FallbackChain(capability, list(providers))


def list_capabilities() -> list[str]:
    """Return the sorted list of registered capabilities."""
    return sorted(FALLBACKS)
