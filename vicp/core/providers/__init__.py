"""Scored provider selection (7 dims) + decision audit trail."""

from vicp.core.providers.adapters import get_available, support_envelope
from vicp.core.providers.http_adapters import (
    HttpProviderAdapter,
    ProviderUnavailableError,
    elevenlabs_adapter,
    fal_adapter,
    openai_adapter,
)
from vicp.core.providers.selector import ProviderScore, ProviderSpec, find_fallback, normalize_context, select_provider

__all__ = [
    "HttpProviderAdapter",
    "ProviderScore",
    "ProviderSpec",
    "ProviderUnavailableError",
    "elevenlabs_adapter",
    "fal_adapter",
    "find_fallback",
    "get_available",
    "normalize_context",
    "openai_adapter",
    "select_provider",
    "support_envelope",
]
