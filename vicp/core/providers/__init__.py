"""Scored provider selection (7 dims) + decision audit trail."""

from vicp.core.providers.adapters import get_available, support_envelope
from vicp.core.providers.http_adapters import (
    HttpProviderAdapter,
    ProviderUnavailableError,
    elevenlabs_adapter,
    elevenlabs_tts_path,
    elevenlabs_tts_payload,
    fal_adapter,
    fal_poll,
    fal_result,
    fal_result_path,
    fal_status_path,
    fal_submit,
    fal_submit_path,
    fal_submit_payload,
    openai_adapter,
    openai_tts_path,
    openai_tts_payload,
)
from vicp.core.providers.selector import ProviderScore, ProviderSpec, find_fallback, normalize_context, select_provider

__all__ = [
    "HttpProviderAdapter",
    "ProviderScore",
    "ProviderSpec",
    "ProviderUnavailableError",
    "elevenlabs_adapter",
    "elevenlabs_tts_path",
    "elevenlabs_tts_payload",
    "fal_adapter",
    "fal_poll",
    "fal_result",
    "fal_result_path",
    "fal_status_path",
    "fal_submit",
    "fal_submit_path",
    "fal_submit_payload",
    "find_fallback",
    "get_available",
    "normalize_context",
    "openai_adapter",
    "openai_tts_path",
    "openai_tts_payload",
    "select_provider",
    "support_envelope",
]
