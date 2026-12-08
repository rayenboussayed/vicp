"""HTTP client layer for the provider catalog (OpenMontage #51/#53/#54).

The adapters in :mod:`vicp.core.providers.adapters` describe *what* each provider can
do; this module is the thin, typed transport behind them: build a request for one
provider/capability pair, POST it as JSON, and normalise whatever the provider sends
back into ``{asset_url | audio_url | text, meta}``.

Nothing here touches the network on import, and :class:`ProviderClient` takes an
``httpx`` transport, so every path runs offline in tests::

    client = ProviderClient(transport=httpx.MockTransport(handler))
    client.post(build_request("openai", "tts", {"input": "hi"}, api_key="sk-test"))

API keys live only in request headers: they are never logged, and error messages
redact them from response bodies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

# Default base URLs per provider (no trailing slash); override with ProviderClient(base_urls=...).
FAL_BASE_URL = "https://fal.run"
ELEVENLABS_BASE_URL = "https://api.elevenlabs.io"
OPENAI_BASE_URL = "https://api.openai.com"

PROVIDER_BASE_URLS: dict[str, str] = {
    "fal": FAL_BASE_URL,
    "elevenlabs": ELEVENLABS_BASE_URL,
    "openai": OPENAI_BASE_URL,
}

# Endpoint path per (provider, capability); the same pairs the adapters declare.
PROVIDER_ENDPOINTS: dict[tuple[str, str], str] = {
    ("fal", "video_gen"): "/fal-ai/kling-video",
    ("fal", "image_gen"): "/fal-ai/flux/schnell",
    ("elevenlabs", "tts"): "/v1/text-to-speech",
    ("elevenlabs", "music"): "/v1/music",
    ("elevenlabs", "sfx"): "/v1/sound-generation",
    ("openai", "tts"): "/v1/audio/speech",
    ("openai", "image_gen"): "/v1/images/generations",
}

# Header name and value prefix carrying the key, per provider.
_AUTH_HEADERS: dict[str, tuple[str, str]] = {
    "fal": ("Authorization", "Key "),
    "elevenlabs": ("xi-api-key", ""),
    "openai": ("Authorization", "Bearer "),
}
_SECRET_HEADER_NAMES = frozenset({"authorization", "xi-api-key"})
_AUDIO_CAPABILITIES = frozenset({"tts", "music", "sfx"})

# Where a provider's asset reference hides, best key first, per capability.
_URL_KEYS: dict[str, tuple[str, ...]] = {
    "video_gen": ("video", "video_url", "url", "output"),
    "image_gen": ("images", "image", "image_url", "data", "url", "output"),
    "tts": ("audio_url", "audio", "url", "output"),
    "music": ("audio_url", "audio", "url", "output"),
    "sfx": ("audio_url", "audio", "url", "output"),
}
# Scalar response fields copied into meta when present (booleans are skipped).
_META_KEYS = ("request_id", "id", "model", "content_type", "duration", "output_format", "seed", "created")
_MAX_ERROR_BODY = 2000


@dataclass
class ProviderRequest:
    """One provider call: who, which capability, the JSON body and extra headers.

    ``headers`` is left out of ``repr`` so a request can be logged without its key.
    """

    provider: str
    capability: str
    payload: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict, repr=False)


def _endpoint(provider: str, capability: str) -> str:
    """Path for a provider/capability pair; ``ValueError`` when the pair is unknown."""
    endpoint = PROVIDER_ENDPOINTS.get((provider, capability))
    if endpoint is not None:
        return endpoint
    if provider not in PROVIDER_BASE_URLS:
        raise ValueError(f"unknown provider: {provider!r}")
    raise ValueError(f"provider {provider!r} does not support capability {capability!r}")


def build_request(
    provider: str,
    capability: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
) -> ProviderRequest:
    """Build a request for ``provider``/``capability``, adding the auth header when a key is given.

    ``payload`` is copied. Unknown providers (or unsupported capabilities) raise ``ValueError``.
    """
    _endpoint(provider, capability)
    headers: dict[str, str] = {}
    if api_key:
        name, prefix = _AUTH_HEADERS[provider]
        headers[name] = f"{prefix}{api_key}"
    return ProviderRequest(provider=provider, capability=capability, payload=dict(payload), headers=headers)


def _nested_url(value: Any) -> str | None:
    """First non-empty URL inside a string, ``{"url": ...}`` mapping or list of those."""
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        for key in ("url", "audio_url", "video_url"):
            nested = value.get(key)
            if isinstance(nested, str) and nested:
                return nested
        return None
    if isinstance(value, list):
        for item in value:
            nested = _nested_url(item)
            if nested:
                return nested
    return None


def _find_url(data: dict[str, Any], capability: str) -> str | None:
    for key in _URL_KEYS[capability]:
        if key in data:
            url = _nested_url(data[key])
            if url:
                return url
    return None


def _meta(provider: str, capability: str, data: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {"provider": provider, "capability": capability}
    for key in _META_KEYS:
        value = data.get(key)
        if isinstance(value, str | int | float) and not isinstance(value, bool):
            meta[key] = value
    return meta


def parse_response(provider: str, capability: str, data: dict[str, Any]) -> dict[str, Any]:
    """Normalise a provider response to ``{asset_url | audio_url | text, meta}``.

    Audio capabilities yield ``audio_url`` and visual ones ``asset_url``; both are omitted
    when the response carries no URL (never raising on a missing key). A string ``text``
    field and a few scalar metadata fields are carried through when present.
    """
    _endpoint(provider, capability)
    result: dict[str, Any] = {"meta": _meta(provider, capability, data)}
    url = _find_url(data, capability)
    if url:
        result["audio_url" if capability in _AUDIO_CAPABILITIES else "asset_url"] = url
    text = data.get("text")
    if isinstance(text, str) and text:
        result["text"] = text
    return result


def _redact(text: str, headers: dict[str, str]) -> str:
    """Remove every credential carried in ``headers`` from ``text`` (error bodies may echo it)."""
    redacted = text
    for name, value in headers.items():
        if name.lower() not in _SECRET_HEADER_NAMES or not value:
            continue
        for secret in (value, value.split(" ", 1)[-1]):
            if secret:
                redacted = redacted.replace(secret, "[redacted]")
    return redacted


class ProviderClient:
    """Synchronous JSON client over the provider catalog.

    ``transport`` injects an ``httpx`` transport (tests use ``httpx.MockTransport``) so
    no test needs a key or the network; ``timeout`` is the per-request timeout in
    seconds. HTTP errors raise ``RuntimeError`` with the status and (redacted) body;
    transport failures such as ``httpx.TimeoutException`` propagate unchanged.
    """

    def __init__(
        self,
        base_urls: dict[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._base_urls = {**PROVIDER_BASE_URLS, **(base_urls or {})}
        self._transport = transport
        self._timeout = timeout

    def post(self, req: ProviderRequest) -> dict[str, Any]:
        """POST ``req`` as JSON to its provider endpoint and return the parsed response."""
        base = self._base_urls.get(req.provider)
        if base is None:
            raise ValueError(f"unknown provider: {req.provider!r}")
        url = base.rstrip("/") + _endpoint(req.provider, req.capability)
        with httpx.Client(transport=self._transport, timeout=self._timeout) as http:
            response = http.post(url, json=req.payload, headers=req.headers)
        if response.is_error:
            body = _redact(response.text, req.headers)[:_MAX_ERROR_BODY]
            raise RuntimeError(f"HTTP {response.status_code} from {req.provider} ({req.capability}): {body}")
        try:
            raw: Any = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"HTTP {response.status_code} from {req.provider} ({req.capability}): response is not JSON"
            ) from exc
        data = {str(key): value for key, value in raw.items()} if isinstance(raw, dict) else {"data": raw}
        return parse_response(req.provider, req.capability, data)
