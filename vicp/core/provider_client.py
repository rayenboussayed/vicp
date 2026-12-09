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

Each provider declares its base URL, auth header and the explicit response paths its
task envelopes use; ``docs/PROVIDERS.md`` (section 2.7) documents the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx

# Default base URLs per provider (no trailing slash); override with ProviderClient(base_urls=...).
FAL_BASE_URL = "https://fal.run"
ELEVENLABS_BASE_URL = "https://api.elevenlabs.io"
OPENAI_BASE_URL = "https://api.openai.com"
KLING_BASE_URL = "https://api.klingai.com"
# Volcengine Ark serves the Seedance video models.
ARK_BASE_URL = "https://ark.cn-beijing.volces.com"
RUNWAY_BASE_URL = "https://api.dev.runwayml.com"
# Gemini API platform, which serves Veo video generation.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
XAI_BASE_URL = "https://api.x.ai"
HEYGEN_BASE_URL = "https://api.heygen.com"
MUREKA_BASE_URL = "https://api.mureka.ai"
LUMA_BASE_URL = "https://api.lumalabs.ai"
PIKA_BASE_URL = "https://api.dev.pika.art"
IDEOGRAM_BASE_URL = "https://api.ideogram.ai"
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com"
ASSEMBLYAI_BASE_URL = "https://api.assemblyai.com"
VIDU_BASE_URL = "https://api.vidu.com"
# Zhipu's open platform serves the CogVideo models.
BIGMODEL_BASE_URL = "https://open.bigmodel.cn"
# Tencent Cloud TokenHub serves Hunyuan video with a plain bearer key (the legacy
# hunyuan.tencentcloudapi.com API signs every request with TC3 instead).
HUNYUAN_BASE_URL = "https://tokenhub-intl.tencentcloudmaas.com"
HIGGSFIELD_BASE_URL = "https://api.higgsfield.ai"
LTX_BASE_URL = "https://api.ltx.io"

PROVIDER_BASE_URLS: dict[str, str] = {
    "fal": FAL_BASE_URL,
    "elevenlabs": ELEVENLABS_BASE_URL,
    "openai": OPENAI_BASE_URL,
    "kling": KLING_BASE_URL,
    "seedance": ARK_BASE_URL,
    "runway": RUNWAY_BASE_URL,
    "veo": GEMINI_BASE_URL,
    "grok": XAI_BASE_URL,
    "heygen": HEYGEN_BASE_URL,
    "mureka": MUREKA_BASE_URL,
    "luma": LUMA_BASE_URL,
    "pika": PIKA_BASE_URL,
    "ideogram": IDEOGRAM_BASE_URL,
    "dashscope": DASHSCOPE_BASE_URL,
    "assemblyai": ASSEMBLYAI_BASE_URL,
    # Sora is OpenAI's video model, so it shares the OpenAI base URL and key.
    "sora": OPENAI_BASE_URL,
    "vidu": VIDU_BASE_URL,
    "cogvideo": BIGMODEL_BASE_URL,
    # Hosted Wan runs on DashScope, next to its TTS.
    "wan": DASHSCOPE_BASE_URL,
    "hunyuan": HUNYUAN_BASE_URL,
    "higgsfield": HIGGSFIELD_BASE_URL,
    "ltx": LTX_BASE_URL,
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
    ("kling", "video_gen"): "/v1/videos/text2video",
    ("kling", "image_gen"): "/v1/images/generations",
    ("seedance", "video_gen"): "/api/v3/contents/generations/tasks",
    ("seedance", "image_gen"): "/api/v3/images/generations",
    ("runway", "video_gen"): "/v1/image_to_video",
    ("veo", "video_gen"): "/v1beta/models/veo-3.1-generate-preview:predictLongRunning",
    ("grok", "image_gen"): "/v1/images/generations",
    ("heygen", "video_gen"): "/v2/video/generate",
    ("heygen", "tts"): "/v3/models/audio/tts",
    ("mureka", "music"): "/v1/song/generate",
    ("luma", "video_gen"): "/dream-machine/v1/generations",
    ("pika", "video_gen"): "/v1/media/pika/pika-2.5/text-to-video",
    ("ideogram", "image_gen"): "/v2/image/generate/ideogram-4-5",
    ("dashscope", "tts"): "/api/v1/services/aigc/multimodal-generation/generation",
    ("assemblyai", "stt"): "/v2/transcript",
    # Sora creates a video job; the file itself comes from /v1/videos/{id}/content afterwards.
    ("sora", "video_gen"): "/v1/videos",
    ("vidu", "video_gen"): "/ent/v2/text2video",
    ("cogvideo", "video_gen"): "/api/paas/v4/videos/generations",
    ("wan", "video_gen"): "/api/v1/services/aigc/video-generation/video-synthesis",
    # Grok starts a video job; the finished clip is at GET /v1/videos/{request_id}.
    ("grok", "video_gen"): "/v1/videos/generations",
    # Tencent Cloud TokenHub's Hunyuan video endpoint; poll /tasks/{task_id} for the result.
    ("hunyuan", "video_gen"): "/v1/wand/hunyuan-video/generation",
    # Lightricks' own API; the job is polled at /v2/text-to-video/{id}.
    ("ltx", "video_gen"): "/v2/text-to-video",
    # Higgsfield's default Cinema Studio workflow (one of many model endpoints under the same API).
    ("higgsfield", "video_gen"): "/higgsfield/cinema-studio/4.0",
}

# Header name and value prefix carrying the key, per provider.
_AUTH_HEADERS: dict[str, tuple[str, str]] = {
    "fal": ("Authorization", "Key "),
    "elevenlabs": ("xi-api-key", ""),
    "openai": ("Authorization", "Bearer "),
    # Kling signs a short-lived JWT from an access-key/secret-key pair and sends it as Bearer.
    "kling": ("Authorization", "Bearer "),
    "seedance": ("Authorization", "Bearer "),
    "runway": ("Authorization", "Bearer "),
    "veo": ("x-goog-api-key", ""),
    "grok": ("Authorization", "Bearer "),
    "heygen": ("X-Api-Key", ""),
    "mureka": ("Authorization", "Bearer "),
    "luma": ("Authorization", "Bearer "),
    "pika": ("X-API-Key", ""),
    "ideogram": ("Api-Key", ""),
    "dashscope": ("Authorization", "Bearer "),
    # AssemblyAI takes the key raw in Authorization, with no scheme.
    "assemblyai": ("Authorization", ""),
    "sora": ("Authorization", "Bearer "),
    # Vidu documents the literal "Token" scheme, not Bearer.
    "vidu": ("Authorization", "Token "),
    "cogvideo": ("Authorization", "Bearer "),
    "wan": ("Authorization", "Bearer "),
    "hunyuan": ("Authorization", "Bearer "),
    # Higgsfield sends one credential, "<key id>:<secret>", in the Key scheme.
    "higgsfield": ("Authorization", "Key "),
    "ltx": ("Authorization", "Bearer "),
}

# Non-secret headers every request to a provider carries (API version pins).
_PROVIDER_HEADERS: dict[str, dict[str, str]] = {
    "runway": {"X-Runway-Version": "2024-11-06"},
    # DashScope video synthesis is asynchronous: the POST returns a task id, polled separately.
    "wan": {"X-DashScope-Async": "enable"},
}

_SECRET_HEADER_NAMES = frozenset({"authorization", "xi-api-key", "x-api-key", "x-goog-api-key", "api-key"})
_AUDIO_CAPABILITIES = frozenset({"tts", "music", "sfx"})

# Where a provider's asset reference hides, best key first, per capability (generic fallback).
_URL_KEYS: dict[str, tuple[str, ...]] = {
    "video_gen": ("video", "video_url", "url", "output"),
    "image_gen": ("images", "image", "image_url", "data", "url", "output"),
    "tts": ("audio_url", "audio", "url", "output"),
    "music": ("audio_url", "audio", "url", "output"),
    "sfx": ("audio_url", "audio", "url", "output"),
}

# Explicit response paths per (provider, capability), tried before the generic keys: each step
# is a dict key, or "*" for every item of a list. Task envelopes are nested (Kling under
# data.task_result, Veo under response...), so they are spelled out instead of guessed.
_WILDCARD = "*"
_RESPONSE_PATHS: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {
    ("kling", "video_gen"): (
        ("data", "task_result", "videos", _WILDCARD, "url"),
        ("data", "task_result", "videos", _WILDCARD, "video_url"),
    ),
    ("kling", "image_gen"): (("data", "task_result", "images", _WILDCARD, "url"),),
    ("seedance", "video_gen"): (("content", "video_url"), ("content", "url")),
    ("runway", "video_gen"): (("output",), ("output", _WILDCARD)),
    ("veo", "video_gen"): (
        ("response", "generatedVideos", _WILDCARD, "video", "uri"),
        ("response", "generateVideoResponse", "generatedSamples", _WILDCARD, "video", "uri"),
    ),
    ("heygen", "video_gen"): (("data", "video_url"), ("data", "url")),
    ("heygen", "tts"): (("data", "audio_url"), ("audio_url",)),
    ("mureka", "music"): (("choices", _WILDCARD, "url"), ("choices", _WILDCARD, "audio_url")),
    ("luma", "video_gen"): (("assets", "video"),),
    ("pika", "video_gen"): (("output", "video", "url"),),
    ("ideogram", "image_gen"): (("data", _WILDCARD, "url"),),
    ("dashscope", "tts"): (("output", "audio", "url"),),
    ("vidu", "video_gen"): (("creations", _WILDCARD, "url"),),
    ("cogvideo", "video_gen"): (("video_result", _WILDCARD, "url"),),
    ("wan", "video_gen"): (("output", "video_url"),),
    # Polled shapes: the submit call returns only an id for these providers, so the URL
    # paths match the status response (GET /v1/videos/{id}, the Hunyuan task, the LTX job).
    ("grok", "video_gen"): (("video", "url"),),
    ("hunyuan", "video_gen"): (("videos", _WILDCARD, "url"),),
    ("ltx", "video_gen"): (("result", "video_url"),),
    ("higgsfield", "video_gen"): (("video", "url"),),
}

# Scalar response fields copied into meta when present (booleans are skipped).
_META_KEYS = (
    "request_id",
    "id",
    "model",
    "content_type",
    "duration",
    "output_format",
    "seed",
    "created",
    "status",
    "task_id",
    "video_id",
    "file_id",
)
# Envelope mappings whose direct scalar fields also feed meta (task ids, statuses).
_META_CONTAINERS = ("data", "file")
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
    headers: dict[str, str] = dict(_PROVIDER_HEADERS.get(provider, {}))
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


def _walk(value: Any, path: tuple[str, ...]) -> str | None:
    """First non-empty string at ``path``; a ``"*"`` step visits every item of a list."""
    if not path:
        return value if isinstance(value, str) and value else None
    head, rest = path[0], path[1:]
    if head == _WILDCARD:
        if isinstance(value, list):
            for item in value:
                found = _walk(item, rest)
                if found:
                    return found
        return None
    if isinstance(value, dict):
        return _walk(value.get(head), rest)
    return None


def _find_url(provider: str, capability: str, data: dict[str, Any]) -> str | None:
    for path in _RESPONSE_PATHS.get((provider, capability), ()):
        url = _walk(data, path)
        if url:
            return url
    for key in _URL_KEYS.get(capability, ()):
        if key in data:
            url = _nested_url(data[key])
            if url:
                return url
    return None


def _meta(provider: str, capability: str, data: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {"provider": provider, "capability": capability}
    sources: list[dict[str, Any]] = [data]
    for name in _META_CONTAINERS:
        nested = data.get(name)
        if isinstance(nested, dict):
            sources.append(nested)
    for source in sources:
        for key in _META_KEYS:
            value = source.get(key)
            if key not in meta and isinstance(value, str | int | float) and not isinstance(value, bool):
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
    url = _find_url(provider, capability, data)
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
