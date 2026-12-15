"""Key-gated HTTP provider adapters (standard-library urllib only).

Keys are resolved from the environment at call time, or from an explicit
``env`` mapping supplied by the caller. A key value is sent only as an auth
header to its own provider; it is never logged, returned, or interpolated
into exception messages (error text is built from the provider name, the env
var *name*, and HTTP status codes only).
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from vicp.core.budget.governance import Budget

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_ALLOWED_SCHEMES = ("https", "http")


class ProviderUnavailableError(RuntimeError):
    """Provider cannot be called: no key/base URL, over budget, or bad response.

    Messages never contain key values or request headers.
    """


def _validate_base_url(base_url: str) -> str:
    """Only allow http(s) URLs with a host; reject file:/custom schemes."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ProviderUnavailableError("provider base URL is missing or unsupported")
    return base_url.rstrip("/")


def _redact(text: str, key: str | None) -> str:
    return text.replace(key, "***") if key else text


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable automatic redirects so auth headers cannot leak to other hosts."""

    def redirect_request(
        self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> urllib.request.Request:
        raise urllib.error.HTTPError(newurl, code, "redirects are disabled", headers, None)


class HttpProviderAdapter:
    """Generic JSON-over-HTTP client for one key-gated provider.

    ``budget``/``cost_usd``: when a budget is set, each call estimates then
    reserves ``cost_usd`` before any network traffic (a failed reserve --
    e.g. CAP mode over cap -- raises :class:`ProviderUnavailableError` without a
    request) and reconciles on success; failed calls release the reservation
    via ``reconcile(amount, 0.0)`` so reservations never leak.
    """

    def __init__(
        self,
        name: str,
        base_url: str,
        env_key: str | None,
        *,
        timeout_s: float = 30,
        budget: Budget | None = None,
        cost_usd: float = 0.0,
        env: Mapping[str, str] | None = None,
        auth_scheme: str = "Bearer",
        api_key_header: str | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url
        self.env_key = env_key
        self.timeout_s = timeout_s
        self.budget = budget
        self.cost_usd = cost_usd
        self.auth_scheme = auth_scheme
        self.api_key_header = api_key_header
        # Hold the mapping, not a copied key: resolution stays at call time and
        # tests can supply a fake env without touching os.environ.
        self._env = env

    def _key(self, env: Mapping[str, str] | None = None) -> str | None:
        if self.env_key is None:
            return None
        source: Mapping[str, str] = env if env is not None else (self._env if self._env is not None else os.environ)
        value = source.get(self.env_key)
        return value if value else None

    def available(self, env: Mapping[str, str] | None = None) -> bool:
        """True when a base URL is set and any required key is present."""
        if not self.base_url:
            return False
        return self.env_key is None or self._key(env) is not None

    def request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Call the provider and return the parsed JSON object.

        Non-object JSON is wrapped (``{"items": [...]}`` for arrays,
        ``{"value": ...}`` otherwise). Responses are capped at 8 MiB while
        reading. Raises :class:`ProviderUnavailableError` -- without ever leaking
        the key or headers -- when the key/base URL is missing, the budget
        reserve fails, the request fails, or the body is oversized/invalid.
        """
        key = self._key()
        if self.env_key is not None and key is None:
            raise ProviderUnavailableError(
                _redact(f"provider {self.name!r} unavailable: missing {self.env_key} environment variable", key)
            )
        if not self.base_url:
            raise ProviderUnavailableError(f"provider {self.name!r} unavailable: no base URL configured")
        base = _validate_base_url(self.base_url)

        amount = 0.0
        if self.budget is not None:
            amount = self.budget.estimate(self.cost_usd)
            if not self.budget.reserve(amount):
                raise ProviderUnavailableError(_redact(f"provider {self.name!r} unavailable: over budget cap", key))

        def _release() -> None:
            if self.budget is not None:
                self.budget.reconcile(amount, 0.0)

        request_headers: dict[str, str] = {"Accept": "application/json", "User-Agent": "vicp"}
        if key is not None:
            # Why: vendors differ (fal expects "Key ...", ElevenLabs also
            # reads xi-api-key); auth_scheme/api_key_header carry that choice.
            request_headers["Authorization"] = f"{self.auth_scheme} {key}"
            if self.api_key_header is not None:
                request_headers[self.api_key_header] = key
        if payload is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)

        chunks: list[bytes] = []
        try:
            # Everything after reserve() is inside the try so the reservation
            # is released on every failure path (bad payload, HTTP errors,
            # truncated bodies, interruption) - a leak would pin a CAP budget.
            body = json.dumps(payload).encode("utf-8") if payload is not None else None
            url = f"{base}/{path.lstrip('/')}"
            # Scheme validated in _validate_base_url before this point.
            request = urllib.request.Request(  # noqa: S310
                url, data=body, headers=request_headers, method=method.upper()
            )
            opener = urllib.request.build_opener(_NoRedirectHandler)
            with opener.open(request, timeout=self.timeout_s) as response:
                total = 0
                while True:
                    chunk: bytes = response.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > _MAX_RESPONSE_BYTES:
                        raise ProviderUnavailableError(
                            _redact(f"provider {self.name!r} response exceeded size cap", key)
                        )
                    chunks.append(chunk)
        except ProviderUnavailableError:
            _release()
            raise
        except urllib.error.HTTPError as exc:
            _release()
            # Body is deliberately not read into the message: a server could
            # echo the Authorization header back.
            message = _redact(f"provider {self.name!r} request failed with HTTP {exc.code}", key)
            raise ProviderUnavailableError(message) from None
        except (OSError, ValueError, http.client.HTTPException):
            _release()
            raise ProviderUnavailableError(_redact(f"provider {self.name!r} request failed", key)) from None
        except BaseException:
            _release()
            raise

        try:
            parsed: Any = json.loads(b"".join(chunks).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            _release()
            raise ProviderUnavailableError(_redact(f"provider {self.name!r} returned invalid JSON", key)) from None

        if self.budget is not None:
            self.budget.reconcile(amount, amount)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"items": parsed}
        return {"value": parsed}


def fal_adapter(
    env: Mapping[str, str] | None = None,
    *,
    base_url: str = "https://queue.fal.run",
    budget: Budget | None = None,
    cost_usd: float = 0.0,
    timeout_s: float = 30,
) -> HttpProviderAdapter:
    """fal queue adapter: FAL_KEY, ``Authorization: Key <key>``."""
    return HttpProviderAdapter(
        "fal",
        base_url,
        "FAL_KEY",
        timeout_s=timeout_s,
        budget=budget,
        cost_usd=cost_usd,
        env=env,
        auth_scheme="Key",
    )


def elevenlabs_adapter(
    env: Mapping[str, str] | None = None,
    *,
    base_url: str = "https://api.elevenlabs.io",
    budget: Budget | None = None,
    cost_usd: float = 0.0,
    timeout_s: float = 30,
) -> HttpProviderAdapter:
    """ElevenLabs adapter: ELEVENLABS_API_KEY, sent as ``xi-api-key`` too."""
    return HttpProviderAdapter(
        "elevenlabs",
        base_url,
        "ELEVENLABS_API_KEY",
        timeout_s=timeout_s,
        budget=budget,
        cost_usd=cost_usd,
        env=env,
        api_key_header="xi-api-key",
    )


def openai_adapter(
    env: Mapping[str, str] | None = None,
    *,
    base_url: str = "https://api.openai.com",
    budget: Budget | None = None,
    cost_usd: float = 0.0,
    timeout_s: float = 30,
) -> HttpProviderAdapter:
    """OpenAI adapter: OPENAI_API_KEY, ``Authorization: Bearer <key>``."""
    return HttpProviderAdapter(
        "openai",
        base_url,
        "OPENAI_API_KEY",
        timeout_s=timeout_s,
        budget=budget,
        cost_usd=cost_usd,
        env=env,
    )


def openai_tts_path() -> str:
    """Text-to-speech endpoint path (OpenAI ``/v1/audio/speech``)."""
    return "v1/audio/speech"


def openai_tts_payload(
    text: str,
    *,
    model: str = "tts-1",
    voice: str = "alloy",
    speed: float = 1.0,
    response_format: str = "mp3",
) -> dict[str, Any]:
    """Build the JSON body for an OpenAI text-to-speech request."""
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    if not voice or not voice.strip():
        raise ValueError("voice must be non-empty")
    if not 0.25 <= speed <= 4.0:
        raise ValueError("speed must be in [0.25, 4]")
    return {
        "model": model,
        "input": text,
        "voice": voice.strip(),
        "speed": speed,
        "response_format": response_format,
    }


def openai_chat_path() -> str:
    """Chat-completions endpoint path (OpenAI-compatible ``/v1/chat/completions``)."""
    return "v1/chat/completions"


def openai_chat_payload(
    prompt: str,
    *,
    model: str = "gpt-4o-mini",
    system: str | None = None,
) -> dict[str, Any]:
    """Build the JSON body for an OpenAI-compatible chat completion."""
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    if not model or not model.strip():
        raise ValueError("model must be non-empty")
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return {"model": model.strip(), "messages": messages}


def openai_chat(
    adapter: HttpProviderAdapter,
    prompt: str,
    *,
    model: str = "gpt-4o-mini",
    system: str | None = None,
) -> dict[str, Any]:
    """Run one chat completion and return the parsed response."""
    return adapter.request_json("POST", openai_chat_path(), openai_chat_payload(prompt, model=model, system=system))


def fal_submit_payload(
    prompt: str,
    *,
    image_url: str | None = None,
    duration: int = 5,
    aspect_ratio: str = "16:9",
    seed: int | None = None,
    negative_prompt: str | None = None,
) -> dict[str, Any]:
    """Build the JSON body for a fal queue submission (Kling-style video gen)."""
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    if duration < 1:
        raise ValueError("duration must be >= 1")
    body: dict[str, Any] = {
        "prompt": prompt,
        "duration": duration,
        "aspect_ratio": aspect_ratio,
    }
    if image_url is not None:
        body["image_url"] = image_url
    if seed is not None:
        body["seed"] = seed
    if negative_prompt is not None:
        body["negative_prompt"] = negative_prompt
    return body


def fal_submit_path(model: str = "fal-ai/kling-video") -> str:
    """Queue submission endpoint path for ``model``."""
    return model.strip().strip("/")


def fal_status_path(request_id: str) -> str:
    """Status-polling endpoint path for a fal request id."""
    if not request_id or not request_id.strip():
        raise ValueError("request_id must be non-empty")
    return f"requests/{request_id.strip()}/status"


def fal_result_path(request_id: str) -> str:
    """Result-fetch endpoint path for a completed fal request."""
    if not request_id or not request_id.strip():
        raise ValueError("request_id must be non-empty")
    return f"requests/{request_id.strip()}"


def fal_submit(
    adapter: HttpProviderAdapter,
    prompt: str,
    *,
    model: str = "fal-ai/kling-video",
    **kwargs: Any,
) -> dict[str, Any]:
    """Submit a job to the fal queue and return the parsed response (incl. request_id)."""
    return adapter.request_json("POST", fal_submit_path(model), fal_submit_payload(prompt, **kwargs))


def fal_poll(adapter: HttpProviderAdapter, request_id: str) -> dict[str, Any]:
    """Poll a fal request's status."""
    return adapter.request_json("GET", fal_status_path(request_id))


def fal_result(adapter: HttpProviderAdapter, request_id: str) -> dict[str, Any]:
    """Fetch the completed result for a fal request."""
    return adapter.request_json("GET", fal_result_path(request_id))


def elevenlabs_tts_path(voice_id: str) -> str:
    """Text-to-speech endpoint path for ``voice_id``."""
    if not voice_id or not voice_id.strip():
        raise ValueError("voice_id must be non-empty")
    return f"v1/text-to-speech/{voice_id.strip()}"


def elevenlabs_tts_payload(
    text: str,
    *,
    model_id: str = "eleven_multilingual_v2",
    stability: float = 0.5,
    similarity_boost: float = 0.75,
    style: float = 0.0,
    use_speaker_boost: bool = True,
) -> dict[str, Any]:
    """Build the JSON body for an ElevenLabs text-to-speech request."""
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    if not 0.0 <= stability <= 1.0:
        raise ValueError("stability must be in [0, 1]")
    if not 0.0 <= similarity_boost <= 1.0:
        raise ValueError("similarity_boost must be in [0, 1]")
    if not 0.0 <= style <= 1.0:
        raise ValueError("style must be in [0, 1]")
    return {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": stability,
            "similarity_boost": similarity_boost,
            "style": style,
            "use_speaker_boost": use_speaker_boost,
        },
    }


def heygen_adapter(
    env: Mapping[str, str] | None = None,
    *,
    base_url: str = "https://api.heygen.com",
    budget: Budget | None = None,
    cost_usd: float = 0.0,
    timeout_s: float = 30,
) -> HttpProviderAdapter:
    """HeyGen adapter: HEYGEN_API_KEY, sent as ``x-api-key`` (v3 API)."""
    return HttpProviderAdapter(
        "heygen",
        base_url,
        "HEYGEN_API_KEY",
        timeout_s=timeout_s,
        budget=budget,
        cost_usd=cost_usd,
        env=env,
        api_key_header="x-api-key",
    )


def heygen_videos_path() -> str:
    """Video creation endpoint path (HeyGen v3)."""
    return "v3/videos"


def heygen_video_status_path(video_id: str) -> str:
    """Video retrieve endpoint path for ``video_id``."""
    if not video_id or not video_id.strip():
        raise ValueError("video_id must be non-empty")
    return f"v3/videos/{video_id.strip()}"


def _heygen_voice_fields(body: dict[str, Any], script: str | None, audio_url: str | None, voice_id: str | None) -> None:
    """Fill script/audio fields: exactly one source of speech, per the v3 schema."""
    if script and audio_url:
        raise ValueError("pass either script or audio_url, not both")
    if script:
        body["script"] = script
        if voice_id:
            body["voice_id"] = voice_id
    elif audio_url:
        body["audio_url"] = audio_url
    else:
        raise ValueError("pass script or audio_url")


def heygen_avatar_payload(
    avatar_id: str,
    *,
    script: str | None = None,
    audio_url: str | None = None,
    voice_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Build a HeyGen v3 body speaking ``script`` (or lip-syncing ``audio_url``) as an existing avatar."""
    if not avatar_id or not avatar_id.strip():
        raise ValueError("avatar_id must be non-empty")
    body: dict[str, Any] = {"type": "avatar", "avatar_id": avatar_id.strip()}
    _heygen_voice_fields(body, script, audio_url, voice_id)
    if title:
        body["title"] = title
    return body


def heygen_image_payload(
    image_url: str,
    *,
    script: str | None = None,
    audio_url: str | None = None,
    voice_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Build a HeyGen v3 body animating a public image URL into a talking video."""
    if not image_url or not image_url.strip():
        raise ValueError("image_url must be non-empty")
    body: dict[str, Any] = {"type": "image", "image": {"type": "url", "url": image_url.strip()}}
    _heygen_voice_fields(body, script, audio_url, voice_id)
    if title:
        body["title"] = title
    return body


def heygen_submit(adapter: HttpProviderAdapter, payload: dict[str, Any]) -> dict[str, Any]:
    """Submit a HeyGen v3 video creation request and return the parsed response."""
    return adapter.request_json("POST", heygen_videos_path(), payload)


def heygen_video_status(adapter: HttpProviderAdapter, video_id: str) -> dict[str, Any]:
    """Fetch a HeyGen v3 video's status/result by id."""
    return adapter.request_json("GET", heygen_video_status_path(video_id))
