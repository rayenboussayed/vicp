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
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310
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
