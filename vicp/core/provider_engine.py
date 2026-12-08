"""Generation path over the provider catalog (OpenMontage #51-#54).

:mod:`vicp.core.routing` decides which provider serves a capability and
:mod:`vicp.core.provider_client` speaks HTTP; this module joins them into the one
call a tool or job makes: route, dispatch and normalise the outcome into a
:class:`GenerationResult`. A provider error is data (``ok=False`` with the
message), never an exception, and a key never leaves the request header: dry
runs carry the request template with a ``<redacted>`` placeholder, and error
messages are scrubbed of the key.

Without a transport or a configured key nothing touches the network: the result
is a dry run (``dry_run=True``, ``ok=True``) describing the request that would
have been sent::

    >>> result = generate("tts", {"text": "hello"})
    >>> result.dry_run, result.meta["request"]["path"]
    (True, '/v1/text-to-speech')

:func:`engine_status` answers the other question - what can generate right now:
which providers have a key configured (never the keys) and which local engines
are available.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from . import local_ai
from .providers.adapters import all_providers
from .routing import PROVIDER_ENV_KEYS, dispatch, route_provider

# Placeholder written in place of a credential (same marker routing uses in templates).
_REDACTED = "[redacted]"


@dataclass
class GenerationResult:
    """One provider generation: what was asked, what came back and whether it really ran.

    ``asset_url`` carries visual output, ``audio_url`` audio output and ``text``
    transcription-style output; ``meta`` is the provider's response metadata.
    ``dry_run`` marks a request that was only described, and ``error`` is set
    (with ``ok=False``) when routing or the provider call failed.
    """

    provider: str
    capability: str
    ok: bool
    asset_url: str | None = None
    audio_url: str | None = None
    text: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    dry_run: bool = False
    error: str = ""


def _redact(message: str, key: str | None) -> str:
    """Remove ``key`` from an error message (providers may echo the credential)."""
    if not key:
        return message
    return message.replace(key, _REDACTED)


def _has_key(provider: str) -> bool:
    """True when ``provider``'s key variable is set and non-empty."""
    name = PROVIDER_ENV_KEYS.get(provider)
    return bool(name and os.environ.get(name, "").strip())


def generate(
    capability: str,
    payload: dict[str, Any],
    *,
    transport: httpx.BaseTransport | None = None,
    api_key: str | None = None,
    user_pref: str | None = None,
) -> GenerationResult:
    """Route ``capability``, POST ``payload`` and normalise the outcome.

    Routing goes through :func:`~vicp.core.routing.route_provider` (honouring
    ``user_pref``) and the call through :func:`~vicp.core.routing.dispatch`, so a
    ``transport`` (tests use ``httpx.MockTransport``) or a configured key decides
    between a real POST and a dry run. Nothing raises: an unknown capability or
    a provider failure comes back as ``ok=False`` with the (key-redacted) message.
    """
    key = api_key.strip() if api_key and api_key.strip() else None
    try:
        routed = route_provider(capability, user_pref=user_pref)
    except ValueError as exc:
        return GenerationResult(provider=user_pref or "", capability=capability, ok=False, error=_redact(str(exc), key))
    provider = str(routed["provider"])
    try:
        out = dispatch(capability, payload, transport=transport, api_key=key, user_pref=user_pref)
    except Exception as exc:  # a provider failure is data for the caller, never a crash
        return GenerationResult(
            provider=provider,
            capability=capability,
            ok=False,
            error=_redact(f"{type(exc).__name__}: {exc}", key),
        )
    if out.get("dry_run"):
        return GenerationResult(
            provider=str(out["provider"]),
            capability=capability,
            ok=True,
            meta={"request": out["request"]},
            dry_run=True,
        )
    response = out.get("response") or {}
    return GenerationResult(
        provider=str(out["provider"]),
        capability=capability,
        ok=True,
        asset_url=response.get("asset_url"),
        audio_url=response.get("audio_url"),
        text=response.get("text"),
        meta=dict(response.get("meta") or {}),
        dry_run=False,
    )


def engine_status() -> dict[str, Any]:
    """What can generate right now, without leaking a secret.

    ``providers`` maps every provider with an HTTP key to ``{key_env, configured}``
    (the variable's name and whether it is set - never its value);
    ``local_engines`` lists the keyless local providers and what the local AI
    helper can run on this device.
    """
    local_providers = sorted(
        {spec.name for spec in all_providers() if spec.cost_per_unit == 0.0 and spec.name not in PROVIDER_ENV_KEYS}
    )
    return {
        "providers": {
            name: {"key_env": env, "configured": _has_key(name)} for name, env in sorted(PROVIDER_ENV_KEYS.items())
        },
        "local_engines": {
            "providers": local_providers,
            "transformers": local_ai.transformers_available(),
            "device_tier": local_ai.detect_device_tier(),
            "capabilities": local_ai.list_capabilities(),
        },
    }
