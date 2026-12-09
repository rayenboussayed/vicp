"""Provider routing with fallback chains (OpenMontage #22/#23/#51/#53).

A route answers two questions for a capability: which provider should serve it first, and what comes next
when that provider cannot? ``ROUTES`` is static data — an ordered, best-first chain of provider names per
capability plus the route's credential and spend policy. Resolution is pure: callers pass the providers that
are currently unavailable (missing key, open circuit breaker, exhausted quota) and get the first survivor,
or the whole surviving chain for their own retry loop.

On top of the static chains, :func:`route_provider` scores the candidate providers from their adapter
descriptors and :func:`dispatch` posts the chosen request through the provider HTTP client. Keys come from
``PROVIDER_ENV_KEYS`` (or an explicit ``api_key``) and are never returned: templates and dry runs carry a
``<redacted>`` placeholder instead.

Example:
    >>> next_available("tts", {"elevenlabs"})
    'fish_audio'
    >>> route_provider("video_gen", available=["fal"])["provider"]
    'fal'
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx

from vicp.core import selectors
from vicp.core.provider_client import (
    PROVIDER_BASE_URLS,
    PROVIDER_ENDPOINTS,
    ProviderClient,
    build_request,
)
from vicp.core.providers.adapters import all_providers, providers_for
from vicp.core.providers.selector import ProviderSpec
from vicp.core.scoring import rank_providers, score_provider


@dataclass(frozen=True)
class Route:
    """One capability's provider policy.

    ``chain`` is ordered best-first: index 0 is preferred and the rest are fallbacks. ``require_key`` is
    True only when every provider in the chain needs an API key; a route with a keyless fallback can still
    run offline. ``budget_per_unit`` is an optional USD ceiling per billing unit (second, image or call).
    """

    capability: str
    chain: list[str]
    require_key: bool = True
    budget_per_unit: float | None = None


CAPABILITIES: frozenset[str] = frozenset({"video_gen", "image_gen", "tts", "music", "stock", "avatar"})

# Best-first chains: quality and task fit decide the order, keyless local providers close the chains so a
# route can still complete without cloud credentials.
ROUTES: dict[str, Route] = {
    "video_gen": Route(
        "video_gen",
        ["atlas", "fal", "seedance", "kling", "local_wan"],
        require_key=False,
        budget_per_unit=0.06,
    ),
    "image_gen": Route(
        "image_gen",
        [
            "openai_gpt_image",
            "fal_flux_pro",
            "google_imagen",
            "recraft",
            "fal_flux",
            "atlas_seedream",
            "local_diffusion",
        ],
        require_key=False,
        budget_per_unit=0.04,
    ),
    "tts": Route(
        "tts",
        ["elevenlabs", "fish_audio", "openai_tts", "azure_tts", "dashscope_tts", "google_tts", "coqui", "piper"],
        require_key=False,
        budget_per_unit=0.03,
    ),
    "music": Route(
        "music",
        ["suno", "elevenlabs_music", "mureka", "local_musicgen"],
        require_key=False,
        budget_per_unit=0.05,
    ),
    "stock": Route(
        "stock",
        ["pexels", "pixabay", "unsplash", "nasa", "wikimedia", "archive_org", "openverse", "mixkit", "coverr"],
        require_key=False,
        budget_per_unit=0.0,
    ),
    "avatar": Route(
        "avatar",
        ["heygen", "kling"],
        require_key=True,
        budget_per_unit=0.10,
    ),
}


def get_route(capability: str) -> Route | None:
    """Return the route for ``capability``, or ``None`` when the capability is not routed."""
    return ROUTES.get(capability)


def list_routes() -> list[str]:
    """Return every routed capability, alphabetically."""
    return sorted(ROUTES)


def next_available(capability: str, unavailable: set[str]) -> str | None:
    """Return the first provider in ``capability``'s chain that is not in ``unavailable``.

    ``None`` means the capability is unrouted or every provider on its chain is unavailable.
    """
    route = get_route(capability)
    if route is None:
        return None
    return next((provider for provider in route.chain if provider not in unavailable), None)


def chain_for(capability: str, unavailable: set[str] | None = None) -> list[str]:
    """Return the ordered providers still available for ``capability``.

    ``unavailable`` defaults to empty, so the full chain comes back unchanged. An unrouted capability
    yields an empty list.
    """
    route = get_route(capability)
    if route is None:
        return []
    blocked = unavailable if unavailable is not None else set()
    return [provider for provider in route.chain if provider not in blocked]


def validate_routes() -> list[str]:
    """Check ``ROUTES`` for structural errors, one message per problem.

    A problem is an empty provider chain, a capability outside ``CAPABILITIES``, or a route whose declared
    capability disagrees with its key. An empty list means the table is well formed.
    """
    errors: list[str] = []
    for name, route in ROUTES.items():
        if name not in CAPABILITIES:
            errors.append(f"unknown capability: {name}")
        if route.capability != name:
            errors.append(f"route {name!r} declares capability {route.capability!r}")
        if not route.chain:
            errors.append(f"empty provider chain: {name}")
    return errors


# Environment variable carrying each client provider's key. Only providers with an HTTP
# endpoint in vicp.core.provider_client have an entry; a missing variable means no key.
PROVIDER_ENV_KEYS: dict[str, str] = {
    "fal": "FAL_KEY",
    "elevenlabs": "ELEVENLABS_API_KEY",
    "openai": "OPENAI_API_KEY",
    "kling": "KLING_API_KEY",
    "seedance": "ARK_API_KEY",
    "runway": "RUNWAY_API_KEY",
    "veo": "GEMINI_API_KEY",
    "grok": "XAI_API_KEY",
    "heygen": "HEYGEN_API_KEY",
    "mureka": "MUREKA_API_KEY",
    "luma": "LUMA_API_KEY",
    "pika": "PIKA_API_KEY",
    "ideogram": "IDEOGRAM_API_KEY",
    "dashscope": "DASHSCOPE_API_KEY",
    "assemblyai": "ASSEMBLYAI_API_KEY",
    # Sora shares OpenAI's key; hosted Wan shares DashScope's.
    "sora": "OPENAI_API_KEY",
    "vidu": "VIDU_API_KEY",
    "cogvideo": "ZHIPU_API_KEY",
    "wan": "DASHSCOPE_API_KEY",
    "hunyuan": "HUNYUAN_API_KEY",
    "ltx": "LTX_API_KEY",
    # Higgsfield sends "<key id>:<secret>" as one credential, so one variable holds both.
    "higgsfield": "HF_API_KEY",
}

# Small default JSON bodies per capability, used when a caller has no payload yet. They are
# shapes, not content: the real prompt/text comes from the caller.
CAPABILITY_PAYLOADS: dict[str, dict[str, Any]] = {
    "video_gen": {"prompt": ""},
    "image_gen": {"prompt": ""},
    "tts": {"text": ""},
    "music": {"prompt": ""},
    "sfx": {"prompt": ""},
    "stock": {"query": ""},
    "avatar": {"script": ""},
}
_DEFAULT_PAYLOAD: dict[str, Any] = {"prompt": ""}
_KEY_PLACEHOLDER = "<redacted>"


def _is_known_capability(capability: str) -> bool:
    """True when routes, adapters or the HTTP client know ``capability``."""
    if capability in CAPABILITIES or providers_for(capability):
        return True
    return any(served == capability for _, served in PROVIDER_ENDPOINTS)


def _candidate_names(capability: str, available: list[str] | None) -> list[str]:
    """Providers to score: ``available`` (deduplicated) or the capability's route chain."""
    if available is not None:
        names = list(dict.fromkeys(available))
    else:
        route = get_route(capability)
        names = list(route.chain) if route is not None else [spec.name for spec in providers_for(capability)]
    if not names:
        raise ValueError(f"no providers available for capability {capability!r}")
    return names


def _normalise(value: float, maximum: float) -> float:
    """Map a cost/latency onto ``[0, 1]`` where 0 is the cheapest/fastest of the candidates."""
    if maximum <= 0:
        return 1.0
    return max(0.0, 1.0 - value / maximum)


def _provider_dims(
    name: str, capability: str, candidates: list[str], specs: dict[str, ProviderSpec]
) -> dict[str, float]:
    """Seven scoring dimensions for one provider, derived from its adapter descriptor.

    Quality, control, reliability and continuity are the adapter's own numbers; cost and
    latency are normalised against the candidate set (lower is better); task fit follows
    ``providers.selector``: 1.0 when the provider declares the capability, else 0.5.
    """
    spec = specs.get(name) or ProviderSpec(name=name)
    peers = [specs.get(candidate) or ProviderSpec(name=candidate) for candidate in candidates]
    max_cost = max((peer.cost_per_unit for peer in peers), default=0.0)
    max_latency = max((peer.latency_ms for peer in peers), default=0.0)
    return {
        "task_fit": 1.0 if capability in spec.capabilities else 0.5,
        "output_quality": spec.quality,
        "control": spec.control,
        "reliability": spec.reliability,
        "cost_efficiency": _normalise(spec.cost_per_unit, max_cost),
        "latency": _normalise(spec.latency_ms, max_latency),
        "continuity": spec.continuity,
    }


def _default_payload(capability: str) -> dict[str, Any]:
    return dict(CAPABILITY_PAYLOADS.get(capability, _DEFAULT_PAYLOAD))


def _request_template(provider: str, capability: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Describe the HTTP call for a provider/capability pair without exposing a key.

    The auth header is built with a placeholder key, so the template shows where the key
    belongs (header name and scheme) but never a real one. Providers the client has no
    endpoint for still get a template (``path``/``url`` ``None``, no headers) instead of
    raising: routing may legitimately select a descriptor-only provider.
    """
    template: dict[str, Any] = {
        "provider": provider,
        "capability": capability,
        "method": "POST",
        "payload": dict(payload),
    }
    try:
        request = build_request(provider, capability, payload, api_key=_KEY_PLACEHOLDER)
    except ValueError:
        template.update(path=None, url=None, headers={})
        return template
    path = PROVIDER_ENDPOINTS[(provider, capability)]
    template.update(
        path=path,
        url=PROVIDER_BASE_URLS[provider].rstrip("/") + path,
        headers=dict(request.headers),
    )
    return template


def route_provider(
    capability: str,
    *,
    available: list[str] | None = None,
    user_pref: str | None = None,
    dims: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Pick the best provider for ``capability`` and describe how to call it.

    Candidates are ``available`` when given, else the capability's route chain (or every
    adapter when the capability is catalog-only, such as ``sfx``). Each candidate is scored
    with :func:`vicp.core.scoring.score_provider` on dimensions derived from its adapter
    descriptor; ``dims`` overrides individual dimensions for every candidate (handy for
    what-if analysis), and the highest total wins. A ``user_pref`` that is available wins
    regardless of score, matching :func:`vicp.core.selectors.select`.

    Returns ``{provider, score, explanation, request_template}``. Unknown capabilities,
    empty candidate lists and invalid dimension names/values raise ``ValueError``.
    """
    if not _is_known_capability(capability):
        raise ValueError(f"unknown capability: {capability!r}")
    candidates = _candidate_names(capability, available)
    specs = {spec.name: spec for spec in all_providers()}
    scores = []
    for name in candidates:
        values = _provider_dims(name, capability, candidates, specs)
        if dims:
            values.update(dims)
        scores.append(score_provider(name, values))
    chosen = rank_providers(scores)[0]
    if user_pref is not None and selectors.select(capability, candidates, user_pref=user_pref) == user_pref:
        chosen = next(score for score in scores if score.provider == user_pref)
    return {
        "provider": chosen.provider,
        "score": chosen.total,
        "explanation": chosen.explanation,
        "request_template": _request_template(chosen.provider, capability, _default_payload(capability)),
    }


def _env_key(provider: str) -> str | None:
    """The configured key for ``provider``, or ``None`` when its variable is unset/empty."""
    name = PROVIDER_ENV_KEYS.get(provider)
    if name is None:
        return None
    value = os.environ.get(name, "").strip()
    return value or None


def dispatch(
    capability: str,
    payload: dict[str, Any],
    *,
    transport: httpx.BaseTransport | None = None,
    api_key: str | None = None,
    user_pref: str | None = None,
) -> dict[str, Any]:
    """Route ``capability`` and POST ``payload`` through :class:`ProviderClient`.

    Posting happens when a ``transport`` is given (tests inject ``httpx.MockTransport``) or
    when a key is configured (``api_key``, else the routed provider's ``PROVIDER_ENV_KEYS``
    variable). Without either, nothing touches the network: the result is
    ``{provider, request, dry_run: True}`` with the request template for the payload.
    ``user_pref`` names a provider the caller wants when it is among the candidates.

    Routing for a live call only considers providers the client has an endpoint for, so
    the selected provider can actually serve the request. The key is placed in the request
    header by :func:`build_request` and is never echoed in the returned dict.
    """
    candidates = sorted(provider for provider, served in PROVIDER_ENDPOINTS if served == capability)
    if transport is None and api_key is None:
        keyed = [provider for provider in candidates if _env_key(provider)]
        if not keyed:
            routed = route_provider(capability, available=candidates or None, user_pref=user_pref)
            provider = str(routed["provider"])
            return {"provider": provider, "request": _request_template(provider, capability, payload), "dry_run": True}
        candidates = keyed
    routed = route_provider(capability, available=candidates or None, user_pref=user_pref)
    provider = str(routed["provider"])
    key = api_key if api_key is not None else _env_key(provider)
    request = build_request(provider, capability, payload, api_key=key)
    response = ProviderClient(transport=transport).post(request)
    return {
        "provider": provider,
        "request": _request_template(provider, capability, payload),
        "response": response,
        "dry_run": False,
    }
