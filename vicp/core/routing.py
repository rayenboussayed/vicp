"""Provider routing with fallback chains (OpenMontage #22/#23).

A route answers two questions for a capability: which provider should serve it first, and what comes next
when that provider cannot? ``ROUTES`` is static data — an ordered, best-first chain of provider names per
capability plus the route's credential and spend policy. Resolution is pure: callers pass the providers that
are currently unavailable (missing key, open circuit breaker, exhausted quota) and get the first survivor,
or the whole surviving chain for their own retry loop.

Example:
    >>> next_available("tts", {"elevenlabs"})
    'fish_audio'
"""

from __future__ import annotations

from dataclasses import dataclass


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
