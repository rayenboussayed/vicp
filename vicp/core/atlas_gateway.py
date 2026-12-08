"""Atlas Cloud gateway abstraction (OpenMontage #58).

Atlas Cloud fronts several media model families behind one API. This module
models that surface as a :class:`Gateway` holding a catalog of :class:`Route`
entries - one per model - so callers can look a model up by name, list what a
capability offers, or pick the cheapest route, and can validate a catalog
before shipping it.

Pure data and lookups: no network access, no framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Route:
    """One model reachable through the gateway.

    ``family`` is the model family (``seedance``, ``minimax``, ``hunyuan``,
    ``kling`` ...), ``capability`` what the model produces (``video``,
    ``image``, ``tts`` ...), ``endpoint`` the Atlas API path, and
    ``cost_per_unit`` the price in gateway credits for one unit of output.
    """

    model: str
    family: str
    capability: str
    endpoint: str
    cost_per_unit: float


@dataclass
class Gateway:
    """A named gateway and the route catalog it exposes."""

    name: str
    routes: list[Route]


def atlas_gateway() -> Gateway:
    """Return the built-in Atlas Cloud gateway with its route catalog."""
    return Gateway(
        name="atlas-cloud",
        routes=[
            Route("seedance-2.0", "seedance", "video", "/v1/video/seedance-2.0", 0.90),
            Route("seedance-2.0-fast", "seedance", "video", "/v1/video/seedance-2.0-fast", 0.45),
            Route("seedance-image", "seedance", "image", "/v1/image/seedance-image", 0.04),
            Route("minimax-hailuo-3", "minimax", "video", "/v1/video/minimax-hailuo-3", 0.70),
            Route("minimax-speech-2.8", "minimax", "tts", "/v1/audio/minimax-speech-2.8", 0.02),
            Route("minimax-image-01", "minimax", "image", "/v1/image/minimax-image-01", 0.03),
            Route("hunyuan-video-1.5", "hunyuan", "video", "/v1/video/hunyuan-video-1.5", 0.55),
            Route("hunyuan-tts", "hunyuan", "tts", "/v1/audio/hunyuan-tts", 0.015),
            Route("hunyuan-image-3.0", "hunyuan", "image", "/v1/image/hunyuan-image-3.0", 0.035),
            Route("kling-2.6", "kling", "video", "/v1/video/kling-2.6", 0.80),
            Route("kling-image", "kling", "image", "/v1/image/kling-image", 0.05),
        ],
    )


def find_route(gateway: Gateway, model: str) -> Route | None:
    """Return the route for ``model``, or ``None`` when the gateway has no such model."""
    return next((route for route in gateway.routes if route.model == model), None)


def routes_for(gateway: Gateway, capability: str) -> list[Route]:
    """Return every route producing ``capability``, in catalog order."""
    return [route for route in gateway.routes if route.capability == capability]


def cheapest(gateway: Gateway, capability: str) -> Route | None:
    """Return the lowest-cost route for ``capability``, or ``None`` when there is none."""
    return min(routes_for(gateway, capability), key=lambda route: route.cost_per_unit, default=None)


def validate_gateway(gateway: Gateway) -> list[str]:
    """Return the problems in ``gateway``'s catalog: duplicate models, negative costs, empty families."""
    errors: list[str] = []
    seen: set[str] = set()
    for route in gateway.routes:
        if route.model in seen:
            errors.append(f"duplicate model: {route.model}")
        seen.add(route.model)
        if route.cost_per_unit < 0:
            errors.append(f"negative cost for {route.model}: {route.cost_per_unit}")
        if not route.family.strip():
            errors.append(f"empty family for {route.model}")
    return errors
