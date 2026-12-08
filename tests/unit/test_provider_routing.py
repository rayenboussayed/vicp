"""Tests for routing the provider catalog into the scoring layers and the HTTP client.

Every dispatch runs offline: posted requests go through ``httpx.MockTransport`` (or a fake
client when the env-key branch is under test), so no key and no network are ever needed.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from vicp.core.providers.adapters import all_providers
from vicp.core.providers.selector import ProviderSpec
from vicp.core.routing import PROVIDER_ENV_KEYS, dispatch, route_provider
from vicp.core.scoring import score_provider


def _specs() -> dict[str, ProviderSpec]:
    return {spec.name: spec for spec in all_providers()}


def _expected_dims(name: str, capability: str, candidates: list[str]) -> dict[str, float]:
    """The documented adapter-to-dimension mapping, computed independently of the implementation."""
    specs = _specs()
    spec = specs.get(name) or ProviderSpec(name=name)
    peers = [specs.get(candidate) or ProviderSpec(name=candidate) for candidate in candidates]
    max_cost = max(peer.cost_per_unit for peer in peers) or 1.0
    max_latency = max(peer.latency_ms for peer in peers) or 1.0
    return {
        "task_fit": 1.0 if capability in spec.capabilities else 0.5,
        "output_quality": spec.quality,
        "control": spec.control,
        "reliability": spec.reliability,
        "cost_efficiency": max(0.0, 1.0 - spec.cost_per_unit / max_cost),
        "latency": max(0.0, 1.0 - spec.latency_ms / max_latency),
        "continuity": spec.continuity,
    }


def _best_total(capability: str, candidates: list[str]) -> float:
    return max(score_provider(name, _expected_dims(name, capability, candidates)).total for name in candidates)


def _clear_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in PROVIDER_ENV_KEYS.values():
        monkeypatch.delenv(variable, raising=False)


def test_route_provider_picks_the_highest_scoring_provider() -> None:
    candidates = ["fal", "local_wan"]

    routed = route_provider("video_gen", available=candidates)

    # The free local provider outscores the paid chain head even though fal comes first in ROUTES.
    assert routed["provider"] == "local_wan"
    assert routed["score"] == pytest.approx(_best_total("video_gen", candidates))
    assert "local_wan" in routed["explanation"]


def test_route_provider_respects_the_user_preference() -> None:
    candidates = ["fal", "local_wan"]

    routed = route_provider("video_gen", available=candidates, user_pref="fal")

    assert routed["provider"] == "fal"
    expected = score_provider("fal", _expected_dims("fal", "video_gen", candidates))
    assert routed["score"] == pytest.approx(expected.total)


def test_route_provider_ignores_an_unavailable_user_preference() -> None:
    routed = route_provider("video_gen", available=["fal", "local_wan"], user_pref="kling")
    assert routed["provider"] == "local_wan"


def test_default_dims_come_from_the_adapter() -> None:
    routed = route_provider("video_gen", available=["fal"])

    expected = score_provider("fal", _expected_dims("fal", "video_gen", ["fal"]))
    assert routed["score"] == pytest.approx(expected.total)
    assert routed["explanation"] == expected.explanation


def test_explicit_dims_override_the_adapter_values() -> None:
    base = route_provider("video_gen", available=["fal"])
    boosted = route_provider("video_gen", available=["fal"], dims={"output_quality": 1.0})
    assert boosted["score"] > base["score"]


def test_unknown_dimension_errors() -> None:
    with pytest.raises(ValueError, match="unknown dimension"):
        route_provider("video_gen", available=["fal"], dims={"bogus": 0.5})


@pytest.mark.parametrize(
    ("capability", "available", "provider", "path", "header", "scheme", "payload"),
    [
        ("video_gen", ["fal"], "fal", "/fal-ai/kling-video", "Authorization", "Key ", {"prompt": ""}),
        ("tts", ["elevenlabs"], "elevenlabs", "/v1/text-to-speech", "xi-api-key", "", {"text": ""}),
        ("image_gen", ["fal"], "fal", "/fal-ai/flux/schnell", "Authorization", "Key ", {"prompt": ""}),
    ],
)
def test_request_template_has_the_endpoint_and_a_redacted_header(
    capability: str,
    available: list[str],
    provider: str,
    path: str,
    header: str,
    scheme: str,
    payload: dict[str, Any],
) -> None:
    template = route_provider(capability, available=available)["request_template"]

    assert template["provider"] == provider
    assert template["capability"] == capability
    assert template["method"] == "POST"
    assert template["path"] == path
    assert template["url"].endswith(path) and template["url"].startswith("https://")
    assert template["headers"] == {header: f"{scheme}<redacted>"}
    assert template["payload"] == payload


def test_request_template_for_a_descriptor_only_provider() -> None:
    template = route_provider("stock", available=["pexels"])["request_template"]

    assert template["provider"] == "pexels"
    assert template["path"] is None and template["url"] is None
    assert template["headers"] == {}
    assert template["payload"] == {"query": ""}


def test_dispatch_dry_run_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)

    out = dispatch("video_gen", {"prompt": "a cat"})

    assert out["dry_run"] is True
    assert out["provider"] == "fal"
    assert out["request"]["path"] == "/fal-ai/kling-video"
    assert out["request"]["payload"] == {"prompt": "a cat"}
    assert "response" not in out


def test_dispatch_posts_through_the_client_and_parses_the_response() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"audio_url": "https://cdn.example/voice.mp3", "request_id": "req-1"})

    out = dispatch(
        "tts",
        {"text": "hello"},
        transport=httpx.MockTransport(handler),
        api_key="sk-test",
    )

    assert out["dry_run"] is False
    assert out["provider"] == "elevenlabs"
    assert str(sent[0].url) == "https://api.elevenlabs.io/v1/text-to-speech"
    assert sent[0].headers["xi-api-key"] == "sk-test"
    assert json.loads(sent[0].content) == {"text": "hello"}
    assert out["response"]["audio_url"] == "https://cdn.example/voice.mp3"
    assert out["response"]["meta"] == {"provider": "elevenlabs", "capability": "tts", "request_id": "req-1"}
    assert out["request"]["headers"] == {"xi-api-key": "<redacted>"}
    assert "sk-test" not in json.dumps(out)


@pytest.mark.parametrize(
    ("explicit_key", "env"),
    [
        (None, {"ELEVENLABS_API_KEY": "sk-env-secret"}),
        ("sk-explicit", {}),
    ],
)
def test_dispatch_uses_a_configured_key_without_network(
    monkeypatch: pytest.MonkeyPatch,
    explicit_key: str | None,
    env: dict[str, str],
) -> None:
    _clear_provider_keys(monkeypatch)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    sent: list[Any] = []

    class FakeClient:
        def __init__(self, transport: Any = None, timeout: float = 30.0) -> None:
            assert transport is None
            self.timeout = timeout

        def post(self, request: Any) -> dict[str, Any]:
            sent.append(request)
            return {"audio_url": "https://cdn.example/a.mp3", "meta": {}}

    monkeypatch.setattr("vicp.core.routing.ProviderClient", FakeClient)

    out = dispatch("tts", {"text": "hi"}, api_key=explicit_key)

    expected = explicit_key or "sk-env-secret"
    assert out["dry_run"] is False
    assert out["provider"] == "elevenlabs"
    assert sent[0].headers["xi-api-key"] == expected
    assert expected not in json.dumps(out)


@pytest.mark.parametrize("capability", ["nope", ""])
def test_unknown_capability_errors(capability: str) -> None:
    with pytest.raises(ValueError, match="unknown capability"):
        route_provider(capability)
    with pytest.raises(ValueError, match="unknown capability"):
        dispatch(capability, {})


def test_empty_available_list_errors() -> None:
    with pytest.raises(ValueError, match="no providers available"):
        route_provider("tts", available=[])
