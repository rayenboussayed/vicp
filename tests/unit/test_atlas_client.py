"""Tests for the Atlas gateway HTTP client; every request runs offline via httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from vicp.core.atlas_gateway import (
    ATLAS_BASE_URL,
    AtlasClient,
    Gateway,
    Route,
    atlas_gateway,
    client,
    request_for,
)

_GATEWAY = Gateway(
    name="test-atlas",
    routes=[
        Route("big", "seedance", "video", "/v1/video/big", 0.90),
        Route("small", "seedance", "video", "/v1/video/small", 0.45),
        Route("img", "minimax", "image", "/v1/image/img", 0.03),
    ],
)


def _recording_transport(sent: list[httpx.Request], response: httpx.Response | None = None) -> httpx.MockTransport:
    """A transport that records every request and answers with ``response`` (or an empty JSON 200)."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return response if response is not None else httpx.Response(200, json={})

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    ("capability", "endpoint"),
    [("video", "/v1/video/small"), ("image", "/v1/image/img")],
)
def test_request_for_uses_cheapest_route(capability: str, endpoint: str) -> None:
    request = request_for(_GATEWAY, capability, {"prompt": "a cat"})

    assert request["url"] == ATLAS_BASE_URL + endpoint
    assert request["method"] == "POST"
    assert request["json"] == {"prompt": "a cat"}
    assert request["headers"] == {}


def test_request_for_copies_payload() -> None:
    payload = {"prompt": "x"}

    request = request_for(_GATEWAY, "image", payload)

    assert request["json"] == payload
    assert request["json"] is not payload


def test_request_for_unknown_capability_raises() -> None:
    with pytest.raises(ValueError, match="no route"):
        request_for(_GATEWAY, "music", {})


def test_request_for_builtin_gateway() -> None:
    request = request_for(atlas_gateway(), "tts", {"text": "hi"})

    assert request["url"] == ATLAS_BASE_URL + "/v1/audio/hunyuan-tts"


def test_request_for_headers_with_key() -> None:
    request = request_for(_GATEWAY, "video", {}, api_key="sk-test")

    assert request["headers"] == {"Authorization": "Bearer sk-test"}
    # The key lives only in the Authorization header, nowhere else in the request.
    assert "sk-test" not in json.dumps({name: value for name, value in request.items() if name != "headers"})


def test_request_for_no_auth_header_without_key() -> None:
    assert "Authorization" not in request_for(_GATEWAY, "video", {})["headers"]


def test_client_factory_returns_atlas_client() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))

    made = client(_GATEWAY, transport=transport, timeout=5.0)

    assert isinstance(made, AtlasClient)
    assert made.gateway is _GATEWAY
    assert made.transport is transport
    assert made.timeout == 5.0


def test_post_sends_request_and_parses_json() -> None:
    sent: list[httpx.Request] = []
    transport = _recording_transport(sent, httpx.Response(200, json={"id": "job-1", "status": "queued"}))

    out = client(_GATEWAY, transport=transport).post("video", {"prompt": "a cat"}, api_key="sk-test")

    assert out == {"id": "job-1", "status": "queued"}
    request = sent[0]
    assert request.method == "POST"
    assert str(request.url) == ATLAS_BASE_URL + "/v1/video/small"
    assert request.headers["Authorization"] == "Bearer sk-test"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {"prompt": "a cat"}


def test_post_wraps_non_dict_json() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=[1, 2]))

    assert client(_GATEWAY, transport=transport).post("image", {}) == {"data": [1, 2]}


def test_post_http_error_raises_with_status_and_body() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(502, text="bad gateway"))

    with pytest.raises(RuntimeError, match="502") as excinfo:
        client(_GATEWAY, transport=transport).post("video", {"prompt": "x"})

    message = str(excinfo.value)
    assert "bad gateway" in message
    assert "test-atlas" in message
    assert "video" in message


def test_post_error_redacts_api_key() -> None:
    key = "atlas-super-secret"
    body = f"Authorization: Bearer {key} was rejected; token {key} is invalid"
    transport = httpx.MockTransport(lambda request: httpx.Response(401, text=body))

    with pytest.raises(RuntimeError) as excinfo:
        client(_GATEWAY, transport=transport).post("video", {}, api_key=key)

    message = str(excinfo.value)
    assert "401" in message
    assert key not in message
    assert message.count("[redacted]") == 2


def test_post_non_json_response_raises() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))

    with pytest.raises(RuntimeError, match="not JSON"):
        client(_GATEWAY, transport=transport).post("image", {})


def test_post_timeout_propagates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out", request=request)

    atlas = client(_GATEWAY, transport=httpx.MockTransport(handler), timeout=0.01)

    with pytest.raises(httpx.TimeoutException):
        atlas.post("video", {"prompt": "x"})
