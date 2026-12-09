"""Tests for the provider generation path.

Every call runs offline: dry runs have no transport and no key, and posted
requests go through ``httpx.MockTransport`` (or a monkeypatched dispatch that
injects one), so no test ever touches the network.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import httpx
import pytest
from mcp import Client

from vicp import mcp_server
from vicp.core import provider_engine
from vicp.core.provider_engine import GenerationResult, engine_status, generate
from vicp.core.routing import PROVIDER_ENV_KEYS
from vicp.service import Service

pytestmark = pytest.mark.anyio


def _clear_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in PROVIDER_ENV_KEYS.values():
        monkeypatch.delenv(variable, raising=False)


def _recording_transport(sent: list[httpx.Request], response: httpx.Response) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return response

    return httpx.MockTransport(handler)


async def call(c: Client, tool: str, **args: Any) -> Any:
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content[0].text  # type: ignore[union-attr]
    return r.structured_content if r.structured_content is not None else r.content


def test_dry_run_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)

    result = generate("tts", {"text": "hello"}, user_pref="elevenlabs")

    assert isinstance(result, GenerationResult)
    assert result.ok is True and result.dry_run is True
    assert result.provider == "elevenlabs" and result.capability == "tts"
    assert result.error == "" and result.audio_url is None and result.asset_url is None
    template = result.meta["request"]
    assert template["path"] == "/v1/text-to-speech"
    assert template["url"] == "https://api.elevenlabs.io/v1/text-to-speech"
    assert template["headers"] == {"xi-api-key": "<redacted>"}
    assert template["payload"] == {"text": "hello"}


def test_generate_posts_through_the_transport_and_parses_the_response() -> None:
    sent: list[httpx.Request] = []
    transport = _recording_transport(
        sent, httpx.Response(200, json={"audio_url": "https://cdn.example/voice.mp3", "request_id": "req-1"})
    )

    result = generate("tts", {"text": "hello"}, transport=transport, api_key="sk-test", user_pref="elevenlabs")

    assert result.ok is True and result.dry_run is False
    assert result.provider == "elevenlabs" and result.capability == "tts"
    assert result.audio_url == "https://cdn.example/voice.mp3"
    assert result.asset_url is None and result.text is None
    assert result.meta == {"provider": "elevenlabs", "capability": "tts", "request_id": "req-1"}
    assert str(sent[0].url) == "https://api.elevenlabs.io/v1/text-to-speech"
    assert sent[0].headers["xi-api-key"] == "sk-test"
    assert json.loads(sent[0].content) == {"text": "hello"}
    assert "sk-test" not in json.dumps(asdict(result))


@pytest.mark.parametrize("capability", ["nope", ""])
def test_unknown_capability_is_an_error_result(capability: str) -> None:
    result = generate(capability, {})

    assert result.ok is False and result.dry_run is False
    assert result.capability == capability
    assert "unknown capability" in result.error


def test_provider_error_redacts_the_key() -> None:
    sent: list[httpx.Request] = []
    transport = _recording_transport(sent, httpx.Response(500, text="upstream failed for sk-secret"))

    result = generate("tts", {"text": "hello"}, transport=transport, api_key="sk-secret", user_pref="elevenlabs")

    assert result.ok is False and result.provider == "elevenlabs"
    assert "HTTP 500" in result.error
    assert "sk-secret" not in result.error
    assert "[redacted]" in result.error


def test_transport_error_redacts_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("connection lost while using sk-secret")

    monkeypatch.setattr(provider_engine, "dispatch", broken)

    result = generate("tts", {"text": "hello"}, api_key="sk-secret")

    assert result.ok is False
    assert "sk-secret" not in result.error
    assert "[redacted]" in result.error


def test_engine_status_lists_key_presence_but_never_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-env-secret")

    status = engine_status()

    assert set(status) == {"providers", "local_engines"}
    assert status["providers"]["elevenlabs"] == {"key_env": "ELEVENLABS_API_KEY", "configured": True}
    assert status["providers"]["fal"] == {"key_env": "FAL_KEY", "configured": False}
    local = status["local_engines"]
    assert "coqui" in local["providers"] and "local_wan" in local["providers"]
    assert local["device_tier"] in {"weak", "middle", "strong"}
    assert isinstance(local["capabilities"], list) and local["capabilities"]
    assert "sk-env-secret" not in json.dumps(status)


async def test_tts_tool_provider_path_is_a_dry_run_without_keys(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create"))["id"]
        job = await call(c, "tts", session_id=sid, text="hello", provider="elevenlabs", wait_s=120)

    assert job["status"] == "done"
    result = job["result"]
    assert result["provider"] == "elevenlabs" and result["ok"] is True and result["dry_run"] is True
    assert result["meta"]["request"]["path"] == "/v1/text-to-speech"
    assert result["audio_url"] is None


async def test_tts_tool_generates_through_a_provider(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[httpx.Request] = []
    mock_transport = _recording_transport(sent, httpx.Response(200, json={"audio_url": "https://cdn.example/v.mp3"}))
    real_dispatch = provider_engine.dispatch

    def dispatch_with_transport(
        capability: str,
        payload: dict[str, Any],
        *,
        transport: httpx.BaseTransport | None = None,
        api_key: str | None = None,
        user_pref: str | None = None,
    ) -> dict[str, Any]:
        return real_dispatch(capability, payload, transport=mock_transport, api_key="sk-test", user_pref=user_pref)

    monkeypatch.setattr(provider_engine, "dispatch", dispatch_with_transport)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create"))["id"]
        job = await call(c, "tts", session_id=sid, text="hello", provider="elevenlabs", wait_s=120)

    assert job["status"] == "done"
    assert job["result"]["provider"] == "elevenlabs"
    assert job["result"]["audio_url"] == "https://cdn.example/v.mp3"
    assert job["result"]["dry_run"] is False
    assert str(sent[0].url) == "https://api.elevenlabs.io/v1/text-to-speech"
    assert sent[0].headers["xi-api-key"] == "sk-test"


async def test_sfx_tool_provider_path_is_a_dry_run_without_keys(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create"))["id"]
        job = await call(c, "sfx", session_id=sid, name="pop", provider="elevenlabs", wait_s=120)

    assert job["status"] == "done"
    result = job["result"]
    assert result["provider"] == "elevenlabs" and result["ok"] is True and result["dry_run"] is True
    assert result["meta"]["request"]["path"] == "/v1/sound-generation"
    assert result["meta"]["request"]["payload"] == {"text": "pop"}
    assert result["audio_url"] is None


async def test_image_generate_tool_is_a_dry_run_without_keys(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        result = await call(c, "image_generate", prompt="a cat", provider="openai")

    assert result["provider"] == "openai" and result["ok"] is True and result["dry_run"] is True
    template = result["meta"]["request"]
    assert template["path"] == "/v1/images/generations"
    assert template["payload"] == {"prompt": "a cat"}
    assert template["headers"] == {"Authorization": "Bearer <redacted>"}
    assert result["asset_url"] is None


async def test_image_generate_needs_confirmation_over_the_threshold(
    svc: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_provider_keys(monkeypatch)
    monkeypatch.setattr(
        mcp_server, "APPROVAL_THRESHOLD", mcp_server.ApprovalThreshold(threshold_usd=0.0, require_approval_above=True)
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        refused = await c.call_tool("image_generate", {"prompt": "a cat"})
        assert refused.is_error
        assert "image_generate" in refused.content[0].text and "confirmed=True" in refused.content[0].text  # type: ignore[union-attr]
        result = await call(c, "image_generate", prompt="a cat", provider="openai", confirmed=True)

    assert result["dry_run"] is True and result["asset_url"] is None


@pytest.mark.parametrize(
    ("tool", "provider", "path", "auth_header", "auth_value"),
    [
        ("video_generate", "fal", "/fal-ai/kling-video", "Authorization", "Key <redacted>"),
        ("music_generate", "elevenlabs", "/v1/music", "xi-api-key", "<redacted>"),
    ],
)
async def test_video_and_music_generate_are_dry_runs_without_keys(
    svc: Service,
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    provider: str,
    path: str,
    auth_header: str,
    auth_value: str,
) -> None:
    _clear_provider_keys(monkeypatch)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        result = await call(c, tool, prompt="a cat", provider=provider)

    assert result["provider"] == provider and result["ok"] is True and result["dry_run"] is True
    template = result["meta"]["request"]
    assert template["path"] == path
    assert template["payload"] == {"prompt": "a cat"}
    assert template["headers"] == {auth_header: auth_value}
    assert result["asset_url"] is None and result["audio_url"] is None


@pytest.mark.parametrize(("tool", "provider"), [("video_generate", "fal"), ("music_generate", "elevenlabs")])
async def test_video_and_music_generate_need_confirmation_over_the_threshold(
    svc: Service, monkeypatch: pytest.MonkeyPatch, tool: str, provider: str
) -> None:
    _clear_provider_keys(monkeypatch)
    monkeypatch.setattr(
        mcp_server, "APPROVAL_THRESHOLD", mcp_server.ApprovalThreshold(threshold_usd=0.0, require_approval_above=True)
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        refused = await c.call_tool(tool, {"prompt": "a cat"})
        assert refused.is_error
        assert tool in refused.content[0].text and "confirmed=True" in refused.content[0].text  # type: ignore[union-attr]
        result = await call(c, tool, prompt="a cat", provider=provider, confirmed=True)

    assert result["dry_run"] is True and result["asset_url"] is None and result["audio_url"] is None


async def test_provider_engine_status_tool_lists_keys_but_never_the_key(
    svc: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-env-secret")
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        status = await call(c, "provider_engine_status")

    assert status["providers"]["elevenlabs"] == {"key_env": "ELEVENLABS_API_KEY", "configured": True}
    assert status["providers"]["fal"] == {"key_env": "FAL_KEY", "configured": False}
    assert "sk-env-secret" not in json.dumps(status)
