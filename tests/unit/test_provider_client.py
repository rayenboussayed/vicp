"""Tests for the provider HTTP client layer; every request runs offline via httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from vicp.core.provider_client import (
    PROVIDER_BASE_URLS,
    ProviderClient,
    ProviderRequest,
    build_request,
    parse_response,
)

_AUDIO = {"tts", "music", "sfx"}

# provider, capability, endpoint path, auth header name, auth value prefix
_CASES: list[tuple[str, str, str, str, str]] = [
    ("fal", "video_gen", "/fal-ai/kling-video", "Authorization", "Key "),
    ("fal", "image_gen", "/fal-ai/flux/schnell", "Authorization", "Key "),
    ("elevenlabs", "tts", "/v1/text-to-speech", "xi-api-key", ""),
    ("elevenlabs", "music", "/v1/music", "xi-api-key", ""),
    ("elevenlabs", "sfx", "/v1/sound-generation", "xi-api-key", ""),
    ("openai", "tts", "/v1/audio/speech", "Authorization", "Bearer "),
    ("openai", "image_gen", "/v1/images/generations", "Authorization", "Bearer "),
]


def _recording_transport(sent: list[httpx.Request], response: httpx.Response | None = None) -> httpx.MockTransport:
    """A transport that records every request and answers with ``response`` (or an empty JSON 200)."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return response if response is not None else httpx.Response(200, json={})

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(("provider", "capability", "path", "header", "scheme"), _CASES)
def test_post_builds_request_per_provider_and_capability(
    provider: str, capability: str, path: str, header: str, scheme: str
) -> None:
    sent: list[httpx.Request] = []
    transport = _recording_transport(sent, httpx.Response(200, json={"url": "https://cdn.example/a.mp4"}))
    client = ProviderClient(transport=transport)
    payload = {"prompt": "a cat", "n": 1}

    out = client.post(build_request(provider, capability, payload, api_key="sk-test"))

    request = sent[0]
    assert request.method == "POST"
    assert str(request.url) == PROVIDER_BASE_URLS[provider] + path
    assert request.headers[header] == f"{scheme}sk-test"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == payload
    assert out["meta"] == {"provider": provider, "capability": capability}
    primary = "audio_url" if capability in _AUDIO else "asset_url"
    assert out[primary] == "https://cdn.example/a.mp4"


@pytest.mark.parametrize(("provider", "capability", "header"), [(p, c, h) for p, c, _, h, _ in _CASES])
def test_no_auth_header_without_key(provider: str, capability: str, header: str) -> None:
    sent: list[httpx.Request] = []
    client = ProviderClient(transport=_recording_transport(sent))

    client.post(build_request(provider, capability, {"prompt": "x"}))

    assert header.lower() not in {name.lower() for name in sent[0].headers}


def test_build_request_copies_payload_and_sets_headers() -> None:
    payload = {"prompt": "x"}
    req = build_request("openai", "image_gen", payload, api_key="sk-1")

    assert isinstance(req, ProviderRequest)
    assert (req.provider, req.capability) == ("openai", "image_gen")
    assert req.headers == {"Authorization": "Bearer sk-1"}
    assert req.payload == payload
    assert req.payload is not payload


def test_build_request_without_key_has_no_headers() -> None:
    req = build_request("elevenlabs", "tts", {"text": "hi"})
    assert req.headers == {}


def test_request_repr_hides_headers() -> None:
    req = build_request("openai", "tts", {"input": "hi"}, api_key="sk-secret")
    assert "sk-secret" not in repr(req)


@pytest.mark.parametrize(
    ("provider", "capability", "message"),
    [("nope", "tts", "unknown provider"), ("fal", "tts", "does not support")],
)
def test_unknown_provider_or_capability(provider: str, capability: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_request(provider, capability, {})
    with pytest.raises(ValueError, match=message):
        parse_response(provider, capability, {})
    client = ProviderClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})))
    with pytest.raises(ValueError, match=message):
        client.post(ProviderRequest(provider=provider, capability=capability, payload={}))


@pytest.mark.parametrize(
    ("provider", "capability", "data", "primary", "expected"),
    [
        (
            "fal",
            "video_gen",
            {"video": {"url": "https://cdn.example/v.mp4"}},
            "asset_url",
            "https://cdn.example/v.mp4",
        ),
        (
            "fal",
            "image_gen",
            {"images": [{"url": "https://cdn.example/i.png"}]},
            "asset_url",
            "https://cdn.example/i.png",
        ),
        (
            "elevenlabs",
            "tts",
            {"audio_url": "https://cdn.example/a.mp3"},
            "audio_url",
            "https://cdn.example/a.mp3",
        ),
        ("elevenlabs", "music", {"audio": "https://cdn.example/m.mp3"}, "audio_url", "https://cdn.example/m.mp3"),
        ("elevenlabs", "sfx", {"url": "https://cdn.example/s.mp3"}, "audio_url", "https://cdn.example/s.mp3"),
        (
            "openai",
            "image_gen",
            {"data": [{"url": "https://cdn.example/o.png"}]},
            "asset_url",
            "https://cdn.example/o.png",
        ),
        ("openai", "tts", {"url": "https://cdn.example/o.mp3"}, "audio_url", "https://cdn.example/o.mp3"),
    ],
)
def test_parse_response_per_provider(
    provider: str, capability: str, data: dict[str, object], primary: str, expected: str
) -> None:
    out = parse_response(provider, capability, data)
    assert out[primary] == expected
    assert out["meta"]["provider"] == provider
    assert out["meta"]["capability"] == capability


def test_parse_response_tolerates_missing_keys() -> None:
    out = parse_response("fal", "video_gen", {})

    assert out == {"meta": {"provider": "fal", "capability": "video_gen"}}


def test_parse_response_walks_nested_shapes() -> None:
    out = parse_response("fal", "image_gen", {"images": [{"url": None}, "https://cdn.example/second.png"]})

    assert out["asset_url"] == "https://cdn.example/second.png"


def test_parse_response_falls_back_to_later_keys() -> None:
    out = parse_response("fal", "video_gen", {"video": {}, "url": "https://cdn.example/fallback.mp4"})

    assert out["asset_url"] == "https://cdn.example/fallback.mp4"


@pytest.mark.parametrize("data", [{}, {"video": []}, {"video": 42}, {"video": {"url": ""}}])
def test_parse_response_ignores_unusable_values(data: dict[str, object]) -> None:
    out = parse_response("fal", "video_gen", data)

    assert "asset_url" not in out
    assert out["meta"]["provider"] == "fal"


def test_parse_response_carries_meta_and_text() -> None:
    out = parse_response(
        "elevenlabs",
        "music",
        {
            "audio_url": "https://cdn.example/m.mp3",
            "text": "la la",
            "request_id": "req-1",
            "duration": 12.5,
            "created": 7,
            "seed": True,
        },
    )

    assert out["audio_url"] == "https://cdn.example/m.mp3"
    assert out["text"] == "la la"
    assert out["meta"] == {
        "provider": "elevenlabs",
        "capability": "music",
        "request_id": "req-1",
        "duration": 12.5,
        "created": 7,
    }


@pytest.mark.parametrize("text", ["", 3])
def test_parse_response_skips_empty_or_non_string_text(text: object) -> None:
    assert "text" not in parse_response("elevenlabs", "music", {"text": text})


def test_post_success_parses_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/images/generations"
        return httpx.Response(200, json={"data": [{"url": "https://cdn.example/img.png"}], "created": 123})

    client = ProviderClient(transport=httpx.MockTransport(handler))
    out = client.post(build_request("openai", "image_gen", {"prompt": "cat"}))

    assert out["asset_url"] == "https://cdn.example/img.png"
    assert out["meta"] == {"provider": "openai", "capability": "image_gen", "created": 123}


def test_post_wraps_non_dict_json() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=[{"url": "https://cdn.example/x.png"}]))
    out = ProviderClient(transport=transport).post(build_request("fal", "image_gen", {}))

    assert out["asset_url"] == "https://cdn.example/x.png"


def test_post_http_error_raises_with_status_and_body() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(502, text="bad gateway"))
    client = ProviderClient(transport=transport)

    with pytest.raises(RuntimeError, match="502") as excinfo:
        client.post(build_request("fal", "video_gen", {"prompt": "x"}, api_key="sk-test"))

    message = str(excinfo.value)
    assert "bad gateway" in message
    assert "sk-test" not in message


def test_post_non_json_response_raises() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>"))

    with pytest.raises(RuntimeError, match="not JSON"):
        ProviderClient(transport=transport).post(build_request("openai", "tts", {}))


def test_post_timeout_propagates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out", request=request)

    client = ProviderClient(transport=httpx.MockTransport(handler), timeout=0.01)

    with pytest.raises(httpx.TimeoutException):
        client.post(build_request("elevenlabs", "tts", {"text": "hi"}))


def test_error_message_redacts_api_key() -> None:
    key = "sk-super-secret"
    body = f"Authorization: Bearer {key} was rejected; token {key} is invalid"
    transport = httpx.MockTransport(lambda request: httpx.Response(401, text=body))
    client = ProviderClient(transport=transport)

    with pytest.raises(RuntimeError) as excinfo:
        client.post(build_request("openai", "tts", {"input": "hi"}, api_key=key))

    message = str(excinfo.value)
    assert "401" in message
    assert key not in message
    assert "Bearer" not in message
    assert message.count("[redacted]") == 2


def test_error_body_keeps_non_secret_values() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(500, text="trace-1 failed"))
    req = ProviderRequest(
        provider="openai", capability="tts", payload={}, headers={"Authorization": "", "X-Trace": "trace-1"}
    )

    with pytest.raises(RuntimeError, match="trace-1"):
        ProviderClient(transport=transport).post(req)


def test_error_message_handles_scheme_only_auth_header() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(403, text="denied"))
    req = ProviderRequest(provider="openai", capability="tts", payload={}, headers={"Authorization": "Bearer "})

    with pytest.raises(RuntimeError, match="denied"):
        ProviderClient(transport=transport).post(req)


def test_custom_base_url_overrides_default() -> None:
    sent: list[httpx.Request] = []
    client = ProviderClient(base_urls={"openai": "https://proxy.example/"}, transport=_recording_transport(sent))

    client.post(build_request("openai", "tts", {"input": "hi"}))

    assert str(sent[0].url) == "https://proxy.example/v1/audio/speech"


# New providers: provider, capability, endpoint path, auth header, auth prefix, static headers.
_HTTP_CASES: list[tuple[str, str, str, str, str, dict[str, str]]] = [
    ("kling", "video_gen", "/v1/videos/text2video", "Authorization", "Bearer ", {}),
    ("kling", "image_gen", "/v1/images/generations", "Authorization", "Bearer ", {}),
    ("seedance", "video_gen", "/api/v3/contents/generations/tasks", "Authorization", "Bearer ", {}),
    ("seedance", "image_gen", "/api/v3/images/generations", "Authorization", "Bearer ", {}),
    ("runway", "video_gen", "/v1/image_to_video", "Authorization", "Bearer ", {"X-Runway-Version": "2024-11-06"}),
    (
        "veo",
        "video_gen",
        "/v1beta/models/veo-3.1-generate-preview:predictLongRunning",
        "x-goog-api-key",
        "",
        {},
    ),
    ("grok", "image_gen", "/v1/images/generations", "Authorization", "Bearer ", {}),
    ("heygen", "video_gen", "/v2/video/generate", "X-Api-Key", "", {}),
    ("heygen", "tts", "/v3/models/audio/tts", "X-Api-Key", "", {}),
    ("mureka", "music", "/v1/song/generate", "Authorization", "Bearer ", {}),
    ("luma", "video_gen", "/dream-machine/v1/generations", "Authorization", "Bearer ", {}),
    ("pika", "video_gen", "/v1/media/pika/pika-2.5/text-to-video", "X-API-Key", "", {}),
    ("ideogram", "image_gen", "/v2/image/generate/ideogram-4-5", "Api-Key", "", {}),
    ("dashscope", "tts", "/api/v1/services/aigc/multimodal-generation/generation", "Authorization", "Bearer ", {}),
    ("assemblyai", "stt", "/v2/transcript", "Authorization", "", {}),
    ("sora", "video_gen", "/v1/videos", "Authorization", "Bearer ", {}),
    ("vidu", "video_gen", "/ent/v2/text2video", "Authorization", "Token ", {}),
    ("cogvideo", "video_gen", "/api/paas/v4/videos/generations", "Authorization", "Bearer ", {}),
    (
        "wan",
        "video_gen",
        "/api/v1/services/aigc/video-generation/video-synthesis",
        "Authorization",
        "Bearer ",
        {"X-DashScope-Async": "enable"},
    ),
    ("grok", "video_gen", "/v1/videos/generations", "Authorization", "Bearer ", {}),
    ("hunyuan", "video_gen", "/v1/wand/hunyuan-video/generation", "Authorization", "Bearer ", {}),
    ("higgsfield", "video_gen", "/higgsfield/cinema-studio/4.0", "Authorization", "Key ", {}),
    ("ltx", "video_gen", "/v2/text-to-video", "Authorization", "Bearer ", {}),
]


@pytest.mark.parametrize(("provider", "capability", "path", "header", "scheme", "extra_headers"), _HTTP_CASES)
def test_new_provider_request_building(
    provider: str,
    capability: str,
    path: str,
    header: str,
    scheme: str,
    extra_headers: dict[str, str],
) -> None:
    """Each new provider gets one JSON POST: base URL + path, its auth header and the payload."""
    sent: list[httpx.Request] = []
    client = ProviderClient(transport=_recording_transport(sent))
    payload = {"prompt": "a cat", "n": 1}

    client.post(build_request(provider, capability, payload, api_key="sk-test"))

    request = sent[0]
    assert request.method == "POST"
    assert str(request.url) == PROVIDER_BASE_URLS[provider] + path
    assert request.headers[header] == f"{scheme}sk-test"
    assert request.headers["content-type"] == "application/json"
    for name, value in extra_headers.items():
        assert request.headers[name] == value
    assert json.loads(request.content) == payload


# New providers: provider, capability, a typical provider response, the expected key, its value.
_PARSE_CASES: list[tuple[str, str, dict[str, object], str, str]] = [
    (
        "kling",
        "video_gen",
        {"data": {"task_id": "t-1", "task_result": {"videos": [{"id": "v-1", "url": "https://cdn.example/k.mp4"}]}}},
        "asset_url",
        "https://cdn.example/k.mp4",
    ),
    (
        "kling",
        "image_gen",
        {"data": {"task_result": {"images": [{"index": 0, "url": "https://cdn.example/k.png"}]}}},
        "asset_url",
        "https://cdn.example/k.png",
    ),
    (
        "seedance",
        "video_gen",
        {"id": "cgt-1", "status": "succeeded", "content": {"video_url": "https://cdn.example/s.mp4"}},
        "asset_url",
        "https://cdn.example/s.mp4",
    ),
    (
        "seedance",
        "image_gen",
        {"data": [{"url": "https://cdn.example/s.png"}]},
        "asset_url",
        "https://cdn.example/s.png",
    ),
    (
        "runway",
        "video_gen",
        {"id": "task-1", "status": "SUCCEEDED", "output": ["https://cdn.example/r.mp4"]},
        "asset_url",
        "https://cdn.example/r.mp4",
    ),
    (
        "veo",
        "video_gen",
        {
            "name": "operations/abc",
            "done": True,
            "response": {"generatedVideos": [{"video": {"uri": "https://cdn.example/v.mp4"}}]},
        },
        "asset_url",
        "https://cdn.example/v.mp4",
    ),
    (
        "grok",
        "image_gen",
        {"data": [{"url": "https://cdn.example/g.jpg", "revised_prompt": "a cat"}]},
        "asset_url",
        "https://cdn.example/g.jpg",
    ),
    (
        "heygen",
        "video_gen",
        {"data": {"video_id": "vid-1", "status": "completed", "video_url": "https://cdn.example/h.mp4"}},
        "asset_url",
        "https://cdn.example/h.mp4",
    ),
    (
        "heygen",
        "tts",
        {"data": {"audio_url": "https://cdn.example/h.wav", "duration": 2.5}},
        "audio_url",
        "https://cdn.example/h.wav",
    ),
    (
        "mureka",
        "music",
        {"id": "song-1", "status": "succeeded", "choices": [{"url": "https://cdn.example/m.mp3"}]},
        "audio_url",
        "https://cdn.example/m.mp3",
    ),
    (
        "luma",
        "video_gen",
        {"id": "gen-1", "state": "completed", "assets": {"video": "https://cdn.example/l.mp4"}},
        "asset_url",
        "https://cdn.example/l.mp4",
    ),
    (
        "pika",
        "video_gen",
        {
            "id": "media-1",
            "status": "completed",
            "output": {"media_type": "video", "video": {"url": "https://cdn.example/p.mp4"}},
        },
        "asset_url",
        "https://cdn.example/p.mp4",
    ),
    (
        "ideogram",
        "image_gen",
        {"generation_id": "g-1", "data": [{"url": "https://cdn.example/i.png", "seed": 1}]},
        "asset_url",
        "https://cdn.example/i.png",
    ),
    (
        "dashscope",
        "tts",
        {"request_id": "req-1", "output": {"audio": {"url": "https://cdn.example/d.wav"}}},
        "audio_url",
        "https://cdn.example/d.wav",
    ),
    (
        "assemblyai",
        "stt",
        {"id": "t-1", "status": "completed", "audio_url": "https://cdn.example/in.mp3", "text": "hello"},
        "text",
        "hello",
    ),
    (
        "vidu",
        "video_gen",
        {"task_id": "v-1", "state": "success", "creations": [{"id": "c-1", "url": "https://cdn.example/vd.mp4"}]},
        "asset_url",
        "https://cdn.example/vd.mp4",
    ),
    (
        "cogvideo",
        "video_gen",
        {
            "request_id": "req-1",
            "task_status": "SUCCESS",
            "video_result": [{"url": "https://cdn.example/cg.mp4", "cover_image_url": "https://cdn.example/cg.jpg"}],
        },
        "asset_url",
        "https://cdn.example/cg.mp4",
    ),
    (
        "wan",
        "video_gen",
        {
            "request_id": "req-2",
            "output": {"task_id": "t-2", "task_status": "SUCCEEDED", "video_url": "https://cdn.example/w.mp4"},
        },
        "asset_url",
        "https://cdn.example/w.mp4",
    ),
    (
        "grok",
        "video_gen",
        {
            "status": "done",
            "model": "grok-imagine-video-1.5",
            "video": {"url": "https://cdn.example/gr.mp4", "duration": 8},
        },
        "asset_url",
        "https://cdn.example/gr.mp4",
    ),
    (
        "hunyuan",
        "video_gen",
        {
            "task_id": "251435731-WandVideo",
            "status": "succeeded",
            "videos": [{"url": "https://cdn.example/hy.mp4", "audio_url": ""}],
        },
        "asset_url",
        "https://cdn.example/hy.mp4",
    ),
    (
        "higgsfield",
        "video_gen",
        {"status": "completed", "request_id": "req-1", "video": {"url": "https://cdn.example/hf.mp4"}},
        "asset_url",
        "https://cdn.example/hf.mp4",
    ),
    (
        "ltx",
        "video_gen",
        {"id": "job-1", "status": "completed", "result": {"video_url": "https://cdn.example/ltx.mp4"}},
        "asset_url",
        "https://cdn.example/ltx.mp4",
    ),
]


@pytest.mark.parametrize(("provider", "capability", "data", "primary", "expected"), _PARSE_CASES)
def test_new_provider_response_parsing(
    provider: str, capability: str, data: dict[str, object], primary: str, expected: str
) -> None:
    out = parse_response(provider, capability, data)

    assert out[primary] == expected
    assert out["meta"]["provider"] == provider
    assert out["meta"]["capability"] == capability


def test_new_provider_unsupported_capability_raises() -> None:
    with pytest.raises(ValueError, match="does not support"):
        build_request("runway", "tts", {})
    with pytest.raises(ValueError, match="does not support"):
        parse_response("runway", "tts", {})


@pytest.mark.parametrize(
    ("provider", "capability"),
    [
        ("luma", "tts"),
        ("assemblyai", "video_gen"),
        ("grok", "tts"),
        ("hunyuan", "tts"),
        ("higgsfield", "image_gen"),
        ("ltx", "image_gen"),
    ],
)
def test_added_provider_unsupported_capability_raises(provider: str, capability: str) -> None:
    with pytest.raises(ValueError, match="does not support"):
        build_request(provider, capability, {})
    with pytest.raises(ValueError, match="does not support"):
        parse_response(provider, capability, {})


@pytest.mark.parametrize(
    ("provider", "data", "meta"),
    [
        ("grok", {"request_id": "req-1"}, {"request_id": "req-1"}),
        ("hunyuan", {"task_id": "t-1", "created": 1}, {"task_id": "t-1", "created": 1}),
        ("higgsfield", {"status": "queued", "request_id": "req-1"}, {"status": "queued", "request_id": "req-1"}),
        ("ltx", {"id": "job-1", "created_at": "2026-01-15T10:00:00Z"}, {"id": "job-1"}),
    ],
)
def test_new_video_submit_envelopes_keep_metadata_without_a_url(
    provider: str, data: dict[str, object], meta: dict[str, object]
) -> None:
    """Each async video API answers the submit call with an id/status, not the finished clip."""
    out = parse_response(provider, "video_gen", data)

    assert "asset_url" not in out
    assert out["meta"] == {"provider": provider, "capability": "video_gen", **meta}


def test_provider_static_header_without_a_key() -> None:
    sent: list[httpx.Request] = []
    client = ProviderClient(transport=_recording_transport(sent))

    client.post(build_request("runway", "video_gen", {"promptText": "x"}))

    assert sent[0].headers["X-Runway-Version"] == "2024-11-06"
    assert "authorization" not in {name.lower() for name in sent[0].headers}


@pytest.mark.parametrize(
    ("provider", "capability", "data"),
    [
        ("veo", "video_gen", {"response": {}}),
        ("kling", "video_gen", {"data": {"task_result": {"videos": []}}}),
        ("mureka", "music", {"choices": [{}]}),
        ("assemblyai", "stt", {"status": "queued", "audio_url": "https://cdn.example/in.mp3", "text": None}),
    ],
)
def test_new_provider_parse_tolerates_missing_keys(provider: str, capability: str, data: dict[str, object]) -> None:
    out = parse_response(provider, capability, data)

    assert "asset_url" not in out
    assert "audio_url" not in out
    assert out["meta"]["provider"] == provider


def test_parse_response_reads_task_ids_from_envelopes() -> None:
    kling = parse_response("kling", "video_gen", {"data": {"task_id": "t-1", "task_result": {}}})
    heygen = parse_response("heygen", "video_gen", {"data": {"video_id": "v-1"}})

    assert kling["meta"]["task_id"] == "t-1"
    assert heygen["meta"]["video_id"] == "v-1"


def test_error_message_redacts_google_api_key() -> None:
    key = "AIza-super-secret"
    transport = httpx.MockTransport(lambda request: httpx.Response(400, text=f"key {key} rejected"))

    with pytest.raises(RuntimeError) as excinfo:
        ProviderClient(transport=transport).post(build_request("veo", "video_gen", {}, api_key=key))

    message = str(excinfo.value)
    assert "400" in message
    assert key not in message
    assert "[redacted]" in message


def test_error_message_redacts_ideogram_api_key() -> None:
    key = "ideo-super-secret"
    transport = httpx.MockTransport(lambda request: httpx.Response(401, text=f"Api-Key {key} rejected"))

    with pytest.raises(RuntimeError) as excinfo:
        ProviderClient(transport=transport).post(build_request("ideogram", "image_gen", {"prompt": "x"}, api_key=key))

    message = str(excinfo.value)
    assert "401" in message
    assert key not in message
    assert "[redacted]" in message


def test_sora_parse_keeps_job_metadata_without_a_url() -> None:
    """Sora's POST creates a job; the file is fetched from /v1/videos/{id}/content, so there is no URL yet."""
    out = parse_response(
        "sora",
        "video_gen",
        {"id": "video_123", "object": "video", "model": "sora-2", "status": "queued", "progress": 0},
    )

    assert "asset_url" not in out
    assert out["meta"] == {
        "provider": "sora",
        "capability": "video_gen",
        "id": "video_123",
        "model": "sora-2",
        "status": "queued",
    }


def test_new_video_endpoints_have_provider_env_keys() -> None:
    from vicp.core.routing import PROVIDER_ENV_KEYS

    for provider in ("luma", "pika", "sora", "vidu", "cogvideo", "wan", "hunyuan", "ltx", "higgsfield"):
        assert provider in PROVIDER_ENV_KEYS
    assert PROVIDER_ENV_KEYS["sora"] == "OPENAI_API_KEY"
    assert PROVIDER_ENV_KEYS["wan"] == "DASHSCOPE_API_KEY"
    assert PROVIDER_ENV_KEYS["hunyuan"] == "HUNYUAN_API_KEY"
    assert PROVIDER_ENV_KEYS["ltx"] == "LTX_API_KEY"
    assert PROVIDER_ENV_KEYS["higgsfield"] == "HF_API_KEY"
