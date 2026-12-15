"""Tests for provider HTTP adapters, registry completeness, and selection helpers."""

from __future__ import annotations

import contextlib
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from vicp.core.budget import Budget, BudgetMode
from vicp.core.providers import (
    HttpProviderAdapter,
    ProviderScore,
    ProviderSpec,
    ProviderUnavailableError,
    elevenlabs_adapter,
    elevenlabs_tts_path,
    elevenlabs_tts_payload,
    fal_adapter,
    fal_poll,
    fal_result,
    fal_result_path,
    fal_status_path,
    fal_submit,
    fal_submit_path,
    fal_submit_payload,
    find_fallback,
    get_available,
    heygen_adapter,
    heygen_avatar_payload,
    heygen_image_payload,
    heygen_submit,
    heygen_video_status,
    heygen_video_status_path,
    heygen_videos_path,
    normalize_context,
    openai_adapter,
    openai_chat,
    openai_chat_path,
    openai_chat_payload,
    openai_tts_path,
    openai_tts_payload,
    select_provider,
    support_envelope,
)
from vicp.core.providers.selector import WEIGHTS

FAKE_KEY = "fake-test-key-12345"


# ---------------------------------------------------------------------------
# Selection helpers (selector.py)
# ---------------------------------------------------------------------------


def _dominant_specs() -> list[ProviderSpec]:
    return [
        ProviderSpec(name="a", capabilities={"tts"}, quality=1.0, cost_per_unit=0.0, latency_ms=1),
        ProviderSpec(name="b", capabilities={"tts"}, quality=0.9, cost_per_unit=0.01, latency_ms=10),
        ProviderSpec(name="c", capabilities={"tts"}, quality=0.0, cost_per_unit=1.0, latency_ms=10000),
    ]


def test_explain_totals_match_sum_of_contributions() -> None:
    result = select_provider("tts", _dominant_specs(), required_capabilities={"tts"})
    assert result is not None
    explained = result.explain()
    assert explained["total"] == pytest.approx(result.total)
    contributions = sum(value for key, value in explained.items() if key != "total")
    assert contributions == pytest.approx(result.total, abs=1e-3)
    assert list(explained) == ["total", *WEIGHTS]


def test_explain_includes_extra_keys_sorted() -> None:
    score = ProviderScore(provider="x", total=1.0, breakdown={"z_extra": 0.25, "a_extra": 0.25, "task_fit": 0.5})
    explained = score.explain()
    assert explained["a_extra"] == 0.25
    assert explained["z_extra"] == 0.25
    assert explained["output_quality"] == 0.0
    assert list(explained)[-2:] == ["a_extra", "z_extra"]


def test_find_fallback_excludes_given_names() -> None:
    specs = _dominant_specs()
    best = select_provider("tts", specs, required_capabilities={"tts"})
    assert best is not None and best.provider == "a"

    fallback = find_fallback(specs, "tts", {"a"})
    assert fallback is not None and fallback.provider == "b"

    next_fallback = find_fallback(specs, "tts", {"a", "b"})
    assert next_fallback is not None and next_fallback.provider == "c"

    explicit = find_fallback(specs, "tts", {"a"}, required_capabilities={"tts"})
    assert explicit is not None and explicit.provider == "b"

    assert find_fallback(specs, "tts", {"a", "b", "c"}) is None


def test_normalize_context_keyword_mapping_is_deterministic() -> None:
    expected = {"animation_affinity": 1.0, "live_action_affinity": 1.0, "cost_pref": 1.0}
    assert normalize_context("Pixar animated CHEAP cinematic") == expected
    assert normalize_context("pixar ANIMATION cheap") == {
        "animation_affinity": 1.0,
        "cost_pref": 1.0,
    }
    assert normalize_context("pixar photoreal high quality cheap fast reliable") == {
        "animation_affinity": 1.0,
        "live_action_affinity": 1.0,
        "quality_pref": 1.0,
        "cost_pref": 1.0,
        "latency_pref": 1.0,
        "reliability_pref": 1.0,
    }
    assert normalize_context("") == {}
    assert normalize_context("hello world") == {}


def test_select_provider_empty_context_matches_default() -> None:
    specs = [
        ProviderSpec(name="a", capabilities={"tts"}, quality=0.9, cost_per_unit=0.1, latency_ms=100),
        ProviderSpec(name="b", capabilities={"tts"}, quality=0.5, cost_per_unit=0.01, latency_ms=50),
    ]
    default = select_provider("tts", specs, required_capabilities={"tts"})
    empty = select_provider("tts", specs, required_capabilities={"tts"}, context="")
    blank = select_provider("tts", specs, required_capabilities={"tts"}, context="   ")
    unrelated = select_provider("tts", specs, required_capabilities={"tts"}, context="zebra giraffe")
    assert default is not None
    for other in (empty, blank, unrelated):
        assert other is not None
        assert other.provider == default.provider
        assert other.total == default.total
        assert other.breakdown == default.breakdown


def _style_specs(first: str, second: str) -> list[ProviderSpec]:
    def make(name: str) -> ProviderSpec:
        return ProviderSpec(name=name, capabilities={"video_gen"}, quality=0.8, cost_per_unit=0.05, latency_ms=1000)

    return [make(first), make(second)]


def test_select_provider_context_boosts_matching_style() -> None:
    animated_second = _style_specs("live_generic", "animated_hero")
    tied = select_provider("video_gen", animated_second, required_capabilities={"video_gen"})
    assert tied is not None and tied.provider == "live_generic"

    animated = select_provider(
        "video_gen", animated_second, required_capabilities={"video_gen"}, context="pixar animation"
    )
    assert animated is not None and animated.provider == "animated_hero"

    live_second = _style_specs("animated_hero", "live_generic")
    live = select_provider("video_gen", live_second, required_capabilities={"video_gen"}, context="cinematic photoreal")
    assert live is not None and live.provider == "live_generic"

    # Every preference signal at once: weights renormalise without error.
    all_signals = select_provider(
        "video_gen",
        animated_second,
        required_capabilities={"video_gen"},
        context="pixar photoreal cheap fast premium reliable",
    )
    assert all_signals is not None
    assert all_signals.provider in {"live_generic", "animated_hero"}


def test_style_affinity_inert_when_no_provider_matches() -> None:
    # Names/capabilities with no style tokens: the affinity adjustment must
    # not apply a uniform penalty (weights may differ, task_fit must not).
    specs = _style_specs("alpha", "beta")
    plain = select_provider("video_gen", specs, required_capabilities={"video_gen"})
    styled = select_provider("video_gen", specs, required_capabilities={"video_gen"}, context="pixar animation")
    assert plain is not None and styled is not None
    assert styled.provider == plain.provider
    assert styled.breakdown["task_fit"] == plain.breakdown["task_fit"]


def test_find_fallback_any_capability() -> None:
    specs = _style_specs("alpha", "beta")
    fallback = find_fallback(specs, "any", {"alpha"})
    assert fallback is not None and fallback.provider == "beta"


# ---------------------------------------------------------------------------
# Registry completeness (adapters.py)
# ---------------------------------------------------------------------------


def test_support_envelope_contains_video_gen() -> None:
    envelope = support_envelope()
    assert "video_gen" in envelope
    assert "fal" in envelope["video_gen"]
    assert "local_wan" in envelope["video_gen"]
    assert "coqui" in envelope["tts"]
    assert list(envelope) == sorted(envelope)


def test_get_available_with_empty_env_keeps_only_keyless() -> None:
    tts_names = {spec.name for spec in get_available("tts", env={})}
    assert "coqui" in tts_names
    assert "piper" in tts_names
    assert "elevenlabs" not in tts_names
    assert "openai_tts" not in tts_names

    video_names = {spec.name for spec in get_available("video_gen", env={})}
    assert "local_wan" in video_names
    assert "fal" not in video_names


def test_get_available_with_fal_key_includes_fal_providers() -> None:
    names = {spec.name for spec in get_available("video_gen", env={"FAL_KEY": FAKE_KEY})}
    assert "fal" in names
    assert "minimax" in names
    assert "higgsfield" in names
    assert "atlas" not in names

    empty_value = {spec.name for spec in get_available("video_gen", env={"FAL_KEY": ""})}
    assert "fal" not in empty_value


def test_get_available_default_env_includes_keyless() -> None:
    names = {spec.name for spec in get_available("tts")}
    assert "coqui" in names


# ---------------------------------------------------------------------------
# HTTP adapters over a real localhost server (http_adapters.py)
# ---------------------------------------------------------------------------


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, _client_address: Any) -> None:
        pass


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, _format: str, *_args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def _reply(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        with contextlib.suppress(OSError):
            self.wfile.write(body)

    def _handle(self) -> None:
        state: dict[str, Any] = self.server.state  # type: ignore[attr-defined]
        state["hits"] = int(state["hits"]) + 1
        state["authorization"].append(self.headers.get("Authorization"))
        state["xi_api_key"].append(self.headers.get("xi-api-key"))
        state["custom"].append(self.headers.get("X-Test"))
        length = int(self.headers.get("Content-Length") or 0)
        state["body"].append(self.rfile.read(length).decode("utf-8") if length else "")

        if state["mode"] == "error":
            echoed = (self.headers.get("Authorization") or "").encode()
            self._reply(500, b'{"error": "boom ' + echoed + b'"}')
        elif state["mode"] == "redirect":
            self.send_response(302)
            self.send_header("Location", "/ok")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path.startswith("/list"):
            self._reply(200, b"[1, 2, 3]")
        elif self.path.startswith("/scalar"):
            self._reply(200, b"42")
        elif self.path.startswith("/bad"):
            self._reply(200, b"not json")
        elif self.path.startswith("/big"):
            self._reply(200, b"x" * (8 * 1024 * 1024 + 1024))
        else:
            self._reply(200, b'{"ok": true}')


@pytest.fixture
def local_server() -> Iterator[tuple[str, dict[str, Any]]]:
    state: dict[str, Any] = {
        "hits": 0,
        "mode": "ok",
        "authorization": [],
        "xi_api_key": [],
        "custom": [],
        "body": [],
    }
    server = _QuietServer(("127.0.0.1", 0), _Handler)
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_factory_defaults() -> None:
    fal = fal_adapter(env={})
    assert fal.base_url == "https://queue.fal.run"
    assert fal.env_key == "FAL_KEY"
    elevenlabs = elevenlabs_adapter(env={})
    assert elevenlabs.base_url == "https://api.elevenlabs.io"
    assert elevenlabs.env_key == "ELEVENLABS_API_KEY"
    openai = openai_adapter(env={})
    assert openai.base_url == "https://api.openai.com"
    assert openai.env_key == "OPENAI_API_KEY"


def test_adapter_without_key_raises_without_network(
    local_server: tuple[str, dict[str, Any]],
) -> None:
    base_url, state = local_server
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY", env={})
    assert adapter.available() is False
    assert adapter.available({"FAL_KEY": FAKE_KEY}) is True
    with pytest.raises(ProviderUnavailableError) as excinfo:
        adapter.request_json("GET", "/ok")
    assert FAKE_KEY not in str(excinfo.value)
    assert state["hits"] == 0


def test_adapter_success_sends_authorization_header(
    local_server: tuple[str, dict[str, Any]],
) -> None:
    base_url, state = local_server
    adapter = openai_adapter(env={"OPENAI_API_KEY": FAKE_KEY}, base_url=base_url)
    assert adapter.available() is True
    result = adapter.request_json("POST", "/ok", {"hello": "world"}, headers={"X-Test": "yes"})
    assert result == {"ok": True}
    assert state["hits"] == 1
    assert state["authorization"] == [f"Bearer {FAKE_KEY}"]
    assert state["custom"] == ["yes"]
    assert "world" in state["body"][0]


def test_fal_and_elevenlabs_auth_headers(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    fal_adapter(env={"FAL_KEY": FAKE_KEY}, base_url=base_url).request_json("GET", "/ok")
    assert state["authorization"][-1] == f"Key {FAKE_KEY}"

    elevenlabs_adapter(env={"ELEVENLABS_API_KEY": FAKE_KEY}, base_url=base_url).request_json("GET", "/ok")
    assert state["authorization"][-1] == f"Bearer {FAKE_KEY}"
    assert state["xi_api_key"][-1] == FAKE_KEY


def test_redirect_does_not_leak_key(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    state["mode"] = "redirect"
    adapter = fal_adapter(env={"FAL_KEY": FAKE_KEY}, base_url=base_url)
    with pytest.raises(ProviderUnavailableError):
        adapter.request_json("GET", "/ok")
    # No second request to the redirect target => key not forwarded.
    assert state["hits"] == 1


def test_adapter_reads_os_environ_when_no_env_supplied(
    local_server: tuple[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    base_url, state = local_server
    monkeypatch.setenv("FAL_KEY", FAKE_KEY)
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY")
    assert adapter.available() is True
    assert adapter.request_json("GET", "/ok") == {"ok": True}
    assert state["authorization"] == [f"Bearer {FAKE_KEY}"]


def test_keyless_adapter_and_missing_base_url(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    keyless = HttpProviderAdapter("local", base_url, None, env={})
    assert keyless.available() is True
    assert keyless.request_json("GET", "/ok") == {"ok": True}
    assert state["authorization"] == [None]

    no_base = HttpProviderAdapter("x", "", None, env={})
    assert no_base.available() is False
    with pytest.raises(ProviderUnavailableError, match="no base URL"):
        no_base.request_json("GET", "/ok")


def test_adapter_invalid_scheme_raises(local_server: tuple[str, dict[str, Any]]) -> None:
    _, state = local_server
    adapter = HttpProviderAdapter("x", "ftp://example.invalid", None, env={})
    with pytest.raises(ProviderUnavailableError, match="unsupported"):
        adapter.request_json("GET", "/ok")
    assert state["hits"] == 0


def test_adapter_http_error_never_leaks_key(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    state["mode"] = "error"
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY", budget=budget, cost_usd=0.25, env={"FAL_KEY": FAKE_KEY})
    with pytest.raises(ProviderUnavailableError) as excinfo:
        adapter.request_json("GET", "/ok")
    assert FAKE_KEY not in str(excinfo.value)
    assert "boom" not in str(excinfo.value)
    assert "500" in str(excinfo.value)
    assert budget.reserved_usd == 0.0
    assert budget.spent_usd == 0.0


def test_adapter_invalid_json_and_wrapped_shapes(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, _ = local_server
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY", env={"FAL_KEY": FAKE_KEY})
    with pytest.raises(ProviderUnavailableError, match="invalid JSON"):
        adapter.request_json("GET", "/bad")
    assert adapter.request_json("GET", "/list") == {"items": [1, 2, 3]}
    assert adapter.request_json("GET", "/scalar") == {"value": 42}

    keyless = HttpProviderAdapter("local", base_url, None, env={})
    with pytest.raises(ProviderUnavailableError, match="invalid JSON"):
        keyless.request_json("GET", "/bad")


def test_adapter_response_size_cap(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY", env={"FAL_KEY": FAKE_KEY})
    with pytest.raises(ProviderUnavailableError, match="size cap"):
        adapter.request_json("GET", "/big")
    assert state["hits"] == 1


def test_adapter_network_error_releases_budget() -> None:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    closed_port = sock.getsockname()[1]
    sock.close()
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    adapter = HttpProviderAdapter(
        "fal",
        f"http://127.0.0.1:{closed_port}",
        "FAL_KEY",
        timeout_s=2,
        budget=budget,
        cost_usd=0.25,
        env={"FAL_KEY": FAKE_KEY},
    )
    with pytest.raises(ProviderUnavailableError) as excinfo:
        adapter.request_json("GET", "/ok")
    assert FAKE_KEY not in str(excinfo.value)
    assert budget.reserved_usd == 0.0


def test_budget_cap_blocks_request_without_network(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    budget = Budget(cap_usd=0.01, mode=BudgetMode.CAP)
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY", budget=budget, cost_usd=1.0, env={"FAL_KEY": FAKE_KEY})
    with pytest.raises(ProviderUnavailableError) as excinfo:
        adapter.request_json("GET", "/ok")
    assert FAKE_KEY not in str(excinfo.value)
    assert state["hits"] == 0
    assert budget.reserved_usd == 0.0
    assert budget.spent_usd == 0.0


def test_budget_reconciles_on_success(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, _ = local_server
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    adapter = openai_adapter(env={"OPENAI_API_KEY": FAKE_KEY}, base_url=base_url, budget=budget, cost_usd=0.5)
    assert adapter.request_json("GET", "/ok") == {"ok": True}
    assert budget.spent_usd == 0.5
    assert budget.reserved_usd == 0.0


def test_unserializable_payload_releases_budget_reservation(
    local_server: tuple[str, dict[str, Any]],
) -> None:
    # json.dumps fails AFTER reserve(): the reservation must be released or a
    # CAP budget permanently pins at its cap.
    base_url, state = local_server
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY", budget=budget, cost_usd=2.0, env={"FAL_KEY": FAKE_KEY})
    with pytest.raises(TypeError):
        adapter.request_json("POST", "/p", {"bad": {1, 2, 3}})
    assert budget.reserved_usd == 0.0
    assert state["hits"] == 0


def test_truncated_response_releases_budget_and_converts_error(
    local_server: tuple[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client

    import vicp.core.providers.http_adapters as http_adapters

    def boom(*args: object, **kwargs: object) -> Any:
        raise http.client.IncompleteRead(b"partial")

    class _BoomOpener:
        def open(self, *_args: object, **_kwargs: object) -> Any:
            raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(http_adapters.urllib.request, "build_opener", lambda *_a: _BoomOpener())
    base_url, _ = local_server
    budget = Budget(cap_usd=10.0, mode=BudgetMode.CAP)
    adapter = HttpProviderAdapter("fal", base_url, "FAL_KEY", budget=budget, cost_usd=3.0, env={"FAL_KEY": FAKE_KEY})
    with pytest.raises(ProviderUnavailableError):
        adapter.request_json("GET", "/ok")
    assert budget.reserved_usd == 0.0


# ---------------------------------------------------------------------------
# Vendor-specific payload flows (fal submit/poll, ElevenLabs TTS bodies)
# ---------------------------------------------------------------------------


def test_fal_submit_payload_defaults() -> None:
    body = fal_submit_payload("a cat")
    assert body == {"prompt": "a cat", "duration": 5, "aspect_ratio": "16:9"}


def test_fal_submit_payload_optional_fields() -> None:
    body = fal_submit_payload(
        "a cat",
        image_url="https://x/img.png",
        duration=10,
        aspect_ratio="9:16",
        seed=42,
        negative_prompt="blur",
    )
    assert body["image_url"] == "https://x/img.png"
    assert body["seed"] == 42
    assert body["negative_prompt"] == "blur"


def test_fal_submit_payload_validates() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        fal_submit_payload("   ")
    with pytest.raises(ValueError, match=">= 1"):
        fal_submit_payload("a cat", duration=0)


def test_fal_submit_path_and_poll_paths() -> None:
    assert fal_submit_path() == "fal-ai/kling-video"
    assert fal_submit_path("  fal-ai/flux/schnell  ") == "fal-ai/flux/schnell"
    assert fal_status_path("abc") == "requests/abc/status"
    assert fal_result_path("abc") == "requests/abc"
    with pytest.raises(ValueError, match="non-empty"):
        fal_status_path("  ")
    with pytest.raises(ValueError, match="non-empty"):
        fal_result_path("")


def test_fal_submit_flow_uses_adapter(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    adapter = fal_adapter(env={"FAL_KEY": FAKE_KEY}, base_url=base_url)
    resp = fal_submit(adapter, "a cat", model="fal-ai/kling-video", duration=3)
    assert resp == {"ok": True}
    assert state["body"][0] and "a cat" in state["body"][0]
    # poll + result
    assert fal_poll(adapter, "req-1") == {"ok": True}
    assert fal_result(adapter, "req-1") == {"ok": True}


def test_heygen_avatar_payload_shapes() -> None:
    body = heygen_avatar_payload("av-1", script="Hello there", voice_id="v-1", title="Intro")
    assert body == {
        "type": "avatar",
        "avatar_id": "av-1",
        "script": "Hello there",
        "voice_id": "v-1",
        "title": "Intro",
    }
    audio = heygen_avatar_payload("av-1", audio_url="https://example.com/a.wav")
    assert audio == {"type": "avatar", "avatar_id": "av-1", "audio_url": "https://example.com/a.wav"}
    assert "title" not in heygen_image_payload("https://example.com/face.png", script="Hi")
    image = heygen_image_payload("https://example.com/face.png", script="Hi", title="Face")
    assert image == {
        "type": "image",
        "image": {"type": "url", "url": "https://example.com/face.png"},
        "script": "Hi",
        "title": "Face",
    }


def test_heygen_payloads_validate() -> None:
    with pytest.raises(ValueError, match="avatar_id must be non-empty"):
        heygen_avatar_payload("  ", script="Hi")
    with pytest.raises(ValueError, match="image_url must be non-empty"):
        heygen_image_payload("", script="Hi")
    with pytest.raises(ValueError, match="either script or audio_url"):
        heygen_avatar_payload("av-1", script="Hi", audio_url="https://example.com/a.wav")
    with pytest.raises(ValueError, match="pass script or audio_url"):
        heygen_image_payload("https://example.com/f.png")
    assert heygen_videos_path() == "v3/videos"
    assert heygen_video_status_path(" vid-1 ") == "v3/videos/vid-1"
    with pytest.raises(ValueError, match="non-empty"):
        heygen_video_status_path("")


def test_heygen_submit_flow_uses_adapter(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    adapter = heygen_adapter(env={"HEYGEN_API_KEY": FAKE_KEY}, base_url=base_url)
    resp = heygen_submit(adapter, heygen_avatar_payload("av-1", script="Hello"))
    assert resp == {"ok": True}
    assert state["body"][0] and "av-1" in state["body"][0]
    assert heygen_video_status(adapter, "vid-1") == {"ok": True}


def test_elevenlabs_tts_path_and_payload() -> None:
    assert elevenlabs_tts_path("voice-1") == "v1/text-to-speech/voice-1"
    with pytest.raises(ValueError, match="non-empty"):
        elevenlabs_tts_path("  ")
    body = elevenlabs_tts_payload("hello", stability=0.3, similarity_boost=0.8, style=0.1, use_speaker_boost=False)
    assert body["text"] == "hello"
    assert body["model_id"] == "eleven_multilingual_v2"
    assert body["voice_settings"]["use_speaker_boost"] is False


def test_openai_tts_path_and_payload() -> None:
    assert openai_tts_path() == "v1/audio/speech"
    body = openai_tts_payload("hello", model="tts-1-hd", voice="nova", speed=1.5, response_format="wav")
    assert body == {
        "model": "tts-1-hd",
        "input": "hello",
        "voice": "nova",
        "speed": 1.5,
        "response_format": "wav",
    }
    with pytest.raises(ValueError, match="non-empty"):
        openai_tts_payload("   ")
    with pytest.raises(ValueError, match="non-empty"):
        openai_tts_payload("hi", voice=" ")
    with pytest.raises(ValueError, match=r"\[0.25, 4\]"):
        openai_tts_payload("hi", speed=5.0)


def test_openai_chat_payload_and_path() -> None:
    assert openai_chat_path() == "v1/chat/completions"
    assert openai_chat_payload("hello") == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hello"}],
    }
    with_system = openai_chat_payload("hello", model="m-1", system="Be terse")
    assert with_system["messages"] == [
        {"role": "system", "content": "Be terse"},
        {"role": "user", "content": "hello"},
    ]
    with pytest.raises(ValueError, match="non-empty"):
        openai_chat_payload("  ")
    with pytest.raises(ValueError, match="non-empty"):
        openai_chat_payload("hi", model=" ")


def test_openai_chat_flow_uses_adapter(local_server: tuple[str, dict[str, Any]]) -> None:
    base_url, state = local_server
    adapter = openai_adapter(env={"OPENAI_API_KEY": FAKE_KEY}, base_url=base_url)
    assert openai_chat(adapter, "hello", model="m-1") == {"ok": True}
    assert state["body"][0] and "hello" in state["body"][0]


def test_elevenlabs_tts_payload_validates() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        elevenlabs_tts_payload("   ")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        elevenlabs_tts_payload("hi", stability=1.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        elevenlabs_tts_payload("hi", similarity_boost=-0.1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        elevenlabs_tts_payload("hi", style=2.0)
