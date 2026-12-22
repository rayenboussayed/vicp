"""Dashboard, upload API and the HTTP guards (token, CSRF, host allowlist, MCP switch)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web import app as web

HX = {"HX-Request": "true"}


@pytest.fixture
def served(settings: Settings) -> Iterator[tuple[TestClient, Service]]:
    svc = Service(settings)
    with TestClient(web.create_app(svc)) as c:
        yield c, svc


@pytest.fixture
def client(served: tuple[TestClient, Service]) -> TestClient:
    return served[0]


@pytest.fixture
def locked(settings: Settings) -> Iterator[TestClient]:
    secured = settings.model_copy(update={"token": SecretStr("tok"), "host": "10.0.0.5"})
    with TestClient(web.create_app(Service(secured)), follow_redirects=False) as c:
        yield c


def test_avatar_render_route(served: tuple[TestClient, Service], media: dict[str, Path]) -> None:
    client, svc = served
    sid = svc.create_session("avatar").id
    client.post(f"/ui/sessions/{sid}/upload", files={"file": ("head.png", media["head"].read_bytes())}, headers=HX)
    client.post(f"/ui/sessions/{sid}/upload", files={"file": ("tone.wav", media["tone"].read_bytes())}, headers=HX)
    render_body = {
        "session_id": sid,
        "image_asset": "head.png",
        "audio_asset": "tone.wav",
        "fps": 12,
        "width": 64,
        "height": 36,
    }
    r = client.post("/api/editors/avatar/render", json=render_body, headers=HX)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["asset"] == "head-talking.mp4" and body["frames"] >= 12 and body["backend"] == "lipsync-2d"


def test_remotion_import_route(served: tuple[TestClient, Service]) -> None:
    client, svc = served
    sid = svc.create_session("remotion").id
    body = {
        "session_id": sid,
        "composition": {
            "fps": 24,
            "durationInFrames": 48,
            "sequences": [{"from": 0, "durationInFrames": 24, "element": {"type": "text", "text": "Hi"}}],
        },
    }
    r = client.post("/api/editors/remotion/import", json=body, headers=HX)
    assert r.status_code == 200, r.text
    assert r.json()["frames"] == 48 and r.json()["layers"] == 1


def test_physics_simulate_route(served: tuple[TestClient, Service]) -> None:
    client, _svc = served
    body = {"scene": {"objects": [{"shape": {"kind": "sphere3d"}, "physics": {"collide": True}}]}, "t": 0.1}
    r = client.post("/api/editors/physics/simulate", json=body, headers=HX)
    assert r.status_code == 200, r.text
    assert len(r.json()["bodies"]) == 1 and r.json()["impacts"] == []


def test_pages_and_partials(client: TestClient, media: dict[str, Path]) -> None:
    assert client.get("/healthz").json() == {"ok": True}
    assert "vicp" in client.get("/").text and client.get("/login").status_code == 200
    overview = client.get("/ui/overview").text
    assert "Queues" in overview and "Rendering" in overview and "/mcp" in overview
    assert "No sessions yet" in client.get("/ui/sessions").text
    assert "New session" in client.post("/ui/sessions", data={"title": "Octopus"}, headers=HX).text
    sid = client.get("/ui/sessions").text.split("/ui/sessions/")[1][:36]
    detail = client.get(f"/ui/sessions/{sid}").text
    assert "No assets yet" in detail
    up = client.post(f"/ui/sessions/{sid}/upload", files={"file": ("head.png", media["head"].read_bytes())}, headers=HX)
    assert "head.png" in up.text and "Download" in up.text
    bad = client.post(f"/ui/sessions/{sid}/upload", files={"file": ("noext", b"x")}, headers=HX)
    assert "needs a file extension" in bad.text and bad.headers["HX-Reswap"] == "none"
    assert client.get(f"/api/sessions/{sid}/assets/head.png").content == media["head"].read_bytes()
    put = client.put(f"/api/sessions/{sid}/assets/raw.wav", content=media["tone"].read_bytes())
    assert put.status_code == 201 and put.json()["kind"] == "audio"
    assert client.put(f"/api/sessions/{sid}/assets/raw", content=b"x").status_code == 400
    assert client.get(f"/api/sessions/{sid}/assets/missing.png").status_code == 404
    # L2: hostile names are rejected before lookup (400), not passed to FileResponse.
    # (Slash-encoded traversal never reaches the handler: the route itself 404s.)
    assert client.get(f"/api/sessions/{sid}/assets/bad:name").status_code == 400
    assert "No jobs yet" in client.get("/ui/jobs").text
    models = client.get("/ui/models").text
    assert "Speech to text" in models and "large-v3" in models
    assert "Downloading" in client.post("/ui/models/install", data={"engine": "stt", "name": "nope"}, headers=HX).text
    for _ in range(50):
        jobs = client.get("/ui/jobs").text
        if "unknown whisper model" in jobs:
            break
        time.sleep(0.1)
    assert "unknown whisper model" in jobs
    assert "Text to speech" in client.post("/ui/models/remove", data={"engine": "stt", "name": "tiny"}, headers=HX).text
    assert "Unloaded 0 idle models" in client.post("/ui/models/unload", headers=HX).text
    assert "No custom functions" in client.get("/ui/functions").text
    assert "Queue lanes" in client.get("/ui/config").text
    form = {
        "concurrency.tts": "2",
        "render_workers": "3",
        "encoder": "libx264",
        "crf": "20",
        "preset": "fast",
        "loudness_lufs": "-14",
        "device": "cpu",
        "stt_model": "base",
        "tts_model": "x",
        "eval_timeout_s": "30",
        "eval_memory_mb": "512",
        "eval_enabled": "on",
    }
    assert "Settings saved" in client.post("/ui/config", data=form, headers=HX).text
    assert "Custom functions" in client.get("/ui/config").text
    invalid = client.post("/ui/config", data=form | {"crf": "99"}, headers=HX).text
    assert "less than or equal to 51" in invalid
    assert "Removed 0 unused files" in client.post("/ui/gc", headers=HX).text
    assert "Sessions" in client.post(f"/ui/sessions/{sid}/delete", headers=HX).text
    assert "Switch on" in client.post("/ui/mcp/toggle", headers=HX).text
    assert client.post("/mcp", json={}).status_code == 503


def test_job_cancel_and_function_delete(served: tuple[TestClient, Service]) -> None:
    client, svc = served
    job = svc.store.create_job(None, "render", "render", {})
    svc.store.save_function("old_fn", "data", "an old helper", "def run(p): return 1", "h")
    assert job.id[:8] in client.post(f"/ui/jobs/{job.id}/cancel", headers=HX).text
    assert "No custom functions" in client.post("/ui/functions/old_fn/delete", headers=HX).text


def test_guards(locked: TestClient) -> None:
    assert locked.get("/").headers["location"] == "/login"
    assert locked.get("/ui/overview", headers=HX).headers["HX-Redirect"] == "/login"
    assert locked.get("/api/sessions/x/assets/y").status_code == 401
    assert locked.post("/mcp", json={}).status_code == 401
    assert locked.get("/favicon.ico").status_code == 404  # public path, not redirected to login
    assert "not valid" in locked.post("/login", data={"token": "wrong"}).text
    web._LOGIN_ATTEMPTS.clear()  # the throttle counts the probe above; reset before the real login
    ok = locked.post("/login", data={"token": "tok"})
    assert ok.status_code == 303 and "httponly" in ok.headers["set-cookie"].lower()
    assert locked.get("/ui/overview").status_code == 200  # cookie accepted
    assert locked.post("/ui/gc").status_code == 403  # no HX-Request header: CSRF refused
    assert "Sign out" in locked.get("/").text
    assert locked.post("/logout").headers["location"] == "/login"
    locked.cookies.clear()
    bearer = locked.get("/ui/overview", headers={"Authorization": "Bearer tok"})
    assert bearer.status_code == 200
    assert locked.get("/", headers={"Host": "evil.example"}).status_code == 400  # DNS rebinding


def test_login_throttle_backs_off(locked: TestClient) -> None:
    """M3: repeated bad tokens cost time but keep the generic message; a good token resets."""
    import time as _time

    web._LOGIN_ATTEMPTS.clear()
    t0 = _time.monotonic()
    assert "not valid" in locked.post("/login", data={"token": "nope"}).text
    first = _time.monotonic() - t0
    t0 = _time.monotonic()
    assert "not valid" in locked.post("/login", data={"token": "nope"}).text
    second = _time.monotonic() - t0
    assert first >= 0.4 and second >= 0.9  # 0.5 s then 1.0 s exponential backoff
    assert locked.post("/login", data={"token": "tok"}).status_code == 303
    assert web._LOGIN_ATTEMPTS == {}


def test_allowed_hosts_and_filters(settings: Settings) -> None:
    public = Service(settings.model_copy(update={"host": "0.0.0.0"}))
    assert web.allowed_hosts(public) == ["localhost", "127.0.0.1", "[::1]", "testserver"]
    public.store.close()
    assert web._ago(None) == "" and web._ago(time.time()) == "just now"
    assert web._ago(time.time() - 7200) == "2 h ago" and web._ago(time.time() - 200000) == "2 d ago"
    assert web._size(10) == "10 B" and web._size(5 << 20) == "5.0 MiB" and web._size(3 << 40) == "3.0 TiB"


def test_editor_paths_are_confined(client: TestClient) -> None:
    # The client's import roots are the fixture tmp_path: anything outside is refused.
    outside = client.post("/api/editors/media/inspect", json={"path": "/etc/passwd"})
    assert outside.status_code == 403 and "VICP_IMPORT_ROOTS" in outside.json()["detail"]
