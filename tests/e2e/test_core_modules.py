"""E2E-ish: exercise cloned core modules via HTTP endpoints."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from vicp.core.config import Settings
from vicp.core.schemas import Timeline
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def service(tmp_path: Path) -> Iterator[Service]:
    svc = Service(Settings(data_dir=tmp_path / "data", import_roots=[tmp_path], allowed_hosts=["testserver"]))
    yield svc
    svc.store.close()


@pytest.fixture
def client(service: Service) -> Iterator[TestClient]:
    with TestClient(create_app(service)) as c:
        yield c


def test_film_parse_endpoint(client: TestClient) -> None:
    r = client.post("/api/editors/film/parse", json={"html": "<html><body><section></section></body></html>"})
    assert r.status_code == 200
    assert r.json()["width"] == 1920


def test_profiles_endpoint(client: TestClient) -> None:
    r = client.get("/api/editors/profiles")
    assert r.status_code == 200
    assert any(p["name"] == "tiktok" for p in r.json())


def test_qc_risk_endpoint(client: TestClient) -> None:
    r = client.post("/api/editors/qc/slideshow-risk", json={"repetition": 0.5, "shot_intent": 0.8})
    assert r.status_code == 200
    assert 0 <= r.json()["score"] <= 1


def test_corpus_endpoints(client: TestClient) -> None:
    import json

    clips = [{"source": "pexels", "url": "u", "tags": ["rain"]}]
    r = client.post("/api/corpus/build", json={"clips": clips})
    assert r.status_code == 200
    assert r.json()["count"] == 1
    r2 = client.post("/api/corpus/search", json={"query": "rain", "k": 5, "index_json": json.dumps(clips)})
    assert r2.status_code == 200
    assert len(r2.json()["hits"]) == 1


def test_lut_endpoint(client: TestClient, tmp_path: Path) -> None:
    # Inside the client's import roots (tmp_path) but absent: core answers 404.
    r = client.post("/api/editors/lut/load", json={"path": str(tmp_path / "nope.cube")})
    assert r.status_code == 404
    outside = client.post("/api/editors/lut/load", json={"path": "/nope.cube"})
    assert outside.status_code == 403


def test_render_endpoint_renders_and_downloads(client: TestClient, service: Service) -> None:
    sid = service.create_session("render").id
    service.save_timeline(
        sid,
        "main",
        Timeline(
            width=320,
            height=180,
            duration_f=5,
            layers=[{"id": "c", "start_f": 0, "end_f": 5, "source": {"kind": "color", "color": "#ff0000"}}],
        ),
    )
    submitted = client.post("/api/render", json={"session_id": sid, "timeline": "main", "output": "out.mp4"})
    assert submitted.status_code == 200
    job = submitted.json()["job"]
    status: dict[str, Any] = {}
    deadline = time.monotonic() + 120  # a real render must finish even on a loaded machine
    while time.monotonic() < deadline:
        status = client.get(f"/api/jobs/{job}").json()
        if status["status"] in {"done", "failed", "cancelled"}:
            break
        time.sleep(0.1)
    assert status["status"] == "done", status
    assert client.get(f"/api/sessions/{sid}/assets/out.mp4").status_code == 200


def test_timeline_read_back(client: TestClient, service: Service) -> None:
    sid = service.create_session("read").id
    service.save_timeline(
        sid,
        "main",
        Timeline(width=320, height=180, duration_f=10, sections=[{"name": "intro", "start_f": 0}]),
    )
    body = client.get(f"/api/sessions/{sid}/timelines/main").json()
    assert body["duration_f"] == 10 and body["sections"][0]["name"] == "intro"
    assert client.get(f"/api/sessions/{sid}/timelines/missing").status_code == 404


def test_scene_endpoint_compiles_script(client: TestClient, service: Service) -> None:
    sid = service.create_session("scene").id
    r = client.post(
        "/api/scene",
        json={
            "session_id": sid,
            "name": "scene",
            "script": {
                "tracks": {"t": {"source": {"kind": "text", "text": "Hi"}}},
                "steps": [{"play": [{"track": "t", "animation": {"kind": "fade_in"}, "frames": 10}]}],
            },
        },
    )
    assert r.status_code == 200 and r.json()["end_f"] == 10


def test_scene_and_render_error_mapping(client: TestClient, service: Service) -> None:
    sid = service.create_session("errors").id
    # A malformed script is a 422, not a 500.
    assert client.post("/api/scene", json={"session_id": sid, "name": "x", "script": {"bogus": 1}}).status_code == 422
    # A bad output name is a 400 (check_name), before any file is written.
    good_script = {"tracks": {"t": {"source": {"kind": "text", "text": "Hi"}}}, "steps": [{"wait": 5}]}
    bad_name = client.post("/api/scene", json={"session_id": sid, "name": "../bad", "script": good_script})
    assert bad_name.status_code == 400
    # Unknown timeline and job are 404s; negative frame bounds are rejected up front.
    assert client.post("/api/render", json={"session_id": sid, "timeline": "nope"}).status_code == 404
    assert client.post("/api/render", json={"session_id": sid, "timeline": "main", "start_f": -5}).status_code == 422
    assert client.get("/api/jobs/does-not-exist").status_code == 404


def test_decisions_endpoints(client: TestClient, service: Service) -> None:
    sid = service.create_session("decisions").id
    assert client.get(f"/api/decisions/{sid}").json() == []
    recorded = client.post(
        f"/api/decisions/{sid}", json={"stage": "script", "choice": "hook", "reasoning": "shorter"}
    ).json()
    assert recorded["stage"] == "script" and recorded["reasoning"] == "shorter"
    client.post(f"/api/decisions/{sid}", json={"stage": "render", "choice": "x264"})
    assert len(client.get(f"/api/decisions/{sid}").json()) == 2
    assert [d["stage"] for d in client.get(f"/api/decisions/{sid}?stage=script").json()] == ["script"]
    # Confidence is a probability: the request model rejects out-of-range values.
    assert client.post(f"/api/decisions/{sid}", json={"stage": "x", "choice": "y", "confidence": 2}).status_code == 422
