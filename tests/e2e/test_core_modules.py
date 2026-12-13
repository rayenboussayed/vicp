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
    svc = Service(Settings(data_dir=tmp_path / "data", allowed_hosts=["testserver"]))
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


def test_lut_endpoint(client: TestClient) -> None:
    r = client.post("/api/editors/lut/load", json={"path": "/nope.cube"})
    assert r.status_code == 404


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
