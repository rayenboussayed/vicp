"""E2E: editor tool endpoints (keying, beauty, proxy, multicam, faces, plugins, commands, state) over HTTP."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path / "data", allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


def test_chroma_key_filter(client: TestClient) -> None:
    r = client.post(
        "/api/editors/key/chroma",
        json={"color": [0, 0, 255], "similarity": 0.2, "blend": 0.15, "despill": 0.6},
    )
    assert r.status_code == 200
    data = r.json()
    assert "chromakey=0x0000FF:0.2:0.15" in data["filter"]
    # A blue key despills blue, not green.
    assert "despill=type=blue:mix=0.6" in data["filter"]
    assert data["plan"] == {"color": [0, 0, 255], "similarity": 0.2, "blend": 0.15, "despill": 0.6}


def test_beauty_filter(client: TestClient) -> None:
    r = client.post(
        "/api/editors/beauty/filter",
        json={"smoothing": 0.6, "sharpen": 0.3, "brightness": 0.1, "warmth": 0.2},
    )
    assert r.status_code == 200
    chain = r.json()["filter"]
    assert chain.startswith("smartblur=")
    assert "luma_strength=0.600" in chain
    assert "unsharp=5:5:0.300" in chain
    assert "eq=brightness=0.100:saturation=1.200" in chain


def test_proxy_plan_half_height(client: TestClient) -> None:
    r = client.post(
        "/api/editors/proxy/plan",
        json={"source_width": 1920, "source_height": 1080, "preset": "half"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["height"] == 720
    assert data["width"] == 1280  # 16:9 kept, even dimensions
    assert (data["codec"], data["crf"], data["preset"]) == ("h264", 26, "veryfast")


def test_multicam_plan_switches(client: TestClient) -> None:
    r = client.post(
        "/api/editors/multicam/plan",
        json={
            "angles": [
                {"name": "wide", "offset_s": 0.0, "duration_s": 40.0},
                {"name": "close", "offset_s": 0.4, "duration_s": 40.0},
            ],
            "duration_s": 20.0,
            "switch_every_s": 5.0,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["errors"] == []
    switches = data["switches"]
    assert len(switches) == 4  # ceil(20 / 5)
    assert switches[0] == {"at_s": 0.0, "angle": "wide", "reason": "start"}
    assert [s["angle"] for s in switches] == ["wide", "close", "wide", "close"]
    assert switches[-1]["reason"] == "end"


def test_faces_track_links_overlapping_frames(client: TestClient) -> None:
    r = client.post(
        "/api/editors/faces/track",
        json={
            "detections": [
                [{"x": 10.0, "y": 10.0, "w": 20.0, "h": 20.0, "score": 0.9}],
                [{"x": 12.0, "y": 10.0, "w": 20.0, "h": 20.0, "score": 0.8}],
            ]
        },
    )
    assert r.status_code == 200
    tracks = r.json()["tracks"]
    assert len(tracks) == 1
    track = tracks[0]
    assert (track["track_id"], track["start_f"], track["end_f"]) == (0, 0, 1)
    assert [b["x"] for b in track["boxes"]] == [10.0, 12.0]
    assert [b["score"] for b in track["boxes"]] == [0.9, 0.8]


def test_plugins_discover_missing_directory(client: TestClient, tmp_path: Path) -> None:
    r = client.post("/api/editors/plugins/discover", json={"directory": str(tmp_path / "no-such-plugins")})
    assert r.status_code == 200
    assert r.json() == {"plugins": []}


def test_commands_search_undo(client: TestClient) -> None:
    r = client.get("/api/editors/commands/search", params={"q": "undo"})
    assert r.status_code == 200
    commands = r.json()["commands"]
    assert commands
    assert any(c["id"] == "undo" for c in commands)
    # Every hit really matches the query in its id, label or category.
    assert all("undo" in f"{c['id']} {c['label']} {c['category']}".lower() for c in commands)


def test_state_transport_play(client: TestClient) -> None:
    r = client.post("/api/editors/state/transport", params={"action": "play"}, json={"duration_f": 240})
    assert r.status_code == 200
    transport = r.json()["transport"]
    assert transport["playing"] is True
    assert transport["duration_f"] == 240
    assert transport["position_f"] == 0
    assert transport["rate"] == 1.0


def test_state_select_keeps_given_clip_ids(client: TestClient) -> None:
    r = client.post(
        "/api/editors/state/select",
        json={"clip_ids": ["clip-a", "clip-b"], "layer_ids": ["layer-1"], "scene_id": "scene-9", "duration_f": 120},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["selection"] == {"layer_ids": ["layer-1"], "clip_ids": ["clip-a", "clip-b"], "scene_id": "scene-9"}
    assert data["transport"]["duration_f"] == 120


def test_state_transport_rate_validation(client: TestClient) -> None:
    """A positive rate is applied; zero and negative rates are rejected with 422."""
    ok = client.post("/api/editors/state/transport", params={"action": "rate"}, json={"rate": 1.5})
    assert ok.status_code == 200
    assert ok.json()["transport"]["rate"] == 1.5

    zero = client.post("/api/editors/state/transport", params={"action": "rate"}, json={"rate": 0})
    assert zero.status_code == 422
    assert "rate must be > 0" in zero.json()["detail"]

    negative = client.post("/api/editors/state/transport", params={"action": "rate"}, json={"rate": -1})
    assert negative.status_code == 422
