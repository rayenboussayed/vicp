"""E2E: editors + backlot endpoints over HTTP."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = None
    # build minimal settings via conftest helper if available
    from vicp.core.config import Settings

    settings = Settings(data_dir=tmp_path / "data", import_roots=[tmp_path], allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


def test_render_plan_e2e(client: TestClient, tmp_path: Path) -> None:
    # End-to-end: parse film -> inspect media -> validate grade -> board
    r = client.post("/api/editors/film/parse", json={"html": "<html><body><section></section></body></html>"})
    assert r.status_code == 200
    r2 = client.post("/api/edit/grade/validate", json={"lut_path": None, "brightness": 1.0, "contrast": 1.0})
    assert r2.status_code == 200
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "film.html").write_text("<html></html>")
    r3 = client.post("/api/backlot/board", json={"root": str(proj)})
    assert r3.status_code == 200
    assert r3.json()["has_film"] is True


def test_canvas_endpoints(client: TestClient) -> None:
    r = client.post("/api/canvas/board/validate", json={"items": [{"kind": "note"}, {"kind": "clip"}]})
    assert r.status_code == 200
    assert r.json()["item_count"] == 2
    r2 = client.post("/api/canvas/film/inspect", json={"html": "<html><body><section></section></body></html>"})
    assert r2.status_code == 200


def test_screening_point(client: TestClient) -> None:
    html = (
        '<html><head><meta name="viewport" content="width=100, height=100"></head>'
        '<body><section><img id="i" src="a.png" '
        'style="left: 10px; top: 10px; width: 20px; height: 20px"/>'
        "</section></body></html>"
    )
    r = client.post("/api/screening/point", json={"html": html, "x": 15, "y": 15})
    assert r.status_code == 200
    assert r.json()["clip_id"] == "i"


def test_screening_endpoints(client: TestClient) -> None:
    r = client.post("/api/screening/film/inspect", json={"html": "<html><body><section></section></body></html>"})
    assert r.status_code == 200
    assert r.json()["width"] == 1920


def test_edit_endpoints(client: TestClient) -> None:
    r = client.post("/api/edit/grade/validate", json={"lut_path": None, "brightness": 1.2, "contrast": 1.1})
    assert r.status_code == 200
    assert r.json()["brightness"] == 1.2
    r2 = client.post("/api/edit/captions/parse", json={"text": "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nhi\n"})
    assert r2.status_code == 200
    assert r2.json()["cue_count"] == 1
    r3 = client.post("/api/edit/color/rgba", json={"hex_color": "#ff8800"})
    assert r3.status_code == 200
    assert r3.json()["r"] == 255


def test_pipeline_run(client: TestClient, tmp_path: Path) -> None:
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        "name: p\nstages:\n  - name: research\n  - name: proposal\n    human_gate: true\n  - name: script\n"
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    payload = {"manifest_path": str(manifest), "project_dir": str(proj), "topic": "black holes", "approve_gates": True}
    r = client.post("/api/pipeline/run", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert len(data["stages"]) == 3
    assert all(s["ok"] for s in data["stages"])


def test_film_parse_and_backlot(client: TestClient, tmp_path: Path) -> None:
    r = client.post("/api/editors/film/parse", json={"html": "<html><body><section></section></body></html>"})
    assert r.status_code == 200
    assert r.json()["width"] == 1920
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "film.html").write_text("<html></html>")
    r2 = client.post("/api/backlot/board", json={"root": str(proj)})
    assert r2.status_code == 200
    assert r2.json()["has_film"] is True


def test_color_endpoints(client: TestClient, tmp_path: Path) -> None:
    # Inside the import roots but missing: the endpoint reports an invalid LUT.
    r = client.post("/api/color/lut/inspect", json={"path": str(tmp_path / "nope.cube")})
    assert r.status_code == 200
    assert r.json()["valid"] is False
    r2 = client.post("/api/color/color/rgba", json={"hex_color": "#00ff00"})
    assert r2.status_code == 200
    assert r2.json()["g"] == 255
