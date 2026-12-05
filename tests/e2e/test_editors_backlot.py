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

    settings = Settings(data_dir=tmp_path / "data", allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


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
