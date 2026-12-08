"""E2E: the transport bar and command palette on the Screening and Edit editor pages."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path_factory.mktemp("data"), allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


def test_transport_partial_renders_on_screening_and_edit_only(client: TestClient) -> None:
    for path in ("/ui/screening", "/ui/edit"):
        html = client.get(path).text
        assert 'id="transport-bar"' in html, path
        assert 'id="command-palette"' in html, path
        assert "/static/editor_transport.js" in html, path
    for path in ("/ui/canvas", "/ui/color"):
        html = client.get(path).text
        assert 'id="transport-bar"' not in html, path
        assert 'id="command-palette"' not in html, path


def test_transport_script_is_served(client: TestClient) -> None:
    r = client.get("/static/editor_transport.js")
    assert r.status_code == 200
    assert "state/transport" in r.text
    assert "commands/search" in r.text


def test_transport_endpoint_round_trip(client: TestClient) -> None:
    play = client.post("/api/editors/state/transport?action=play", json={"duration_f": 90})
    assert play.status_code == 200
    assert play.json()["transport"]["playing"] is True
    seek = client.post("/api/editors/state/transport?action=seek", json={"duration_f": 90, "frame": 30})
    assert seek.json()["transport"]["position_f"] == 30
    rate = client.post("/api/editors/state/transport?action=rate", json={"duration_f": 90, "rate": 1.5})
    assert rate.json()["transport"]["rate"] == 1.5


def test_command_search_endpoint(client: TestClient) -> None:
    everything = client.get("/api/editors/commands/search").json()["commands"]
    assert everything
    hits = client.get("/api/editors/commands/search?q=play").json()["commands"]
    assert hits
    assert all(
        "play" in c["id"].lower() or "play" in c["label"].lower() or "play" in c["category"].lower() for c in hits
    )
