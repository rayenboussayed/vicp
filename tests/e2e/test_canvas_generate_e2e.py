"""E2E: the Canvas generate action renders real PNG assets, and the board shows them.

The generate route draws ``text``, ``number`` and ``data`` nodes through the SVG scene
factories into a PNG under the data directory and returns the same pixels inline as a
``data:image/png;base64`` URI; ``canvas_board.js`` puts that URI in the details ``<img>``.
Every asset check decodes the real bytes, never a mock.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web.app import create_app

GENERATE = "/api/editors/canvas/generate"
PNG_PREFIX = "data:image/png;base64,"


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the data dir at tmp_path: the route builds its own Settings(), so it reads the env."""
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def client(data_dir: Path) -> Iterator[TestClient]:
    settings = Settings(data_dir=data_dir, allowed_hosts=["testserver"])
    with TestClient(create_app(Service(settings))) as test_client:
        yield test_client


def _generate(client: TestClient, node_id: str, kind: str, text: str = "") -> dict[str, object]:
    """POST one board node to the generate route and return the parsed answer."""
    response = client.post(
        GENERATE,
        json={"node_id": node_id, "nodes": [{"id": node_id, "kind": kind, "text": text}]},
    )
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


def _assert_real_png(client: TestClient, data_dir: Path, node_id: str, kind: str, text: str = "") -> str:
    """Generate one node, check the answer and its file are a real PNG, and return the URI."""
    body = _generate(client, node_id, kind, text)
    assert body["node_id"] == node_id
    assert body["kind"] == kind
    assert body["dry_run"] is False
    uri = body["data_uri"]
    assert isinstance(uri, str)
    assert uri.startswith(PNG_PREFIX)
    asset = data_dir / str(body["asset"])
    assert asset.is_file()
    assert asset.parent.name == "canvas_generated"
    raw = base64.b64decode(uri.removeprefix(PNG_PREFIX))
    assert raw == asset.read_bytes()  # the inline image is exactly the file on disk
    with Image.open(io.BytesIO(raw)) as image:
        assert image.format == "PNG"
        assert image.getbbox() is not None  # a drawn picture, not an empty frame
    return uri


def test_text_node_renders_a_real_png(client: TestClient, data_dir: Path) -> None:
    uri = _assert_real_png(client, data_dir, "n-e2e-text", "text", "Hello canvas")
    assert uri.startswith(PNG_PREFIX)


def test_number_and_data_nodes_also_render(client: TestClient, data_dir: Path) -> None:
    text = _assert_real_png(client, data_dir, "n-e2e-text-2", "text", "Hello canvas")
    number = _assert_real_png(client, data_dir, "n-e2e-number", "number", "42|Downloads")
    data = _assert_real_png(client, data_dir, "n-e2e-data", "data", "3 7 5 9")
    # Each kind draws its own scene instead of sharing one placeholder picture.
    assert len({text, number, data}) == 3


def test_unknown_kind_returns_dry_run_with_an_error(client: TestClient) -> None:
    body = _generate(client, "n-e2e-hologram", "hologram")
    assert body["dry_run"] is True
    assert "hologram" in str(body["error"])
    assert "data_uri" not in body


def test_malformed_node_payload_is_400(client: TestClient) -> None:
    for nodes in ([{"id": "   "}], [{"kind": "text"}], [{"id": 7}]):
        response = client.post(GENERATE, json={"node_id": "n-e2e-bad", "nodes": nodes})
        assert response.status_code == 400, nodes
        detail = response.json()["detail"]
        assert "invalid node payload" in detail
        assert "id" in detail


def test_canvas_board_script_shows_the_data_uri_in_an_image(client: TestClient) -> None:
    script = client.get("/static/canvas_board.js")
    assert script.status_code == 200
    js = script.text
    # The generate answer's data URI reaches the details <img>, guarded to PNG URIs only.
    assert "result.data_uri" in js
    assert "detailsImage.src" in js
    assert "data:image/png;base64," in js
    html = client.get("/ui/canvas").text
    assert '<img id="node-details-image"' in html
