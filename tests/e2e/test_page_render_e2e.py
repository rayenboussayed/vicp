"""E2E: film.html page rendering and the plugin service/connector host surface.

The page half exports a small Timeline to film.html, renders frames without a
browser (``render_page_frame``) and checks the frame hashes are deterministic
across calls and differ between frames; the film HTML route accepts the same
page. The plugin half loads a plugin tree through the runtime endpoint and
reads the declared services and connectors from both the web routes and the MCP
tools - both surfaces share the process-local registry, so the fixtures put the
registry back the way they found it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mcp import Client

from vicp import mcp_server
from vicp.core.config import Settings
from vicp.core.film_html import timeline_to_film_html
from vicp.core.page_render import page_frame_hashes, render_page_frame
from vicp.core.schemas import Layer, TextSource, Timeline
from vicp.core.service import Service
from vicp.server.web.app import create_app

#: Service key environment variable the descriptor plugin declares.
SERVICE_KEY_ENV = "VICP_E2E_PAGE_RENDER_KEY"

#: Value set into it: must never be echoed back by a route or a tool.
SERVICE_KEY_VALUE = "e2e-super-secret"

PLUGIN_ENTRY = '''"""Descriptor plugin: declares services and connectors only."""


def run(params):
    """Echo the params back."""
    return {"params": params}
'''


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path_factory.mktemp("data"), allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


# ---------------------------------------------------------------------------
# Page rendering: Timeline -> film.html -> frame
# ---------------------------------------------------------------------------


def _small_timeline() -> Timeline:
    """Two text layers taking turns: the picture changes at the halfway frame."""
    return Timeline(
        fps=10,
        width=160,
        height=90,
        duration_f=40,
        layers=[
            Layer(id="intro", start_f=0, end_f=20, source=TextSource(kind="text", text="one")),
            Layer(id="outro", start_f=20, end_f=40, source=TextSource(kind="text", text="two words")),
        ],
    )


def test_render_page_frame_composites_a_film_html_page() -> None:
    tl = _small_timeline()
    html = timeline_to_film_html(tl, title="e2e")

    frame = render_page_frame(html, 0, fps=tl.fps)
    assert frame.index == 0
    assert frame.t == 0.0
    assert frame.image.shape == (tl.height, tl.width, 3)
    assert frame.image.dtype == np.uint8
    assert frame.timeline_summary == {
        "width": 160,
        "height": 90,
        "fps": 10,
        "duration_f": 40,
        "duration_s": 4.0,
        "layers": 2,
    }

    # Out-of-range frames clamp into the page's range instead of failing.
    assert render_page_frame(html, 10_000, fps=tl.fps).index == tl.duration_f - 1


def test_page_frame_hashes_are_deterministic_and_frame_specific() -> None:
    html = timeline_to_film_html(_small_timeline(), title="e2e")
    frames = [0, 25]

    first = page_frame_hashes(html, frames, fps=10)
    second = page_frame_hashes(html, frames, fps=10)

    assert first == second  # a repeat render is pixel-identical
    assert len(set(first)) == len(frames)  # but the two frames are not the same picture
    assert all(len(digest) == 64 and set(digest) <= set("0123456789abcdef") for digest in first)


def test_film_html_route_accepts_the_exported_page(client: TestClient) -> None:
    tl = _small_timeline()
    html = timeline_to_film_html(tl, title="e2e")

    r = client.post("/api/editors/film/html/parse", json={"html": html})
    assert r.status_code == 200
    data = r.json()
    assert (data["width"], data["height"]) == (tl.width, tl.height)
    assert data["tracks"] == 2
    assert data["clips"] == 2
    # The stage carries data-duration, so the parsed duration is the Timeline's exact length
    # (the clip-derived fallback would only reach the last clip's start).
    assert data["duration"] == pytest.approx(tl.duration_f / tl.fps)

    # The accepted page renders locally to the same stage size.
    frame = render_page_frame(html, 25, fps=tl.fps)
    assert frame.image.shape == (tl.height, tl.width, 3)


# ---------------------------------------------------------------------------
# Plugin services and connectors: web routes
# ---------------------------------------------------------------------------


@pytest.fixture
def runtime_registry(client: TestClient) -> Iterator[None]:
    """Leave the process-local plugin registry as the test found it."""
    before = {p["name"] for p in client.get("/api/editors/plugins/runtime/list").json()["plugins"]}
    yield
    for plugin in client.get("/api/editors/plugins/runtime/list").json()["plugins"]:
        if plugin["name"] not in before:
            client.post("/api/editors/plugins/runtime/unload", json={"name": plugin["name"]})


def _write_plugin_tree(root: Path) -> Path:
    """Write one plugin declaring a keyed service, a plain service and a connector."""
    plugin_dir = root / "descriptor"
    plugin_dir.mkdir(parents=True)
    manifest = {
        "name": "e2e-descriptor",
        "version": "1.0.0",
        "kind": "editor",
        "entry": "main.py",
        "services": [
            {
                "name": "e2e-tts",
                "models": "kokoro, sherpa",
                "api_key_env": SERVICE_KEY_ENV,
                "base_url": "https://tts.example",
            },
            {"name": "e2e-stt"},
        ],
        "connectors": ["github"],
    }
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / "main.py").write_text(PLUGIN_ENTRY, encoding="utf-8")
    return root


@pytest.fixture
def loaded_plugin_tree(client: TestClient, tmp_path: Path, runtime_registry: None) -> Path:
    """Load a descriptor plugin through the runtime endpoint, unloaded by ``runtime_registry``."""
    assert runtime_registry is None  # the fixture only restores the registry afterwards
    root = _write_plugin_tree(tmp_path / "plugins")
    loaded = client.post("/api/editors/plugins/runtime/load", json={"directory": str(root), "sandboxed": False})
    assert loaded.status_code == 200
    assert "e2e-descriptor" in loaded.json()["loaded"]
    return root


def _expected_services(configured: bool) -> list[dict[str, Any]]:
    """The descriptor plugin's services as the routes and tools report them."""
    return [
        {
            "name": "e2e-tts",
            "plugin": "e2e-descriptor",
            "api_key_env": SERVICE_KEY_ENV,
            "configured": configured,
            "models": ["kokoro", "sherpa"],
            "base_url": "https://tts.example",
        },
        {
            "name": "e2e-stt",
            "plugin": "e2e-descriptor",
            "api_key_env": None,
            "configured": False,
            "models": [],
            "base_url": None,
        },
    ]


def _expected_connectors() -> list[dict[str, Any]]:
    """The descriptor plugin's connectors as the routes and tools report them."""
    return [{"name": "github", "plugin": "e2e-descriptor", "target": "", "operations": []}]


def _mine(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Only the entries the descriptor plugin declares."""
    return [entry for entry in entries if entry["plugin"] == "e2e-descriptor"]


@pytest.mark.usefixtures("runtime_registry")
def test_services_and_connectors_are_empty_without_plugins(client: TestClient) -> None:
    assert client.get("/api/editors/plugins/services").json() == {"services": []}
    assert client.get("/api/editors/plugins/connectors").json() == {"connectors": []}


def test_services_and_connectors_routes_describe_loaded_plugins(
    client: TestClient, loaded_plugin_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert loaded_plugin_tree.is_dir()
    monkeypatch.delenv(SERVICE_KEY_ENV, raising=False)

    services = client.get("/api/editors/plugins/services")
    assert services.status_code == 200
    assert _mine(services.json()["services"]) == _expected_services(configured=False)

    connectors = client.get("/api/editors/plugins/connectors")
    assert connectors.status_code == 200
    assert _mine(connectors.json()["connectors"]) == _expected_connectors()

    # The configured flag follows the environment variable's presence...
    monkeypatch.setenv(SERVICE_KEY_ENV, SERVICE_KEY_VALUE)
    configured = client.get("/api/editors/plugins/services").json()
    assert _mine(configured["services"]) == _expected_services(configured=True)
    # ...and its value never reaches the response.
    assert SERVICE_KEY_VALUE not in json.dumps(configured)


# ---------------------------------------------------------------------------
# Plugin services and connectors: MCP tools
# ---------------------------------------------------------------------------


async def call(c: Client, tool: str, **args: Any) -> Any:
    """Call one MCP tool and return its structured content, failing on an error result."""
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content[0].text
    return r.structured_content if r.structured_content is not None else r.content


@pytest.mark.anyio
async def test_mcp_plugin_service_and_connector_tools(
    svc: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(SERVICE_KEY_ENV, raising=False)
    root = _write_plugin_tree(tmp_path / "mcp-plugins")
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        try:
            loaded = await call(c, "plugin_runtime_load", directory=str(root), sandboxed=False)
            assert "e2e-descriptor" in loaded["loaded"]

            services = await call(c, "plugin_services")
            assert _mine(services["services"]) == _expected_services(configured=False)

            connectors = await call(c, "plugin_connectors")
            assert _mine(connectors["connectors"]) == _expected_connectors()

            found = await call(c, "plugin_service_find", name="e2e-tts")
            assert found == _expected_services(configured=False)[0]

            missing = await c.call_tool("plugin_service_find", {"name": "no-such-service"})
            assert missing.is_error
            assert "unknown plugin service" in missing.content[0].text  # type: ignore[union-attr]

            monkeypatch.setenv(SERVICE_KEY_ENV, SERVICE_KEY_VALUE)
            found_configured = await call(c, "plugin_service_find", name="e2e-tts")
            assert found_configured["configured"] is True
            assert SERVICE_KEY_VALUE not in json.dumps(found_configured)
        finally:
            await call(c, "plugin_runtime_unload", name="e2e-descriptor")
