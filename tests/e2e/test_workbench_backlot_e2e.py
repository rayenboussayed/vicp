"""E2E: the plugin workbench host (/plugins/workbench) and the Backlot event log (/api/backlot/log).

Workbenches are loaded through the same runtime endpoint the Plugins page uses,
so these tests cover the whole path: plugin tree on disk -> runtime registry ->
hosted page or sandboxed run. The Backlot log is read from a project's
``events.json`` on disk.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web.app import create_app

PAGE_HTML = '<!doctype html>\n<html lang="en"><body><h1>Page workbench</h1><p>served as written</p></body></html>\n'

TOOL_SOURCE = '''"""Echo workbench: returns the params and the sum of a and b."""


def run(params):
    """Echo the params and add a and b."""
    return {"echo": params, "total": params.get("a", 0) + params.get("b", 0)}
'''

# Fails only when asked, so loading it with no params succeeds and the run endpoint is what breaks.
BROKEN_SOURCE = '''def run(params):
    """A workbench that fails on request."""
    if params.get("fail"):
        raise ValueError("workbench exploded")
    return {"ok": True}
'''


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path_factory.mktemp("data"), allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


def _write_workbench(root: Path, folder: str, manifest: dict[str, object], entry: str, source: str) -> Path:
    """Create one plugin directory with its plugin.json and entry file."""
    plugin_dir = root / folder
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / entry).write_text(source, encoding="utf-8")
    return plugin_dir


@pytest.fixture
def loaded_workbenches(client: TestClient, tmp_path: Path) -> Iterator[Path]:
    """Load an HTML, a Python and a broken workbench through the runtime endpoint, then unload them."""
    root = tmp_path / "plugins"
    _write_workbench(
        root,
        "page",
        {
            "name": "e2e-page",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "panel.html",
            "workbenches": ["bench-page"],
        },
        "panel.html",
        PAGE_HTML,
    )
    _write_workbench(
        root,
        "tool",
        {"name": "e2e-tool", "version": "1.0.0", "kind": "editor", "entry": "tool.py", "workbenches": ["bench-tool"]},
        "tool.py",
        TOOL_SOURCE,
    )
    _write_workbench(
        root,
        "broken",
        {
            "name": "e2e-broken",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "broken.py",
            "workbenches": ["bench-broken"],
        },
        "broken.py",
        BROKEN_SOURCE,
    )
    loaded = client.post("/api/editors/plugins/runtime/load", json={"directory": str(root), "sandboxed": True})
    assert loaded.status_code == 200
    assert {"e2e-page", "e2e-tool", "e2e-broken"} <= set(loaded.json()["loaded"])
    yield root
    for name in ("e2e-page", "e2e-tool", "e2e-broken"):
        client.post("/api/editors/plugins/runtime/unload", json={"name": name})


# ---------------------------------------------------------------------------
# Plugin workbench hosting
# ---------------------------------------------------------------------------


def test_workbench_page_serves_html_with_csp(client: TestClient, loaded_workbenches: Path) -> None:
    r = client.get("/plugins/workbench", params={"name": "bench-page"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.text == PAGE_HTML
    csp = r.headers["content-security-policy"]
    assert "sandbox" in csp
    assert "allow-same-origin" not in csp  # the page never shares the dashboard's origin
    assert "default-src" in csp


def test_workbench_page_generates_a_run_form_for_python(client: TestClient, loaded_workbenches: Path) -> None:
    r = client.get("/plugins/workbench", params={"name": "bench-tool"})
    assert r.status_code == 200
    assert r.headers["content-security-policy"]
    html = r.text
    assert "<h1>bench-tool</h1>" in html
    assert "run(params)" in html
    assert "Echo workbench: returns the params and the sum of a and b." in html
    assert 'action="/plugins/workbench/run"' in html
    assert 'name="name" value="bench-tool"' in html


def test_workbench_run_returns_the_json_result(client: TestClient, loaded_workbenches: Path) -> None:
    r = client.post("/plugins/workbench/run", json={"name": "bench-tool", "params": {"a": 2, "b": 3}})
    assert r.status_code == 200
    assert r.json() == {"echo": {"a": 2, "b": 3}, "total": 5}
    # The form the generated page serves posts the same payload form-encoded.
    form = client.post(
        "/plugins/workbench/run",
        data={"name": "bench-tool", "params": json.dumps({"a": 4, "b": 1})},
    )
    assert form.status_code == 200
    assert form.json() == {"echo": {"a": 4, "b": 1}, "total": 5}


def test_workbench_unknown_name_is_404(client: TestClient, loaded_workbenches: Path) -> None:
    assert client.get("/plugins/workbench", params={"name": "no-such-bench"}).status_code == 404
    assert client.get("/plugins/workbench").status_code == 404
    assert client.post("/plugins/workbench/run", json={"name": "no-such-bench", "params": {}}).status_code == 404


def test_workbench_broken_entry_is_400(client: TestClient, loaded_workbenches: Path) -> None:
    assert loaded_workbenches.exists()  # the fixture loaded the workbenches as a side effect
    r = client.post("/plugins/workbench/run", json={"name": "bench-broken", "params": {"fail": True}})
    assert r.status_code == 400
    assert "workbench exploded" in r.json()["detail"]
    # A page workbench is not runnable either.
    page = client.post("/plugins/workbench/run", json={"name": "bench-page", "params": {}})
    assert page.status_code == 400
    assert "page" in page.json()["detail"]


# ---------------------------------------------------------------------------
# Backlot events feed
# ---------------------------------------------------------------------------


def _write_events(project: Path, entries: list[dict[str, object]]) -> Path:
    """Write a project's events.json and return its path."""
    project.mkdir(parents=True, exist_ok=True)
    path = project / "events.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_backlot_log_returns_entries_newest_first_capped_at_200(client: TestClient, tmp_path: Path) -> None:
    project = tmp_path / "logged"
    entries: list[dict[str, object]] = [
        {"kind": "tick", "payload": {"index": index}, "timestamp": float(index)} for index in range(1, 206)
    ]
    _write_events(project, entries)

    r = client.get("/api/backlot/log", params={"root": str(project)})
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 200  # capped: the five oldest entries are dropped
    stamps = [entry["timestamp"] for entry in data]
    assert stamps == sorted(stamps, reverse=True)
    assert stamps[0] == 205.0
    assert stamps[-1] == 6.0


def test_backlot_log_missing_file_is_empty(client: TestClient, tmp_path: Path) -> None:
    project = tmp_path / "quiet"
    project.mkdir()
    r = client.get("/api/backlot/log", params={"root": str(project)})
    assert r.status_code == 200
    assert r.json() == []
    assert not (project / "events.json").exists()  # a read never creates the log
    assert client.get("/api/backlot/log", params={"root": str(tmp_path / "missing")}).status_code == 404


def test_backlot_log_since_filters(client: TestClient, tmp_path: Path) -> None:
    project = tmp_path / "since"
    _write_events(
        project,
        [
            {"kind": "script", "timestamp": 1.0},
            {"kind": "render", "timestamp": 5.0},
            {"kind": "package", "timestamp": 9.0},
        ],
    )
    everything = client.get("/api/backlot/log", params={"root": str(project)}).json()
    assert [entry["kind"] for entry in everything] == ["package", "render", "script"]

    filtered = client.get("/api/backlot/log", params={"root": str(project), "since": 5}).json()
    assert [entry["kind"] for entry in filtered] == ["package", "render"]  # inclusive at the boundary

    none = client.get("/api/backlot/log", params={"root": str(project), "since": 10}).json()
    assert none == []
