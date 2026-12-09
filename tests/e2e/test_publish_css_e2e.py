"""End to end: the explainer publish stage and the film.html CSS placement import over HTTP.

The publish stage really runs inside the ``animated_explainer`` pipeline through
``/api/pipeline/run`` and its queued log entry is read back from disk. A Timeline
exported to film.html with class-based CSS placement is imported back through the
film HTML parse route, and the placement itself is checked on the core importer
(the parse route only summarises the document).
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from vicp.core.film_html import film_to_timeline, timeline_to_film_html
from vicp.core.schemas import ImageSource, Layer, Timeline, Transform

TOKEN = "e2e-publish-css-token-1234567890"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFS_DIR = REPO_ROOT / "pipeline_defs"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    port, data = free_port(), tmp_path_factory.mktemp("e2e-publish-css")
    env = {**os.environ, "VICP_DATA_DIR": str(data), "VICP_TOKEN": TOKEN, "VICP_PORT": str(port)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "vicp", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{base}/healthz", timeout=1).status_code == 200:
                break
        except httpx.TransportError:
            time.sleep(0.2)
    else:
        proc.kill()
        raise RuntimeError(proc.stderr.read().decode() if proc.stderr else "server did not start")
    yield base
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=30)


@pytest.fixture(scope="module")
def api(server: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=server, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=120) as client:
        yield client


def checkpoint(project_dir: Path, stage: str) -> dict[str, Any]:
    saved: dict[str, Any] = json.loads((project_dir / f"{stage}.json").read_text(encoding="utf-8"))
    return saved


def test_explainer_pipeline_runs_the_publish_stage_over_http(api: httpx.Client, tmp_path: Path) -> None:
    """The real animated_explainer run ends in publish, which queues a logged entry on disk."""
    project = tmp_path / "explainer"
    response = api.post(
        "/api/pipeline/run",
        json={
            "manifest_path": str(DEFS_DIR / "animated_explainer.yaml"),
            "project_dir": str(project),
            "topic": "why tides happen",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    stages = [stage["stage"] for stage in body["stages"]]
    assert stages[-1] == "publish" and "publish" in stages
    assert all(stage["ok"] for stage in body["stages"]), [s for s in body["stages"] if not s["ok"]]
    saved = checkpoint(project, "publish")
    assert saved["status"] == "completed" and saved["approved"] is True
    publish = saved["data"]["publish"]
    assert publish["status"] == "queued"
    assert publish["external"] is False
    assert publish["platforms"] == ["youtube"]
    assert publish["metadata"]["title"] == "why tides happen"
    log_path = Path(publish["log_path"])
    assert log_path.is_file()
    entries = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert entries[0]["status"] == "queued"
    assert (entries[0]["platform"], entries[0]["title"]) == ("youtube", "why tides happen")


def _class_based_film(timeline: Timeline) -> str:
    """Export ``timeline``, then move the clip's inline placement into a CSS class rule."""
    html = timeline_to_film_html(timeline)
    style = re.search(r'style="([^"]*)"', html)
    assert style is not None
    html = html.replace(style.group(0), "", 1)
    html = html.replace('class="clip"', 'class="clip hero"', 1)
    return html.replace("</style>", f".hero{{{style.group(1)}}}</style>", 1)


def test_exported_film_with_css_class_placement_imports_back(api: httpx.Client) -> None:
    """A Timeline exported to film.html with a class-based placement keeps it through the import."""
    timeline = Timeline(
        fps=30,
        width=640,
        height=360,
        duration_f=30,
        layers=[
            Layer(
                id="card",
                start_f=0,
                end_f=30,
                source=ImageSource(asset="card.png"),
                transform=Transform(x=0.1, y=0.2, width=0.5, height=0.4),
            )
        ],
    )
    html = _class_based_film(timeline)
    assert 'class="clip hero"' in html
    assert ".hero{left:64px;top:72px;width:320px;height:144px}" in html
    assert 'style="left:' not in html

    summary = api.post("/api/editors/film/html/parse", json={"html": html})
    assert summary.status_code == 200, summary.text
    assert summary.json() == {"width": 640, "height": 360, "duration": 1.0, "tracks": 1, "clips": 1}

    imported = film_to_timeline(html)
    assert (imported.width, imported.height) == (640, 360)
    transform = imported.layers[0].transform
    for got, want, size in (
        (transform.x, 0.1, 640),
        (transform.y, 0.2, 360),
        (transform.width, 0.5, 640),
        (transform.height, 0.4, 360),
    ):
        assert got is not None and abs(got - want) * size <= 1
    # the class rule really carried the placement: without it the clip imports unplaced
    assert film_to_timeline(html.replace(".hero{", ".unused{")).layers[0].transform.x == 0.0


def test_run_reports_the_documented_manifest_and_project_errors(api: httpx.Client, tmp_path: Path) -> None:
    """A manifest that is not there is a 404, and an omitted project dir is a 422."""
    missing = api.post(
        "/api/pipeline/run",
        json={"manifest_path": str(DEFS_DIR / "not_a_pipeline.yaml"), "project_dir": str(tmp_path / "p")},
    )
    assert missing.status_code == 404
    assert missing.json() == {"detail": "manifest not found"}

    no_project = api.post("/api/pipeline/run", json={"manifest_path": str(DEFS_DIR / "animated_explainer.yaml")})
    assert no_project.status_code == 422
    assert any(error["loc"] == ["body", "project_dir"] for error in no_project.json()["detail"])
