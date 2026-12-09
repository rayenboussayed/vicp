"""End to end: the pipeline HTTP surface of the real ``vicp serve`` process.

Every test drives ``/api/pipeline`` over HTTP and asserts the real content: the YAML
manifests on disk, per-stage checkpoint files, and the run summary the route returns.
"""

from __future__ import annotations

import json
import os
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
import yaml

TOKEN = "e2e-pipeline-token-1234567890"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFS_DIR = REPO_ROOT / "pipeline_defs"
# The pipelines this file runs end to end, with the output its compose stage must report.
RUN_PIPELINES = [
    ("vlog", "vlog_final.mp4"),
    ("talking_head", "talking_head.mp4"),
    ("music", "music_video.mp4"),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    port, data = free_port(), tmp_path_factory.mktemp("e2e-pipelines")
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
    with httpx.Client(base_url=server, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=60) as client:
        yield client


def manifest_stages(name: str) -> list[str]:
    raw: dict[str, Any] = yaml.safe_load((DEFS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return [str(stage["name"]) for stage in raw["stages"]]


def checkpoint(project_dir: Path, stage: str) -> dict[str, Any]:
    saved: dict[str, Any] = json.loads((project_dir / f"{stage}.json").read_text(encoding="utf-8"))
    return saved


def run_pipeline(api: httpx.Client, pipeline: str, project_dir: Path, topic: str = "topic") -> httpx.Response:
    return api.post(
        "/api/pipeline/run",
        json={
            "manifest_path": str(DEFS_DIR / f"{pipeline}.yaml"),
            "project_dir": str(project_dir),
            "topic": topic,
        },
    )


def test_list_pipelines_over_http(api: httpx.Client) -> None:
    response = api.get("/api/pipeline/list")
    assert response.status_code == 200, response.text
    body = response.json()
    expected = sorted(p.stem for p in DEFS_DIR.glob("*.yaml"))
    assert len(expected) == 19
    assert body["pipelines"] == expected
    assert {"vlog", "talking_head", "music"} <= set(body["handlers"])


@pytest.mark.parametrize(("pipeline", "compose_output"), RUN_PIPELINES)
def test_run_pipeline_end_to_end_over_http(
    api: httpx.Client, tmp_path: Path, pipeline: str, compose_output: str
) -> None:
    stages = manifest_stages(pipeline)
    project = tmp_path / pipeline
    topic = f"{pipeline} end to end"
    response = run_pipeline(api, pipeline, project, topic)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [s["stage"] for s in body["stages"]] == stages
    assert all(s["ok"] for s in body["stages"]), [s for s in body["stages"] if not s["ok"]]
    assert [s["provider"] for s in body["stages"]] == [f"{name}-provider" for name in stages]
    assert body["budget_spent"] == pytest.approx(0.1 * len(stages))
    assert body["budget_reserved"] == pytest.approx(0.0)
    for name in stages:
        saved = checkpoint(project, name)
        assert saved["status"] == "completed", name
        assert saved["approved"] is True, name
    final = checkpoint(project, stages[-1])
    assert final["data"]["topic"] == topic
    assert final["data"]["compose"]["output"] == compose_output
    assert final["data"]["compose"]["qc"] == "passed"


def test_run_pipeline_with_invalid_name_over_http(api: httpx.Client, tmp_path: Path) -> None:
    project = tmp_path / "invalid"
    response = api.post(
        "/api/pipeline/run",
        json={"manifest_path": str(DEFS_DIR / "not_a_pipeline.yaml"), "project_dir": str(project)},
    )
    assert response.status_code == 404
    assert response.json() == {"detail": "manifest not found"}
    # the route rejects the name before it creates any checkpoint state
    assert not project.exists()


def test_run_twice_reuses_checkpoints_without_corrupting_state(api: httpx.Client, tmp_path: Path) -> None:
    stages = manifest_stages("vlog")
    project = tmp_path / "reuse"
    first = run_pipeline(api, "vlog", project, "checkpoint reuse")
    assert first.status_code == 200, first.text
    first_body = first.json()
    assert [s["stage"] for s in first_body["stages"]] == stages
    assert all(s["ok"] for s in first_body["stages"])
    archived_after_first = len(list((project / "archive").glob("*.json")))
    assert archived_after_first > 0

    second = run_pipeline(api, "vlog", project, "checkpoint reuse")
    assert second.status_code == 200, second.text
    second_body = second.json()
    assert [s["stage"] for s in second_body["stages"]] == stages
    assert all(s["ok"] for s in second_body["stages"])
    # the second run loaded the existing checkpoints and archived their superseded versions
    assert len(list((project / "archive").glob("*.json"))) > archived_after_first
    for name in stages:
        saved = checkpoint(project, name)
        assert saved["status"] == "completed", name
        assert saved["approved"] is True, name
    final = checkpoint(project, stages[-1])
    assert final["data"]["compose"]["output"] == "vlog_final.mp4"
    assert final["data"]["compose"]["qc"] == "passed"


def test_run_pipeline_with_malformed_manifest_is_422(api: httpx.Client, tmp_path: Path) -> None:
    """A YAML manifest that cannot be loaded is a client error, not a 500."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed\nstages: ::\n", encoding="utf-8")
    project = tmp_path / "bad_project"
    response = api.post(
        "/api/pipeline/run",
        json={"manifest_path": str(bad), "project_dir": str(project)},
    )
    assert response.status_code == 422
    assert response.json()["detail"].startswith("invalid manifest:")
    assert not project.exists()
