"""End to end: automatic artifact validation in the runner and machine-readable CLI events.

Two contracts this file pins down through the real surfaces:

- ``POST /api/pipeline/run`` validates every stage's declared artifacts by default, with no
  explicit flag: a stage whose data violates its declared schema fails and its completed
  checkpoint is never written, while a green run only checkpoints schema-valid artifacts.
- ``vicp inspect ... --json-events`` keeps the result JSON on stdout and streams one JSON
  object per line on stderr; without the flag stderr stays human (empty for a successful
  ``info``).
"""

from __future__ import annotations

import json
import os
import shutil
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

from vicp.core.artifact_schema import schema_for

TOKEN = "e2e-runner-cli-token-1234567890"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFS_DIR = REPO_ROOT / "pipeline_defs"

# framework_smoke stage -> (data key its handler writes, schema the manifest declares for it)
SMOKE_STAGES: list[tuple[str, str, str]] = [
    ("research", "research", "research_brief"),
    ("script", "script", "script"),
    ("compose", "compose", "render_report"),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    port, data = free_port(), tmp_path_factory.mktemp("e2e-runner-cli")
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


def run_pipeline(api: httpx.Client, manifest: Path, project_dir: Path, topic: str = "topic") -> httpx.Response:
    return api.post(
        "/api/pipeline/run",
        json={"manifest_path": str(manifest), "project_dir": str(project_dir), "topic": topic},
    )


def checkpoint(project_dir: Path, stage: str) -> dict[str, Any]:
    saved: dict[str, Any] = json.loads((project_dir / f"{stage}.json").read_text(encoding="utf-8"))
    return saved


# --- automatic artifact validation over HTTP ---


def test_framework_smoke_validates_automatically(api: httpx.Client, tmp_path: Path) -> None:
    project = tmp_path / "smoke"
    response = run_pipeline(api, DEFS_DIR / "framework_smoke.yaml", project, topic="automatic validation")
    assert response.status_code == 200, response.text
    body = response.json()
    stages = body["stages"]
    assert [stage["stage"] for stage in stages] == [name for name, _, _ in SMOKE_STAGES]
    assert all(stage["ok"] for stage in stages), [stage for stage in stages if not stage["ok"]]
    assert all("validation" not in stage["message"].lower() for stage in stages)
    # Every checkpoint was recorded with artifacts that satisfy the schema its manifest declares;
    # the invalid-artifact test below is what proves this validation runs by default.
    for stage, key, schema_name in SMOKE_STAGES:
        saved = checkpoint(project, stage)
        assert saved["status"] == "completed", stage
        schema = schema_for(schema_name)
        assert schema is not None, schema_name
        assert schema.validate(saved["data"][key]) == [], stage


def test_stage_with_invalid_artifacts_fails_without_a_checkpoint(api: httpx.Client, tmp_path: Path) -> None:
    manifest = tmp_path / "framework_smoke.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                # The smoke handlers are selected by pipeline name, so this custom manifest
                # still runs the real research -> script -> compose handlers.
                "name": "framework_smoke",
                "stages": [
                    # research writes {"topic": str, "sources": list, "brief": str}: no "lines",
                    # so the script schema must reject it.
                    {"name": "research", "produces": ["research"], "artifact": "script"},
                    {"name": "script", "produces": ["script"], "artifact": "script"},
                    {"name": "compose", "produces": ["compose"], "artifact": "render_report"},
                ],
            }
        ),
        encoding="utf-8",
    )
    # Validation is automatic: nothing in the manifest asks for it.
    assert "validate_artifacts" not in manifest.read_text(encoding="utf-8")

    project = tmp_path / "invalid"
    response = run_pipeline(api, manifest, project)
    assert response.status_code == 200, response.text
    stages = response.json()["stages"]
    assert [stage["stage"] for stage in stages] == ["research"]
    failed = stages[0]
    assert failed["ok"] is False
    assert "validation" in failed["message"].lower()
    assert "lines" in failed["message"]
    # The invalid stage never reached a completed checkpoint, and the later stages never ran.
    research = project / "research.json"
    if research.exists():
        saved = json.loads(research.read_text(encoding="utf-8"))
        assert saved["status"] != "completed"
        assert "research" not in (saved["data"] or {})
    assert not (project / "script.json").exists()
    assert not (project / "compose.json").exists()


# --- CLI JSON events ---


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "vicp", *args], capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")
    clip = tmp_path_factory.mktemp("cli-media") / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=10:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ],
        check=True,
    )
    return clip


def json_event_lines(text: str) -> list[dict[str, Any]]:
    """Parse stderr as JSON lines: every non-empty line must be one JSON object."""
    lines = [line for line in text.splitlines() if line.strip()]
    events: list[dict[str, Any]] = []
    for line in lines:
        payload = json.loads(line)
        assert isinstance(payload, dict), line
        events.append(payload)
    return events


def test_info_json_events_streams_json_lines_on_stderr(tiny_clip: Path) -> None:
    done = cli("inspect", "info", str(tiny_clip), "--json-events")
    assert done.returncode == 0, done.stderr
    info = json.loads(done.stdout)
    assert (info["width"], info["height"]) == (64, 36)
    assert info["duration_s"] > 0
    events = json_event_lines(done.stderr)
    assert events, "no JSON events on stderr"
    for event in events:
        assert set(event) == {"event", "command", "progress", "message", "data"}
        assert event["command"] == "inspect info"
        assert 0.0 <= event["progress"] <= 1.0
    # The stream is bookended and monotonic, so a machine can follow a run to its end.
    assert events[0]["event"] == "start"
    assert events[-1]["event"] == "done"
    assert [event["progress"] for event in events] == sorted(event["progress"] for event in events)
    assert events[-1]["progress"] == 1.0


def test_info_without_json_events_keeps_a_human_stderr(tiny_clip: Path) -> None:
    done = cli("inspect", "info", str(tiny_clip))
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["width"] == 64
    for line in done.stderr.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue  # human text, as expected without --json-events
        assert not isinstance(payload, dict), f"JSON event without --json-events: {line}"
