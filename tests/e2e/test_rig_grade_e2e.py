"""End to end: the newest features, the rig player output and the grade render path.

The character animation pipeline runs through the real HTTP pipeline API with an
``out_dir`` and must leave rig SVG frame files on disk. The edit grade route is
driven over HTTP with a real LUT, the graded render runs through the Service, and
an invalid LUT is a 4xx with a clear detail.

The rig player is developed in parallel: the test waits for it briefly and only
skips when it is still absent, so a concurrent checkout still runs it once the
module lands.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from vicp.core.config import Settings
from vicp.core.db import FINISHED, Job, JobStatus
from vicp.core.schemas import Timeline
from vicp.core.service import Service
from vicp.server.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFS_DIR = REPO_ROOT / "pipeline_defs"
RIG_PLAYER = REPO_ROOT / "vicp" / "core" / "rig_player.py"

# The smallest valid Timeline the edit routes accept: one gradient layer over 30 frames.
MINIMAL_TIMELINE: dict[str, Any] = {
    "fps": 30,
    "width": 160,
    "height": 90,
    "duration_f": 30,
    "layers": [
        {
            "id": "bg",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "gradient", "colors": ["#101018", "#2b1d3a"]},
        }
    ],
}


@pytest.fixture
def service(settings: Settings) -> Service:
    return Service(settings)


@pytest.fixture
def client(service: Service) -> Iterator[TestClient]:
    with TestClient(create_app(service)) as c:
        yield c


# --- the rig player output through the HTTP pipeline API -------------------------------------------------


def _require_rig_player(timeout_s: float = 20.0) -> None:
    """Wait briefly for the concurrently developed rig player, then skip if it is still absent."""
    deadline = time.monotonic() + timeout_s
    while not RIG_PLAYER.is_file() and time.monotonic() < deadline:
        time.sleep(1.0)
    if not RIG_PLAYER.is_file():
        pytest.skip(f"rig player not present yet: {RIG_PLAYER}")


def _seed_project(project: Path, out_dir: Path) -> None:
    """Pre-seed the first checkpoint so the run carries out_dir and cheap render options.

    The pipeline API has no out_dir field: every stage reads it from the checkpoint
    data, and the runner carries the first checkpoint's data forward through all
    stages. Two half-second scenes at 320x180 keep the render tiny.
    """
    project.mkdir(parents=True, exist_ok=True)
    (project / "character_design.json").write_text(
        json.dumps(
            {
                "stage": "character_design",
                "data": {
                    "out_dir": str(out_dir),
                    "fps": 10,
                    "width": 320,
                    "height": 180,
                    "scene_plan": {
                        "scenes": [
                            {"id": 1, "action": "idle", "start_f": 0, "end_f": 5},
                            {"id": 2, "action": "wave", "start_f": 5, "end_f": 10},
                        ]
                    },
                },
            }
        ),
        encoding="utf-8",
    )


def test_character_animation_compose_over_http_writes_rig_svg_frames(client: TestClient, tmp_path: Path) -> None:
    _require_rig_player()
    project, out_dir = tmp_path / "project", tmp_path / "out"
    _seed_project(project, out_dir)
    response = client.post(
        "/api/pipeline/run",
        json={
            "manifest_path": str(DEFS_DIR / "character_animation.yaml"),
            "project_dir": str(project),
        },
    )
    assert response.status_code == 200, response.text
    stages = response.json()["stages"]
    manifest = yaml.safe_load((DEFS_DIR / "character_animation.yaml").read_text(encoding="utf-8"))
    assert [s["stage"] for s in stages] == [stage["name"] for stage in manifest["stages"]]
    assert all(s["ok"] for s in stages), [s for s in stages if not s["ok"]]

    saved = json.loads((project / "compose.json").read_text(encoding="utf-8"))
    assert saved["status"] == "completed"
    compose = saved["data"]["compose"]
    # out_dir reached the compose stage: it rendered instead of returning a dry run.
    assert compose["dry_run"] is False

    # The rig player wrote one SVG per played frame under out_dir/rig_frames.
    rig = compose["rig_frames"]
    assert rig["errors"] == []
    assert rig["count"] > 0 and rig["count"] == len(rig["files"])
    assert rig["capped"] is False  # 10 seeded frames, well under the inspection cap
    frames = [Path(name) for name in rig["files"]]
    assert all(path.is_file() and path.parent.name == "rig_frames" and path.suffix == ".svg" for path in frames)
    contents = {path.read_text(encoding="utf-8") for path in frames}
    assert len(contents) >= 2  # the poses really change across the two scenes
    for text in contents:
        assert "<svg" in text and 'data-part="' in text and text.strip().endswith("</svg>")


# --- the grade render path ------------------------------------------------------------------------------


def _write_cube(path: Path, entries: list[tuple[float, float, float]]) -> Path:
    """A 2x2x2 .cube LUT (red index fastest, the format's own order)."""
    rows = ["LUT_3D_SIZE 2", *(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in entries)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _identity_cube(path: Path) -> Path:
    return _write_cube(path, [(r, g, b) for b in (0.0, 1.0) for g in (0.0, 1.0) for r in (0.0, 1.0)])


def _invert_cube(path: Path) -> Path:
    """A real colour change: every channel comes out inverted."""
    return _write_cube(path, [(1 - r, 1 - g, 1 - b) for b in (0.0, 1.0) for g in (0.0, 1.0) for r in (0.0, 1.0)])


def _first_frame(path: Path, work: Path, settings: Settings) -> np.ndarray:
    """Decode frame 0 of ``path`` to an RGB array so grades are compared on pixels, not just bytes."""
    out = work / f"frame-{time.monotonic_ns()}.png"
    subprocess.run(
        [settings.ffmpeg, "-y", "-v", "error", "-i", str(path), "-frames:v", "1", str(out)],
        check=True,
    )
    with Image.open(out) as img:
        return np.asarray(img.convert("RGB"), dtype=np.int16)


async def _finished(service: Service, job: Job, timeout_s: float = 120.0) -> Job:
    """Poll the job row until the render pool finishes it (the worker runs in this loop)."""
    for _ in range(int(timeout_s * 10)):
        job = service.store.get_job(job.id)
        if job.status in FINISHED:
            return job
        await asyncio.sleep(0.1)
    raise AssertionError(f"job {job.kind} did not finish: {job}")


@pytest.mark.anyio
async def test_edit_grade_over_http_stores_the_lut_and_the_render_applies_it(svc: Service, tmp_path: Path) -> None:
    identity, invert = _identity_cube(tmp_path / "identity.cube"), _invert_cube(tmp_path / "invert.cube")
    transport = httpx.ASGITransport(app=create_app(svc))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        recorded = await client.post(
            "/api/edit/timeline/grade",
            json={"timeline": MINIMAL_TIMELINE, "lut_path": str(identity), "brightness": 1.1, "contrast": 0.9},
        )
        assert recorded.status_code == 200, recorded.text
        body = recorded.json()
        grade = body["grade"]
        assert grade["lut_path"] == str(identity) and grade["lut_size"] == 2
        assert (grade["brightness"], grade["contrast"]) == (1.1, 0.9)
        assert grade["stored"] == "timeline"
        assert [layer["id"] for layer in body["layers"]] == ["bg"]
        # The grade record is stored on the timeline itself, where the render reads it back.
        assert body["timeline"]["grade"] == str(identity)

        shifted = await client.post(
            "/api/edit/timeline/grade", json={"timeline": MINIMAL_TIMELINE, "lut_path": str(invert)}
        )
        assert shifted.status_code == 200, shifted.text
        graded_timeline = shifted.json()["timeline"]
        assert graded_timeline["grade"] == str(invert)

        # Render through the Service: the plain and the graded timeline of the same frames.
        session = svc.create_session("grade render")
        svc.save_timeline(session.id, "plain", Timeline.model_validate(MINIMAL_TIMELINE))
        svc.save_timeline(session.id, "graded", Timeline.model_validate(graded_timeline))
        plain = await _finished(svc, svc.render(session.id, "plain", "plain.mp4"))
        graded = await _finished(svc, svc.render(session.id, "graded", "graded.mp4"))
        assert (plain.status, graded.status) == (JobStatus.DONE, JobStatus.DONE), (plain.error, graded.error)
        assert plain.result is not None and plain.result["graded"] is False
        assert graded.result is not None and graded.result["graded"] is True

        rendered: dict[str, Path] = {}
        for name in ("plain.mp4", "graded.mp4"):
            response = await client.get(f"/api/sessions/{session.id}/assets/{name}")
            assert response.status_code == 200, response.text
            rendered[name] = tmp_path / name
            rendered[name].write_bytes(response.content)

    before = _first_frame(rendered["plain.mp4"], tmp_path, svc.settings)
    after = _first_frame(rendered["graded.mp4"], tmp_path, svc.settings)
    assert float(np.abs(before - after).mean()) > 30.0  # the LUT reached the rendered pixels


def test_edit_grade_rejects_an_invalid_lut(client: TestClient, tmp_path: Path) -> None:
    bad = tmp_path / "bad.cube"
    bad.write_text("LUT_3D_SIZE 2\n0 0 0\n", encoding="utf-8")  # too few entries to be a LUT
    response = client.post("/api/edit/timeline/grade", json={"timeline": MINIMAL_TIMELINE, "lut_path": str(bad)})
    assert response.status_code == 404
    assert response.json()["detail"] == f"invalid lut {str(bad)!r}"

    missing = tmp_path / "missing.cube"
    response = client.post("/api/edit/timeline/grade", json={"timeline": MINIMAL_TIMELINE, "lut_path": str(missing)})
    assert response.status_code == 404
    assert str(missing) in response.json()["detail"]

    # A blank path is refused by the schema (422) before any file lookup.
    response = client.post("/api/edit/timeline/grade", json={"timeline": MINIMAL_TIMELINE, "lut_path": ""})
    assert response.status_code == 422
    assert "lut_path" in response.text

    # The validate route rejects the same unreadable LUT.
    response = client.post("/api/edit/grade/validate", json={"lut_path": str(bad)})
    assert response.status_code == 404
    assert response.json()["detail"] == "invalid lut"
