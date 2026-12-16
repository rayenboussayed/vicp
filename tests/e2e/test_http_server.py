"""End to end: the real ``vicp serve`` process over HTTP, driven by the official MCP client with a token."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

pytestmark = pytest.mark.anyio
TOKEN = "e2e-token-1234567890"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    port, data = free_port(), tmp_path_factory.mktemp("e2e")
    env = {**os.environ, "VICP_DATA_DIR": str(data), "VICP_TOKEN": TOKEN, "VICP_PORT": str(port)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "vicp", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    base = f"http://127.0.0.1:{port}"
    # Time-based readiness budget: on a heavily loaded shared host the server
    # import can take far longer than a fixed retry count allows (~20 s before);
    # 60 s of wall clock keeps the fixture honest without weakening any assert.
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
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


async def test_agent_workflow_over_http(server: str, media: dict[str, Path]) -> None:
    assert httpx.post(f"{server}/mcp", json={}).status_code == 401
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {TOKEN}"})
    async with Client(streamable_http_client(f"{server}/mcp", http_client=http)) as c:
        sid = (await c.call_tool("session_create", {"title": "e2e"})).structured_content["id"]  # type: ignore[index]
        with media["clip"].open("rb") as fh:  # streamed upload, constant memory on the server
            put = httpx.put(
                f"{server}/api/sessions/{sid}/assets/clip.mp4", content=fh, headers={"Authorization": f"Bearer {TOKEN}"}
            )
        assert put.status_code == 201, put.text
        tl = {
            "width": 160,
            "height": 90,
            "duration_f": 30,
            "layers": [
                {"id": "v", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "clip.mp4"}},
                {
                    "id": "t",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "text", "text": "e2e", "size": 0.2},
                    "enter": {"type": "pop"},
                },
            ],
        }
        saved = await c.call_tool("timeline_save", {"session_id": sid, "name": "main", "timeline": tl})
        assert not saved.is_error
        job = (await c.call_tool("render", {"session_id": sid, "timeline": "main", "wait_s": 180})).structured_content
        assert job and job["status"] == "done", job
        qc = (await c.call_tool("quality_check", {"session_id": sid, "asset": "render.mp4"})).structured_content
        assert qc and qc["pass"], qc
    got = httpx.get(f"{server}/api/sessions/{sid}/assets/render.mp4", headers={"Authorization": f"Bearer {TOKEN}"})
    assert got.status_code == 200 and got.content[4:8] == b"ftyp"


def test_dashboard_requires_login(server: str) -> None:
    with httpx.Client(base_url=server, follow_redirects=False) as web:
        assert web.get("/").headers["location"] == "/login"
        assert web.post("/login", data={"token": TOKEN}).status_code == 303
        assert "Queues" in web.get("/ui/overview").text


def test_editor_pages_render(server: str) -> None:
    with httpx.Client(base_url=server, follow_redirects=False) as web:
        web.post("/login", data={"token": TOKEN})
        for path, marker in (
            ("/ui/screening", "Screening"),
            ("/ui/edit", "Edit editor"),
            ("/ui/canvas", "Canvas"),
            ("/ui/color", "Color editor"),
            ("/ui/shot", "Shot editor"),
            ("/ui/finish", "Finish editor"),
            ("/ui/corpus", "Corpus editor"),
            ("/ui/pipeline", "Pipeline editor"),
            ("/ui/render", "Render"),
            ("/ui/scene", "Scene editor"),
            ("/ui/decisions", "Decisions"),
        ):
            r = web.get(path)
            assert r.status_code == 200, path
            assert marker in r.text, path


def test_phase3_endpoints_over_http(server: str) -> None:
    # Cookie-authenticated /api mutations require HX-Request (CSRF guard),
    # exactly like the dashboard's own fetch calls.
    with httpx.Client(base_url=server, follow_redirects=False, headers={"HX-Request": "true"}) as web:
        web.post("/login", data={"token": TOKEN})
        # providers + gpu
        assert web.get("/api/editors/providers/contracts").json()["providers"]
        assert "available" in web.get("/api/editors/gpu").json()
        # pacing + stock plan
        pacing = web.post("/api/editors/analysis/pacing", json={"shot_durations": [2.0, 3.0]}).json()
        assert pacing["rhythm"] == "medium"
        stock = web.post("/api/editors/stock/search-plan", json={"query": "ocean"}).json()
        assert stock["queries"]
        # transcript round-trip
        srt = "1\n00:00:01,000 --> 00:00:02,000\nHi there\n"
        parsed = web.post("/api/editors/transcript/parse", json={"text": srt}).json()
        assert parsed["cues"]
        # character bundle
        bundle = web.post(
            "/api/editors/character/bundle",
            json={
                "design": {"id": "c1", "name": "Hero"},
                "rig": {"parts": [{"name": "root"}]},
                "poses": {"poses": [{"name": "idle"}]},
                "actions": {"actions": [{"pose": "idle", "start_f": 0, "end_f": 30}]},
            },
        ).json()
        assert bundle["ok"] is True
