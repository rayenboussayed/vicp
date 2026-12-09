"""E2E: the Jobs page (/ui/jobs, /api/jobs/events) and the Backlot Decisions rail.

Both surfaces are read-only views over logs on disk: job progress events are
JSON lines under the data dir, and Backlot decisions are a JSON list in the
project folder. Each test asserts the parsed body, never just the status code,
so an endpoint that starts returning an empty payload fails.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vicp.core.config import Settings
from vicp.core.job_events import JobEventLog, event
from vicp.core.service import Service
from vicp.server.web.app import JOB_EVENTS_FILE, create_app


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="module")
def client(data_dir: Path) -> Iterator[TestClient]:
    settings = Settings(data_dir=data_dir, allowed_hosts=["testserver"])
    with TestClient(create_app(Service(settings))) as c:
        yield c


def _job_event_log(client: TestClient) -> JobEventLog:
    """The shared job event log of the service behind the test client."""
    return JobEventLog(Path(client.app.state.service.settings.data_dir) / JOB_EVENTS_FILE)


# ---------------------------------------------------------------------------
# Jobs page and its event log
# ---------------------------------------------------------------------------


def test_jobs_page_renders_table_events_and_script(client: TestClient) -> None:
    job = client.app.state.service.store.create_job(None, "render", "render", {})
    log = _job_event_log(client)
    log.append(event(job.id, "started", progress=0.1, message="Booting the renderer", at=100.0))
    log.append(event(job.id, "progress", progress=0.6, message="Halfway through", at=101.0))

    r = client.get("/ui/jobs")
    assert r.status_code == 200
    html = r.text
    assert 'id="jobs-panel"' in html
    assert "<table" in html
    assert 'aria-label="Jobs and their latest events"' in html
    assert job.id[:8] in html
    # The row's recent events come from the log, newest first for display.
    assert "Booting the renderer" in html and "Halfway through" in html
    assert html.index("Halfway through") < html.index("Booting the renderer")
    assert 'src="/static/jobs.js"' in html
    # Body-block regression guard: this copy only exists in jobs.html's body.
    assert "Queued, running and finished work, with each job's latest events." in html

    log.path.unlink()  # leave the shared client's log empty for the next tests


def test_jobs_script_is_served(client: TestClient) -> None:
    r = client.get("/static/jobs.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    js = r.text
    assert "/api/jobs/events" in js
    assert "setInterval" in js
    # Events are rendered with safe DOM APIs, never by injecting server strings as HTML.
    assert "textContent" in js
    assert "innerHTML" not in js


def test_job_events_unknown_job_is_empty(client: TestClient) -> None:
    assert client.get("/api/jobs/events", params={"job_id": "no-such-job"}).json() == []


def test_job_events_read_the_written_log_and_honour_the_limit(client: TestClient) -> None:
    log = _job_event_log(client)
    log.append(event("job-e2e", "started", progress=0.25, message="Starting", at=10.0))
    log.append(event("job-e2e", "progress", progress=0.5, message="Half way", at=11.0))
    log.append(event("job-e2e", "completed", progress=1.0, message="Done", at=12.0))
    log.append(event("job-other", "log", message="Another job", at=13.0))

    mine = client.get("/api/jobs/events", params={"job_id": "job-e2e"}).json()
    # File order, oldest first: the page reverses the list for display.
    assert [e["kind"] for e in mine] == ["started", "progress", "completed"]
    assert [e["at"] for e in mine] == [10.0, 11.0, 12.0]
    assert {e["job_id"] for e in mine} == {"job-e2e"}
    assert {"job_id", "kind", "progress", "message", "at", "payload"} <= set(mine[1])
    assert mine[1]["message"] == "Half way"
    assert mine[1]["progress"] == 0.5

    # limit keeps the newest matching events; 0 reads nothing.
    assert [e["kind"] for e in client.get("/api/jobs/events", params={"job_id": "job-e2e", "limit": 1}).json()] == [
        "completed"
    ]
    assert [e["kind"] for e in client.get("/api/jobs/events", params={"job_id": "job-e2e", "limit": 2}).json()] == [
        "progress",
        "completed",
    ]
    assert client.get("/api/jobs/events", params={"job_id": "job-e2e", "limit": 0}).json() == []

    # Without job_id every job's events are returned, capped by the same limit.
    everything = client.get("/api/jobs/events").json()
    assert {e["job_id"] for e in everything} == {"job-e2e", "job-other"}
    assert len(everything) == 4
    assert len(client.get("/api/jobs/events", params={"limit": 3}).json()) == 3

    log.path.unlink()  # leave the shared client's log empty for the next tests


# ---------------------------------------------------------------------------
# Backlot Decisions rail
# ---------------------------------------------------------------------------


def _write_decisions(root: Path, entries: list[object]) -> None:
    """Write a project's decisions.json."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "decisions.json").write_text(json.dumps(entries), encoding="utf-8")


def test_decisions_missing_log_is_empty_and_not_created(client: TestClient, tmp_path: Path) -> None:
    project = tmp_path / "quiet"
    project.mkdir()
    r = client.get("/api/backlot/decisions", params={"root": str(project)})
    assert r.status_code == 200
    assert r.json() == []
    assert not (project / "decisions.json").exists()  # a read never creates the log

    # A malformed log is an empty rail, never an error.
    (project / "decisions.json").write_text("{not json", encoding="utf-8")
    assert client.get("/api/backlot/decisions", params={"root": str(project)}).json() == []


def test_decisions_round_trips_newest_first_with_limit(client: TestClient, tmp_path: Path) -> None:
    project = tmp_path / "decided"
    entries: list[object] = [
        {"stage": "script", "choice": "short hook", "timestamp": 100.0},
        {"stage": "render", "choice": "prores", "timestamp": 300.0},
        {"stage": "music", "choice": "piano", "timestamp": 200.0},
        "not a decision",
    ]
    _write_decisions(project, entries)

    data = client.get("/api/backlot/decisions", params={"root": str(project)}).json()
    assert [d["stage"] for d in data] == ["render", "music", "script"]
    assert data[0]["choice"] == "prores"

    capped = client.get("/api/backlot/decisions", params={"root": str(project), "limit": 2}).json()
    assert [d["stage"] for d in capped] == ["render", "music"]


def test_decisions_404_for_a_bad_root(client: TestClient, tmp_path: Path) -> None:
    for bad_root in ("", str(tmp_path / "missing")):
        assert client.get("/api/backlot/decisions", params={"root": bad_root}).status_code == 404


def test_backlot_page_renders_decisions_rail_and_body(client: TestClient) -> None:
    r = client.get("/ui/backlot")
    assert r.status_code == 200
    html = r.text
    # Body-block regression guard: this copy only exists in backlot.html's body.
    assert "Living storyboard of one production" in html
    assert 'id="backlot-decisions"' in html
    assert 'aria-label="Decision log"' in html
    assert 'src="/static/backlot.js"' in html
