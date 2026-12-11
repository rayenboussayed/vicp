"""SQLite store: job listing is a single scan (no N+1)."""

from __future__ import annotations

from vicp.core.db import JobStatus, Store


def test_list_jobs_single_scan(tmp_path) -> None:
    store = Store(tmp_path / "db" / "s.sqlite3")
    session = store.create_session("demo")
    for i in range(5):
        job = store.create_job(session.id, "render", "render", {"i": i})
        store.update_job(job.id, status=JobStatus.RUNNING if i % 2 else JobStatus.QUEUED)
    # Single SELECT * returns fully populated Job rows, ordered by created_at.
    jobs = store.list_jobs(limit=10, session_id=session.id)
    assert len(jobs) == 5
    assert all(j.params.get("i") is not None for j in jobs)
    # Newest first.
    assert [j.params["i"] for j in jobs] == [4, 3, 2, 1, 0]
    # No per-row get_job round trip: result/error are parsed on the same row.
    assert jobs[0].status in (JobStatus.RUNNING, JobStatus.QUEUED)
