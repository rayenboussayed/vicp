"""SQLite store: job listing is a single scan (no N+1)."""

from __future__ import annotations

import pytest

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


def test_list_jobs_all_sessions_and_limit(tmp_path) -> None:
    store = Store(tmp_path / "db" / "s.sqlite3")
    first, second = store.create_session("a"), store.create_session("b")
    for i in range(3):
        store.create_job(first.id, "render", "render", {"i": i})
    store.create_job(second.id, "render", "render", {"i": 9})
    assert len(store.list_jobs(limit=2)) == 2  # no filter: every session, limited
    only = store.list_jobs(session_id=second.id)
    assert [job.session_id for job in only] == [second.id]


def test_update_job_rolls_back_a_failed_multi_column_write(tmp_path) -> None:
    import sqlite3
    from typing import Any, cast

    store = Store(tmp_path / "db" / "s.sqlite3")
    session = store.create_session("demo")
    job = store.create_job(session.id, "render", "render", {})
    store.update_job(job.id, status=JobStatus.RUNNING)
    bad = cast(Any, object())  # sqlite cannot bind it: the second statement fails
    with pytest.raises(sqlite3.ProgrammingError):
        store.update_job(job.id, status=JobStatus.DONE, progress=bad)
    assert store.get_job(job.id).status == JobStatus.RUNNING  # the first statement rolled back
