"""job_events: JSON-lines job event log - validation, clamping, filtering and bounded reads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vicp.core.job_events import KINDS, JobEventLog, event, from_dict, to_dict


def _log(tmp_path: Path) -> JobEventLog:
    return JobEventLog(tmp_path / "events" / "job.jsonl")


def test_event_clamps_progress_and_validates_kind() -> None:
    assert event("job-1", "progress", progress=1.7).progress == 1.0
    assert event("job-1", "progress", progress=-0.5).progress == 0.0
    assert event("job-1", "progress", progress=0.25).progress == 0.25
    with pytest.raises(ValueError, match="unknown job event kind"):
        event("job-1", "exploded")
    assert set(KINDS) == {"started", "progress", "log", "completed", "failed", "cancelled"}


def test_event_defaults_and_payload_is_copied() -> None:
    payload = {"frame": 3}
    item = event("job-1", "started", payload=payload, at=12.5)
    assert (item.job_id, item.kind, item.progress, item.message, item.at) == ("job-1", "started", 0.0, "", 12.5)
    assert item.payload == {"frame": 3}
    payload["frame"] = 4
    assert item.payload == {"frame": 3}
    assert event("job-1", "log").at > 0


def test_dict_round_trip() -> None:
    item = event("job-9", "completed", progress=1.0, message="done", payload={"url": "x.mp4"}, at=99.0)
    assert from_dict(to_dict(item)) == item


def test_from_dict_defaults_and_rejects_bad_records() -> None:
    item = from_dict({"job_id": "j", "kind": "log", "payload": [1, 2]})
    assert (item.progress, item.at, item.payload) == (0.0, 0.0, {})
    for bad in ({"kind": "log"}, {"job_id": "j"}, {"job_id": 1, "kind": "log"}):
        with pytest.raises(ValueError):
            from_dict(bad)
    with pytest.raises(ValueError, match="non-numeric"):
        from_dict({"job_id": "j", "kind": "log", "progress": "fast"})


def test_append_read_and_filter(tmp_path: Path) -> None:
    log = _log(tmp_path)
    assert log.read() == []  # missing file is an empty log
    for index in range(3):
        assert log.append(event("job-a", "progress", progress=index / 2, at=float(index))).job_id == "job-a"
    log.append(event("job-b", "failed", message="boom", at=3.0))
    assert [e.job_id for e in log.read()] == ["job-a", "job-a", "job-a", "job-b"]
    assert [e.progress for e in log.read("job-a")] == [0.0, 0.5, 1.0]
    assert log.read(limit=0) == []
    assert [e.message for e in log.read("job-b")] == ["boom"]
    assert log.path.read_text(encoding="utf-8").count("\n") == 4


def test_since_is_strict_and_per_job(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append(event("job-a", "started", at=1.0))
    log.append(event("job-a", "progress", at=2.0))
    log.append(event("job-b", "progress", at=3.0))
    assert [e.at for e in log.since("job-a", 1.0)] == [2.0]
    assert log.since("job-a", 5.0) == []
    assert log.since("job-c", 0.0) == []


def test_latest(tmp_path: Path) -> None:
    log = _log(tmp_path)
    assert log.latest("job-a") is None
    log.append(event("job-a", "started", at=1.0))
    log.append(event("job-a", "completed", progress=1.0, at=2.0))
    log.append(event("job-b", "failed", at=3.0))
    latest = log.latest("job-a")
    assert latest is not None and latest.kind == "completed"


def test_clear_one_job_then_all(tmp_path: Path) -> None:
    log = _log(tmp_path)
    for job in ("job-a", "job-a", "job-b"):
        log.append(event(job, "log"))
    assert log.clear("job-a") == 2
    assert [e.job_id for e in log.read()] == ["job-b"]
    assert log.clear("job-a") == 0
    assert log.clear() == 1
    assert log.read() == [] and not log.path.exists()
    assert log.clear() == 0


def test_corrupt_and_truncated_lines_are_skipped(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.path.parent.mkdir(parents=True)
    good = json.dumps(to_dict(event("job-a", "started", at=1.0)))
    log.path.write_text(
        "\n".join(
            [
                good,
                '{"job_id": "job-a", "kind": "pro',
                "[1, 2]",
                '{"kind": "log"}',
                '{"job_id": "job-a", "kind": "log", "progress": "fast"}',
                "",
            ]
        ),
        encoding="utf-8",
    )
    assert [e.kind for e in log.read()] == ["started"]
    assert [e.kind for e in log.since("job-a", 0.0)] == ["started"]
    # A truncated UTF-8 tail decodes with replacement characters, fails JSON parsing, and is skipped.
    with log.path.open("ab") as stream:
        stream.write(good.encode("utf-8") + b"\n" + b'{"job_id": "\xf0\x9f')
    assert [e.kind for e in log.read()] == ["started", "started"]


def test_bounded_read_of_a_2000_event_file(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.path.parent.mkdir(parents=True)
    with log.path.open("w", encoding="utf-8") as stream:
        for index in range(2000):
            item = event(f"job-{index % 4}", "progress", progress=index / 1999, at=float(index))
            stream.write(json.dumps(to_dict(item)) + "\n")
    tail = log.read(limit=10)
    assert [e.at for e in tail] == [float(i) for i in range(1990, 2000)]
    assert tail[-1].progress == 1.0
    assert [e.at for e in log.read("job-3", limit=5)] == [1983.0, 1987.0, 1991.0, 1995.0, 1999.0]
    assert len(log.read(limit=5000)) == 2000
    assert log.latest("job-3") == log.read("job-3")[-1]
