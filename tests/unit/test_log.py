"""vicp.core.log: debug gating, URL redaction, path folding, traced ops and file logging."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import pytest

from vicp.core.log import (
    LOG,
    _StdoutTee,
    debug_mode,
    default_level,
    default_log_file,
    health_check,
    redact_url,
    safe_path_text,
    setup_logging,
    speed_text,
    system_profile,
    traced,
)


@pytest.fixture
def clean_logging():
    """Snapshot and restore the shared logger and stdout around file-logging tests."""
    handlers = list(LOG.handlers)
    level = LOG.level
    propagate = LOG.propagate
    stdout = sys.stdout
    try:
        yield
    finally:
        for handler in list(LOG.handlers):
            LOG.removeHandler(handler)
            handler.close()
        for handler in handlers:
            LOG.addHandler(handler)
        LOG.setLevel(level)
        LOG.propagate = propagate
        sys.stdout = stdout


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"VICP_DEBUG": "1"}, True),
        ({"VICP_DEBUG": "true"}, True),
        ({"VICP_DEBUG": "YES"}, True),
        ({"VICP_DEBUG": " on "}, True),
        ({"VICP_DEBUG": "0"}, False),
        ({"VICP_DEBUG": "false"}, False),
        ({"VICP_DEBUG": ""}, False),
        ({}, False),
    ],
)
def test_debug_mode_matrix(env: dict[str, str], expected: bool) -> None:
    assert debug_mode(env) is expected
    assert default_level(env) == ("DEBUG" if expected else "INFO")


def test_default_log_file_lives_under_data_logs(tmp_path: Path) -> None:
    log_file = default_log_file(tmp_path / "data")
    assert log_file.parent == tmp_path / "data" / "logs"
    assert log_file.name.startswith("vicp_") and log_file.suffix == ".log"


def test_redact_url_hides_secrets_but_keeps_safe_params() -> None:
    token = "abcdefghijklmnopqrstuvwxyz0123456789"
    redacted = redact_url(f"https://example.com/watch?v=abcd&token={token}#frag")
    assert token not in redacted and "frag" not in redacted
    assert "v=abcd" in redacted and "token=" in redacted
    assert "hidden" not in redact_url("https://example.com/x?sig=hidden&k=v")
    assert redact_url("https://example.com/plain") == "https://example.com/plain"
    assert redact_url("http://[::1") == "http://[::1"
    long_value = "x" * 60
    assert long_value not in redact_url(f"https://example.com/x?note={long_value}")


def test_safe_path_text_folds_home(tmp_path: Path) -> None:
    assert safe_path_text(tmp_path / "a" / "b.mp4", home=tmp_path) == "~/a/b.mp4"
    outside = tmp_path.parent / "elsewhere.mp4"
    assert safe_path_text(outside, home=tmp_path) == str(outside)
    assert str(Path.home()) not in safe_path_text(Path.home() / "vid.mp4")


def test_speed_text() -> None:
    assert speed_text(10, 5) == "2.00x realtime"
    assert speed_text(0, 5) == "n/a" and speed_text(5, 0) == "n/a"


def test_traced_sync_success_and_failure(capsys: pytest.CaptureFixture[str]) -> None:
    LOG.setLevel(logging.DEBUG)

    @traced("op-ok")
    def ok(x: int) -> int:
        return x + 1

    @traced()
    def boom() -> None:
        raise ValueError("bad")

    with _capture_logs() as records:
        assert ok(1) == 2
    out = capsys.readouterr().out
    assert "[START] ok" in out and "[END] ok" in out
    assert any("START op-ok" in r.getMessage() for r in records)
    assert any("END   op-ok" in records[-1].getMessage() for r in [records[-1]])
    assert any("health op-ok" in r.getMessage() for r in records)

    with _capture_logs() as fail_records, pytest.raises(ValueError, match="bad"):
        boom()
    capsys.readouterr()
    assert any("FAIL" in r.getMessage() and "ValueError: bad" in r.getMessage() for r in fail_records)


@pytest.mark.anyio
async def test_traced_async_success_and_failure(capsys: pytest.CaptureFixture[str]) -> None:
    LOG.setLevel(logging.DEBUG)

    @traced("async-op")
    async def add(a: int, b: int) -> int:
        return a + b

    @traced("async-fail")
    async def fail() -> int:
        raise RuntimeError("no")

    with _capture_logs() as records:
        assert await add(1, 2) == 3
    assert "[START] add" in capsys.readouterr().out
    assert any("START async-op" in r.getMessage() for r in records)
    assert any("END   async-op" in r.getMessage() for r in records)

    with _capture_logs() as fail_records, pytest.raises(RuntimeError, match="no"):
        await fail()
    capsys.readouterr()
    assert any("FAIL" in r.getMessage() for r in fail_records)


def test_setup_logging_writes_file(tmp_path: Path, clean_logging: None) -> None:
    _ = clean_logging
    log_file = tmp_path / "logs" / "vicp_run.log"
    setup_logging(log_file, "INFO", "WARNING")
    LOG.info("to-file-only")
    LOG.warning("to-both")
    for handler in LOG.handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "to-file-only" in text and "to-both" in text and "pid=" in text
    setup_logging(None, "INFO", None)
    assert isinstance(LOG.handlers[0], logging.NullHandler)


def test_health_and_profile_are_secret_free(tmp_path: Path) -> None:
    health = health_check("render")
    assert "cpus=" in health and "ram_total=" in health and "disk_free=" in health
    profile = system_profile(data_dir=tmp_path, log_path=tmp_path / "x.log")
    assert "os=" in profile and "cpus=" in profile and "ram_total=" in profile
    assert "password" not in profile.lower()


def test_stdout_tee_mirrors_lines() -> None:
    import io

    mirror = io.StringIO()
    tee = _StdoutTee(mirror, logging.getLogger("vicp.tee-test"))
    try:
        assert tee.write("hello\nworld\n") == 12
        assert "hello" in mirror.getvalue() and "world" in mirror.getvalue()
        assert asyncio.run(_noop()) is None
    finally:
        tee.close()


async def _noop() -> None:
    return None


class _CaptureLogs:
    def __init__(self) -> None:
        self.records: list[logging.LogRecord] = []
        self.handler = _ListHandler(self.records)

    def __enter__(self) -> list[logging.LogRecord]:
        LOG.addHandler(self.handler)
        return self.records

    def __exit__(self, *exc: object) -> None:
        LOG.removeHandler(self.handler)
        self.handler.close()


class _ListHandler(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(level=logging.DEBUG)
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)


def _capture_logs() -> _CaptureLogs:
    return _CaptureLogs()
