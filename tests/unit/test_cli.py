"""The command line."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from vicp import __main__ as cli


def test_token(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["token"])
    assert len(capsys.readouterr().out.strip()) >= 40


def test_serve_and_stdio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path))
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: served.update(host=host, port=port))
    cli.main(["serve", "--port", "9123"])
    assert served == {"host": "127.0.0.1", "port": 9123}
    with pytest.raises(SystemExit) as stop:
        cli.main(["serve", "--host", "0.0.0.0"])
    assert stop.value.code == 2

    ran: list[bool] = []

    async def fake_stdio(self: Any) -> None:
        ran.append(True)

    monkeypatch.setattr("mcp.server.MCPServer.run_stdio_async", fake_stdio)
    cli.main(["stdio"])
    assert ran == [True]


def test_serve_scale_renderer_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("VICP_GRAPHICS_BACKEND", raising=False)
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: served.update(host=host, port=port))
    cli.main(["serve", "--port", "9124", "--scale", "0.5", "--renderer", "pillow", "--json"])
    info = json.loads(capsys.readouterr().out)
    assert (info["host"], info["port"]) == ("127.0.0.1", 9124)
    assert info["dashboard_url"] == "http://127.0.0.1:9124/"
    assert info["mcp_url"] == "http://127.0.0.1:9124/mcp"
    assert info["renderer"] == "pillow" and info["graphics_backend"] == "pillow"
    assert info["preview_scale"] == 0.5
    assert served == {"host": "127.0.0.1", "port": 9124}
    # --renderer selects the backend for the process.
    assert os.environ["VICP_GRAPHICS_BACKEND"] == "pillow"


def test_serve_prints_a_text_line_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: None)
    cli.main(["serve", "--port", "9125"])
    line = capsys.readouterr().out.strip()
    assert line.startswith("vicp serve: dashboard http://127.0.0.1:9125/")
    assert "preview scale 1" in line


def test_serve_rejects_bad_scale_and_renderer(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (
        ["serve", "--scale", "0"],
        ["serve", "--scale", "1.5"],
        ["serve", "--scale", "wide"],
        ["serve", "--renderer", "bogus"],
        ["serve", "--port", "0"],
        ["serve", "--port", "wide"],
    ):
        with pytest.raises(SystemExit) as stop:
            cli.main(argv)
        assert stop.value.code == 2
        capsys.readouterr()


def test_serve_json_events_stay_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: None)

    cli.main(["serve", "--port", "9126", "--json"])
    quiet = capsys.readouterr()
    assert json.loads(quiet.out)["port"] == 9126
    assert quiet.err == ""  # no events without the flag

    cli.main(["serve", "--port", "9126", "--json", "--json-events"])
    loud = capsys.readouterr()
    assert json.loads(loud.out)["port"] == 9126  # the --json document is untouched
    events = [json.loads(line) for line in loud.err.splitlines() if line.strip()]
    assert [event["event"] for event in events] == ["start", "progress", "done"]
    assert {event["command"] for event in events} == {"serve"}
    assert events[1]["data"] == {"host": "127.0.0.1", "port": 9126}
    assert events[-1]["progress"] == 1.0


def test_serve_refusal_reports_an_error_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as stop:
        cli.main(["serve", "--host", "0.0.0.0", "--json-events"])
    assert stop.value.code == 2
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert [event["event"] for event in events] == ["start", "error"]
    assert events[-1]["data"] == {"exit_code": 2}
    assert "VICP_TOKEN" in str(events[-1]["message"])
