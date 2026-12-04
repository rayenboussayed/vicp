"""The command line."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vidmcp import __main__ as cli


def test_token(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["token"])
    assert len(capsys.readouterr().out.strip()) >= 40


def test_serve_and_stdio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIDMCP_DATA_DIR", str(tmp_path))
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
