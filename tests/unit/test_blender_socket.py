"""Live-Blender bridge socket client: protocol, validation and error handling."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from vicp.core.engines import blender_socket as bs


class _Bridge(threading.Thread):
    """Minimal JSON-lines bridge for protocol tests (no real Blender)."""

    def __init__(self, mode: str = "ok") -> None:
        super().__init__(daemon=True)
        self.mode = mode
        self.commands: list[dict[str, Any]] = []
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.port = int(self.listener.getsockname()[1])
        self.stop = False

    def run(self) -> None:
        while not self.stop:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            with conn:
                buf = b""
                while True:
                    while b"\n" not in buf:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        buf += chunk
                    if not buf:
                        break
                    line, buf = buf.split(b"\n", 1)
                    request = json.loads(line)
                    self.commands.append(request)
                    cmd = request.get("command")
                    if self.mode == "error":
                        reply: dict[str, Any] = {"ok": False, "error": "boom"}
                    elif self.mode == "nonobject":
                        reply = [1, 2, 3]  # type: ignore[assignment]
                    elif self.mode == "invalid":
                        conn.sendall(b"not-json\n")
                        continue
                    elif cmd == "list_objects":
                        reply = {"ok": True, "result": {"items": ["Cube", "Camera"]}}
                    elif cmd == "ping":
                        reply = {"ok": True, "result": {"pong": True}}
                    else:
                        reply = {"ok": True, "result": {"command": cmd}}
                    conn.sendall(json.dumps(reply).encode() + b"\n")

    def close(self) -> None:
        self.stop = True
        self.listener.close()


@pytest.fixture
def bridge() -> Iterator[_Bridge]:
    server = _Bridge()
    server.start()
    try:
        yield server
    finally:
        server.close()


def _client(port: int) -> bs.BlenderSocketClient:
    return bs.BlenderSocketClient("127.0.0.1", port, timeout_s=2.0)


def _deadline(seconds: float = 1.0) -> float:
    import time

    return time.monotonic() + seconds


def test_host_and_port_validation() -> None:
    with pytest.raises(ValueError, match="host"):
        bs.BlenderSocketClient("")
    with pytest.raises(ValueError, match="remote"):
        bs.BlenderSocketClient("example.com", allow_remote=False)
    assert bs.BlenderSocketClient("example.com", allow_remote=True).host == "example.com"
    for host in ("localhost", "::1", "127.0.0.1", "[::1]", " 127.0.0.1 "):
        assert bs.BlenderSocketClient(host).host in ("localhost", "::1", "127.0.0.1")
    # A DNS name that merely starts with "127." is not loopback.
    with pytest.raises(ValueError, match="remote"):
        bs.BlenderSocketClient("127.attacker.com")
    with pytest.raises(ValueError, match="control characters"):
        bs.BlenderSocketClient("127.0.0.1\x01")
    with pytest.raises(ValueError, match="at most"):
        bs.BlenderSocketClient("a" * 254)
    with pytest.raises(ValueError, match="non-empty"):
        bs.BlenderSocketClient("   ")
    with pytest.raises(ValueError, match="port"):
        bs.BlenderSocketClient(port=0)
    with pytest.raises(ValueError, match="timeout"):
        bs.BlenderSocketClient(timeout_s=0)


def test_send_and_helpers(bridge: _Bridge) -> None:
    with _client(bridge.port) as client:
        assert client.send("ping") == {"pong": True}
        assert client.list_objects() == ["Cube", "Camera"]
        assert client.execute_code("print(1)")["command"] == "execute_code"
        assert client.snapshot("/tmp/x.png")["command"] == "snapshot"
        with pytest.raises(ValueError, match="command"):
            client.send("")
        with pytest.raises(ValueError, match="code"):
            client.execute_code("  ")
        with pytest.raises(ValueError, match="path"):
            client.snapshot("")
    assert [c["command"] for c in bridge.commands] == ["ping", "list_objects", "execute_code", "snapshot"]


def test_bridge_available(bridge: _Bridge) -> None:
    assert bs.bridge_available("127.0.0.1", bridge.port) is True
    assert bs.bridge_available("127.0.0.1", 1) is False


def test_error_replies(monkeypatch: pytest.MonkeyPatch, bridge: _Bridge) -> None:
    for mode, message in (("error", "bridge error"), ("nonobject", "non-object"), ("invalid", "invalid JSON")):
        bridge.mode = mode
        with _client(bridge.port) as client, pytest.raises(bs.BlenderSocketError, match=message):
            client.send("ping")


def test_unreachable_bridge_raises() -> None:
    with pytest.raises(bs.BlenderSocketError, match="cannot connect"):
        _client(1).connect()


def test_response_size_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bs, "_MAX_LINE_BYTES", 16)
    client = _client(1)

    class _Chatty:
        def settimeout(self, _t: float) -> None:
            return None

        def recv(self, _n: int) -> bytes:
            return b"x" * 17

        def close(self) -> None:
            return None

    client._sock = _Chatty()  # type: ignore[assignment]
    with pytest.raises(bs.BlenderSocketError, match="size cap"):
        client._read_line(_deadline())
    client.close()


def test_close_without_socket_and_io_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(1)
    client.close()  # no socket: branch 82 -> 85

    class _BadSocket:
        def settimeout(self, _t: float) -> None:
            return None

        def recv(self, _n: int) -> bytes:
            raise OSError("boom")

        def sendall(self, _data: bytes) -> None:
            raise OSError("boom")

        def close(self) -> None:
            return None

    client._sock = _BadSocket()  # type: ignore[assignment]
    client._buffer = bytearray()
    with pytest.raises(bs.BlenderSocketError, match="I/O failed"):
        client._read_line(_deadline())
    with pytest.raises(bs.BlenderSocketError, match="I/O failed"):
        client.send("ping")
    client.close()


def test_read_line_size_cap_after_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bs, "_MAX_LINE_BYTES", 8)
    client = _client(1)
    client._sock = socket.socket()  # type: ignore[assignment]
    client._buffer = b"123456789\nrest"
    with pytest.raises(bs.BlenderSocketError, match="size cap"):
        client._read_line(_deadline())
    client.close()


def test_read_line_closed_connection() -> None:
    client = _client(1)

    class _Closed:
        def settimeout(self, _t: float) -> None:
            return None

        def recv(self, _n: int) -> bytes:
            return b""

        def close(self) -> None:
            return None

    client._sock = _Closed()  # type: ignore[assignment]
    with pytest.raises(bs.BlenderSocketError, match="closed the connection"):
        client._read_line(_deadline())
    client.close()


def test_normalized_host_can_be_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        bs.BlenderSocketClient(".")


def test_send_defensive_and_timeout_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    client = _client(1)
    with pytest.raises(bs.BlenderSocketError, match="not connected"):
        client._read_line(time.monotonic() + 1)
    monkeypatch.setattr(client, "connect", lambda: None)
    with pytest.raises(bs.BlenderSocketError, match="not connected"):
        client.send("ping")

    class _Quiet:
        def settimeout(self, _t: float) -> None:
            return None

        def recv(self, _n: int) -> bytes:
            return b""

        def sendall(self, _data: bytes) -> None:
            return None

        def close(self) -> None:
            return None

    client._sock = _Quiet()  # type: ignore[assignment]
    with pytest.raises(bs.BlenderSocketError, match="timed out"):
        client._read_line(time.monotonic() - 1)
    with pytest.raises(bs.BlenderSocketError, match="closed the connection"):
        client.send("ping")
    assert client._sock is None  # poisoned connection is closed on error
