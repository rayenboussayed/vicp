"""Live-Blender socket bridge (mcp-for-blender-style helper).

A thin, typed JSON-lines TCP client for talking to an *already running*
Blender instance that hosts an MCP bridge socket. This complements the headless
:mod:`vicp.core.engines.blender` renderer: use this module only when an
interactive Blender session is available on the host.

Protocol (one JSON object per line, UTF-8)::

    {"command": "list_objects", "params": {}} -> {"ok": true, "result": [...]}
    {"command": "execute_code", "params": {"code": "..."}} -> {"ok": true, ...}

Only loopback hosts are allowed by default; ``allow_remote=True`` opts in to
other hosts on a trusted network. Responses are capped to avoid unbounded
reads from a hostile or broken server.
"""

from __future__ import annotations

import json
import socket
from typing import Any

_MAX_LINE_BYTES = 8 * 1024 * 1024
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 9876


class BlenderSocketError(RuntimeError):
    """The bridge is unreachable, returned an error, or sent a malformed reply."""


def _check_host(host: str, *, allow_remote: bool) -> str:
    """Reject non-loopback hosts unless explicitly allowed."""
    if not host or not host.strip():
        raise ValueError("host must be non-empty")
    if host in ("localhost", "::1") or host.startswith("127."):
        return host
    if not allow_remote:
        raise ValueError("remote Blender host requires allow_remote=True")
    return host


class BlenderSocketClient:
    """Synchronous JSON-lines client for one live Blender bridge socket."""

    def __init__(
        self,
        host: str = _DEFAULT_HOST,
        port: int = _DEFAULT_PORT,
        *,
        timeout_s: float = 15.0,
        allow_remote: bool = False,
    ) -> None:
        if not 1 <= port <= 65535:
            raise ValueError("port must be in 1..65535")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.host = _check_host(host, allow_remote=allow_remote)
        self.port = port
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = None
        self._buffer = b""

    def __enter__(self) -> BlenderSocketClient:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def connect(self) -> None:
        if self._sock is not None:
            return
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            self._sock.settimeout(self.timeout_s)
        except OSError as exc:
            raise BlenderSocketError(f"cannot connect to Blender bridge at {self.host}:{self.port}") from exc

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        self._buffer = b""

    def _read_line(self) -> bytes:
        assert self._sock is not None
        while b"\n" not in self._buffer:
            if len(self._buffer) > _MAX_LINE_BYTES:
                raise BlenderSocketError("Blender bridge response exceeded size cap")
            try:
                chunk = self._sock.recv(65536)
            except OSError as exc:
                raise BlenderSocketError("Blender bridge I/O failed") from exc
            if not chunk:
                raise BlenderSocketError("Blender bridge closed the connection")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        if len(line) > _MAX_LINE_BYTES:
            raise BlenderSocketError("Blender bridge response exceeded size cap")
        return line

    def send(self, command: str, **params: Any) -> dict[str, Any]:
        """Send one command and return its ``result`` object.

        Raises :class:`BlenderSocketError` on transport failure, invalid JSON,
        or a bridge-level error (never returns the raw error text as data).
        """
        if not command or not command.strip():
            raise ValueError("command must be non-empty")
        self.connect()
        assert self._sock is not None
        payload = json.dumps({"command": command, "params": params}).encode("utf-8") + b"\n"
        try:
            self._sock.sendall(payload)
            line = self._read_line()
        except (TimeoutError, OSError) as exc:
            raise BlenderSocketError("Blender bridge I/O failed") from exc
        try:
            reply = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BlenderSocketError("Blender bridge returned invalid JSON") from exc
        if not isinstance(reply, dict):
            raise BlenderSocketError("Blender bridge returned a non-object response")
        if not reply.get("ok"):
            raise BlenderSocketError(f"Blender bridge error: {str(reply.get('error', 'unknown'))[:200]}")
        result = reply.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def list_objects(self) -> list[str]:
        result = self.send("list_objects")
        items = result.get("items", [])
        return [str(item) for item in items] if isinstance(items, list) else []

    def execute_code(self, code: str) -> dict[str, Any]:
        """Run Python inside the live Blender session (bridge-side execution)."""
        if not code or not code.strip():
            raise ValueError("code must be non-empty")
        return self.send("execute_code", code=code)

    def snapshot(self, path: str) -> dict[str, Any]:
        """Ask the bridge to render a still to ``path`` in the Blender session."""
        if not path or not path.strip():
            raise ValueError("path must be non-empty")
        return self.send("snapshot", path=path)


def bridge_available(host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT, *, timeout_s: float = 1.0) -> bool:
    """Probe a local Blender bridge without raising (for capability reporting)."""
    try:
        with BlenderSocketClient(host, port, timeout_s=timeout_s) as client:
            client.send("ping")
        return True
    except (BlenderSocketError, ValueError):
        return False
