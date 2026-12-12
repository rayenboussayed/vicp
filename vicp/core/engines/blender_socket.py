"""Live-Blender socket bridge (mcp-for-blender-style helper).

A thin, typed JSON-lines TCP client for talking to an *already running*
Blender instance that hosts an MCP bridge socket. This complements the headless
:mod:`vicp.core.engines.blender` renderer: use this module only when an
interactive Blender session is available on the host.

Protocol (one JSON object per line, UTF-8)::

    {"command": "list_objects", "params": {}} -> {"ok": true, "result": [...]}
    {"command": "execute_code", "params": {"code": "..."}} -> {"ok": true, ...}

Security notes:

* Only loopback hosts are allowed by default. Loopback means ``localhost`` or
  an IP literal whose address is a loopback address - a name such as
  ``127.attacker.com`` is *not* loopback even though it starts with ``127.``.
  ``allow_remote=True`` opts in to other hosts on a trusted network.
* ``execute_code`` runs arbitrary Python in the Blender process with its full
  privileges; it is gated by the runtime ``eval_enabled`` setting at the
  Service/MCP layer.
* Responses are capped and reads run under a single overall deadline, so a
  slow or hostile server cannot pin a worker thread or exhaust memory.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import socket
import time
from typing import Any

_MAX_LINE_BYTES = 8 * 1024 * 1024
_MAX_HOST_CHARS = 253
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 9876


class BlenderSocketError(RuntimeError):
    """The bridge is unreachable, returned an error, or sent a malformed reply."""


def _normalize_host(host: str) -> str:
    """Trim, lowercase, drop IPv6 brackets and a trailing root dot."""
    normalized = host.strip().lower()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    return normalized.rstrip(".")


def _is_loopback(host: str) -> bool:
    """True only for ``localhost`` or a loopback IP literal (never a DNS name)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_host(host: str, *, allow_remote: bool) -> str:
    """Validate and normalize ``host``; raises ValueError with a safe message."""
    if not host or not host.strip():
        raise ValueError("host must be non-empty")
    if len(host) > _MAX_HOST_CHARS:
        raise ValueError(f"host must be at most {_MAX_HOST_CHARS} characters")
    normalized = _normalize_host(host)
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in normalized):
        raise ValueError("host contains control characters")
    if not normalized:
        raise ValueError("host must be non-empty")
    if _is_loopback(normalized):
        return normalized
    if not allow_remote:
        raise ValueError("remote Blender host requires allow_remote=True")
    return normalized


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
        self._buffer = bytearray()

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
            # Never keep a half-configured socket around (a later connect()
            # would return early on it).
            self.close()
            raise BlenderSocketError(f"cannot connect to Blender bridge at {self.host!r}:{self.port}") from exc

    def close(self) -> None:
        sock, self._sock = self._sock, None
        self._buffer.clear()
        if sock is not None:
            # Closing is best-effort; never mask the caller's exception.
            with contextlib.suppress(OSError):
                sock.close()

    def _read_line(self, deadline: float) -> bytes:
        if self._sock is None:
            raise BlenderSocketError("Blender bridge is not connected")
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BlenderSocketError("Blender bridge timed out")
            try:
                self._sock.settimeout(remaining)
                chunk = self._sock.recv(65536)
            except OSError as exc:
                raise BlenderSocketError("Blender bridge I/O failed") from exc
            if not chunk:
                raise BlenderSocketError("Blender bridge closed the connection")
            if len(self._buffer) + len(chunk) > _MAX_LINE_BYTES:
                raise BlenderSocketError("Blender bridge response exceeded size cap")
            self._buffer.extend(chunk)
        line, _, rest = bytes(self._buffer).partition(b"\n")
        self._buffer = bytearray(rest)
        if len(line) > _MAX_LINE_BYTES:
            raise BlenderSocketError("Blender bridge response exceeded size cap")
        return line

    def send(self, command: str, **params: Any) -> dict[str, Any]:
        """Send one command and return its ``result`` object.

        Raises :class:`BlenderSocketError` on transport failure, invalid JSON,
        or a bridge-level error (never returns the raw error text as data).
        The connection is closed on any failure: a JSON-lines stream without
        request ids cannot safely resynchronize after a partial reply.
        """
        if not command or not command.strip():
            raise ValueError("command must be non-empty")
        # Serialize before connecting so a bad param never leaks a socket.
        payload = json.dumps({"command": command, "params": params}).encode("utf-8") + b"\n"
        self.connect()
        if self._sock is None:  # defensive: connect() either sets it or raises
            raise BlenderSocketError("Blender bridge is not connected")
        deadline = time.monotonic() + self.timeout_s
        try:
            self._sock.sendall(payload)
            line = self._read_line(deadline)
        except (TimeoutError, OSError) as exc:
            self.close()
            raise BlenderSocketError("Blender bridge I/O failed") from exc
        except BlenderSocketError:
            self.close()
            raise
        try:
            reply = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            self.close()
            raise BlenderSocketError("Blender bridge returned invalid JSON") from exc
        if not isinstance(reply, dict):
            raise BlenderSocketError("Blender bridge returned a non-object response")
        if reply.get("ok") is not True:
            raise BlenderSocketError(f"Blender bridge error: {_safe_text(reply.get('error', 'unknown'))}")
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


def _safe_text(value: object, limit: int = 200) -> str:
    """Bridge-supplied error text, stripped of control characters and capped."""
    text = "".join(char for char in str(value) if char.isprintable())
    return text[:limit]


def bridge_available(host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT, *, timeout_s: float = 1.0) -> bool:
    """Probe a local Blender bridge without raising (for capability reporting).

    Invalid hosts/ports report False rather than raising, so a probe never
    crashes a capability scan.
    """
    try:
        with BlenderSocketClient(host, port, timeout_s=timeout_s) as client:
            client.send("ping")
        return True
    except (BlenderSocketError, ValueError):
        return False
