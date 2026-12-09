"""MCP client for plugin connectors (OpenFilm audit #31).

A plugin manifest declares connectors, but until now vicp was an MCP server only: nothing
consumed a connector to reach an external MCP server. :class:`McpConnector` closes that loop
over the ``mcp`` SDK's client transports (:func:`mcp.stdio_client` for a local subprocess and
:func:`mcp.client.streamable_http.streamable_http_client` for a remote endpoint) and
:class:`mcp.ClientSession`.

Nothing here runs at import time: no subprocess is spawned and no network call is made until
:meth:`McpConnector.connect` enters a transport context. Tests inject a fake session into
:attr:`McpConnector.session`, so the whole connector runs without a real server.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client._transport import TransportStreams
from mcp.client.streamable_http import streamable_http_client

DEFAULT_TIMEOUT_S = 30.0


@dataclass
class ConnectorConfig:
    """How to reach one MCP connector.

    Attributes:
        name: Connector name, used in error messages.
        transport: ``"stdio"`` (launch ``command``) or ``"http"`` (streamable HTTP at ``url``).
        command: Executable to launch for the stdio transport.
        args: Arguments for ``command``.
        url: Endpoint for the http transport.
        timeout_s: Seconds allowed for connecting, listing tools or one tool call.
    """

    name: str
    transport: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    url: str | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S


@dataclass
class ConnectorTool:
    """One tool an MCP connector advertises.

    Attributes:
        name: Tool name as the server exposes it.
        description: Human description, empty when the server gives none.
        input_schema: JSON schema of the tool's arguments.
    """

    name: str
    description: str
    input_schema: dict[str, Any]


class McpConnector:
    """One MCP client connection to the server behind a plugin connector.

    The transport and session are opened lazily by :meth:`connect` and held in an
    :class:`~contextlib.AsyncExitStack` until :meth:`close`. Setting :attr:`session`
    directly (a fake in tests, or an already-connected session) makes :meth:`connect`
    a no-op.
    """

    def __init__(self, config: ConnectorConfig) -> None:
        """Store ``config``; nothing is started."""
        self.config = config
        self.session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None

    def _transport(self) -> AbstractAsyncContextManager[TransportStreams]:
        """Return the transport context for the configured transport (nothing starts until entered).

        Raises:
            RuntimeError: when the transport is unknown or its command/url is missing.
        """
        name = self.config.name
        if self.config.transport == "http":
            if not self.config.url:
                raise RuntimeError(f"connector {name!r} has no url for the http transport")
            return streamable_http_client(self.config.url)
        if self.config.transport == "stdio":
            if not self.config.command:
                raise RuntimeError(f"connector {name!r} has no command for the stdio transport")
            return stdio_client(StdioServerParameters(command=self.config.command, args=list(self.config.args)))
        raise RuntimeError(
            f"connector {name!r} has unknown transport {self.config.transport!r}; expected 'stdio' or 'http'"
        )

    @asynccontextmanager
    async def _timeout(self, action: str) -> AsyncIterator[None]:
        """Bound one SDK await; a timeout becomes a RuntimeError that names the connector and action."""
        try:
            async with asyncio.timeout(self.config.timeout_s):
                yield
        except TimeoutError as exc:
            raise RuntimeError(
                f"connector {self.config.name!r} timed out after {self.config.timeout_s:g}s while {action}"
            ) from exc

    async def connect(self) -> None:
        """Open the transport and session and initialize the MCP handshake.

        Does nothing when a session is already set (injected or connected before).

        Raises:
            RuntimeError: on a missing command/url, an unknown transport, a failed handshake or a timeout.
        """
        if self.session is not None:
            return
        stack = AsyncExitStack()
        try:
            async with self._timeout("connecting"):
                read, write = await stack.enter_async_context(self._transport())
                self.session = await stack.enter_async_context(ClientSession(read, write))
                await self.session.initialize()
        except BaseException:
            self.session = None
            await stack.aclose()
            raise
        self._stack = stack

    def _require_session(self) -> ClientSession:
        """Return the live session or explain that the connector is not connected."""
        if self.session is None:
            raise RuntimeError(f"connector {self.config.name!r} is not connected; await connect() first")
        return self.session

    async def list_tools(self) -> list[ConnectorTool]:
        """Return the tools the connected server advertises.

        Raises:
            RuntimeError: when not connected, on a protocol error or on a timeout.
        """
        session = self._require_session()
        async with self._timeout("listing tools"):
            result = await session.list_tools()
        return [
            ConnectorTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.input_schema or {}),
            )
            for tool in result.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call tool ``name`` with ``arguments`` and return its result as a dict.

        Structured content is returned as-is; otherwise the text blocks are
        returned under ``"content"``.

        Raises:
            RuntimeError: when not connected, when the server reports the call as an error
                (for example an unknown tool), or on a timeout.
        """
        session = self._require_session()
        async with self._timeout(f"calling tool {name!r}"):
            result = await session.call_tool(name, arguments)
        if result.is_error:
            raise RuntimeError(f"connector {self.config.name!r} tool {name!r} failed: {_result_text(result)}")
        if result.structured_content is not None:
            return dict(result.structured_content)
        return {"content": _result_texts(result)}

    async def close(self) -> None:
        """Close the session and its transport; safe to call when not connected."""
        stack, self._stack = self._stack, None
        self.session = None
        if stack is not None:
            await stack.aclose()


def _result_texts(result: Any) -> list[str]:
    """Text blocks of a call result, in order."""
    return [text for block in result.content if isinstance(text := getattr(block, "text", None), str)]


def _result_text(result: Any) -> str:
    """All text blocks of a call result joined for one error message."""
    return " ".join(_result_texts(result))


def _field(descriptor: Any, name: str) -> Any:
    """Read ``name`` from a descriptor object or from its JSON mapping form."""
    if isinstance(descriptor, Mapping):
        return descriptor.get(name)
    return getattr(descriptor, name, None)


def _str_field(descriptor: Any, name: str) -> str:
    """Stripped string value of ``name``, or ``""`` when absent or not a string."""
    value = _field(descriptor, name)
    return value.strip() if isinstance(value, str) else ""


def _str_list_field(descriptor: Any, name: str) -> list[str]:
    """Non-empty stripped strings of a list field, or ``[]``."""
    value = _field(descriptor, name)
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def publish_connector_factory(descriptor: Any) -> McpConnector:
    """Build (without connecting) the MCP connector for a plugin connector descriptor.

    The pipeline publish stage owns a ``_CONNECTOR_SESSION_FACTORY`` seam in core, which
    must not import the server package; the server layer wires this function into it.
    """
    return McpConnector(config_from_descriptor(descriptor))


def config_from_descriptor(descriptor: Any) -> ConnectorConfig:
    """Map a plugin :class:`~vicp.core.plugin_runtime.ConnectorDescriptor` to a client config.

    ``descriptor`` may be the dataclass or its JSON mapping form. Documented defaults:

    - ``transport``: ``"http"`` when ``target`` is an ``http(s)://`` URL, else ``"stdio"``.
    - ``url``: ``target`` for the http transport, else ``None``.
    - ``command``: ``target`` for the stdio transport (what to launch), else ``None``;
      a mapping may carry an explicit ``command`` instead.
    - ``args``: ``[]`` - descriptor ``operations`` are MCP operations, not process arguments.
    - ``timeout_s``: :data:`DEFAULT_TIMEOUT_S`.

    Raises:
        ValueError: when the descriptor has no non-empty ``name``.
    """
    name = _str_field(descriptor, "name")
    if not name:
        raise ValueError("connector descriptor needs a non-empty name")
    target = _str_field(descriptor, "target")
    url = target if target.startswith(("http://", "https://")) else None
    command = None if url else (_str_field(descriptor, "command") or target or None)
    return ConnectorConfig(
        name=name,
        transport="http" if url else "stdio",
        command=command,
        args=_str_list_field(descriptor, "args"),
        url=url,
        timeout_s=DEFAULT_TIMEOUT_S,
    )
