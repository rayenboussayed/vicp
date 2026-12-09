"""MCP connector client: fake-session lifecycle, timeouts, error mapping, descriptor config and SDK names."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mcp.client.stdio
import mcp.client.streamable_http
import pytest

from vicp.core.plugin_runtime import ConnectorDescriptor
from vicp.server import mcp_client
from vicp.server.mcp_client import (
    DEFAULT_TIMEOUT_S,
    ConnectorConfig,
    ConnectorTool,
    McpConnector,
    config_from_descriptor,
)

pytestmark = pytest.mark.anyio


@dataclass
class FakeTool:
    """The mcp Tool fields the connector reads."""

    name: str
    description: str | None
    input_schema: dict[str, Any]


@dataclass
class FakeText:
    """A text content block."""

    text: str


@dataclass
class FakeListResult:
    """The mcp ListToolsResult field the connector reads."""

    tools: list[FakeTool]


@dataclass
class FakeCallResult:
    """The mcp CallToolResult fields the connector reads."""

    content: list[FakeText] = field(default_factory=list)
    structured_content: dict[str, Any] | None = None
    is_error: bool = False


class FakeSession:
    """Minimal stand-in for mcp.ClientSession: async methods, recorded calls, optional delay."""

    def __init__(self, *, delay: float = 0.0) -> None:
        self.delay = delay
        self.initialized = False
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def initialize(self) -> None:
        self.initialized = True

    async def list_tools(self) -> FakeListResult:
        await asyncio.sleep(self.delay)
        return FakeListResult(
            [
                FakeTool(name="echo", description="Echo the arguments", input_schema={"type": "object"}),
                FakeTool(name="noop", description=None, input_schema={}),
            ]
        )

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> FakeCallResult:
        await asyncio.sleep(self.delay)
        self.calls.append((name, arguments or {}))
        if name == "echo":
            return FakeCallResult(content=[FakeText("done")], structured_content={"echo": arguments})
        if name == "blob":
            return FakeCallResult(content=[FakeText("raw"), FakeText("text")])
        return FakeCallResult(content=[FakeText(f"unknown tool: {name}")], is_error=True)


def make_connector(fake: FakeSession, timeout_s: float = 1.0) -> McpConnector:
    """A connector with ``fake`` injected as its session, as tests do instead of a real server."""
    connector = McpConnector(
        ConnectorConfig(name="test", transport="stdio", command="fake-server", args=[], url=None, timeout_s=timeout_s)
    )
    connector.session = fake  # a fake stands in for the SDK session
    return connector


async def test_connect_keeps_an_injected_session() -> None:
    fake = FakeSession()
    connector = make_connector(fake)
    await connector.connect()
    assert connector.session is fake
    await connector.connect()  # idempotent
    assert connector.session is fake


async def test_list_tools_maps_sdk_tools() -> None:
    connector = make_connector(FakeSession())
    assert await connector.list_tools() == [
        ConnectorTool(name="echo", description="Echo the arguments", input_schema={"type": "object"}),
        ConnectorTool(name="noop", description="", input_schema={}),
    ]


async def test_call_tool_returns_structured_content() -> None:
    fake = FakeSession()
    connector = make_connector(fake)
    assert await connector.call_tool("echo", {"x": 1}) == {"echo": {"x": 1}}
    assert fake.calls == [("echo", {"x": 1})]


async def test_call_tool_without_structured_content_returns_text() -> None:
    connector = make_connector(FakeSession())
    assert await connector.call_tool("blob", {}) == {"content": ["raw", "text"]}


async def test_unknown_tool_raises_runtime_error() -> None:
    connector = make_connector(FakeSession())
    with pytest.raises(RuntimeError, match="unknown tool: nope"):
        await connector.call_tool("nope", {})


async def test_timeout_raises_runtime_error() -> None:
    connector = make_connector(FakeSession(delay=0.05), timeout_s=0.01)
    with pytest.raises(RuntimeError, match=r"timed out after 0\.01s while listing tools"):
        await connector.list_tools()


async def test_close_clears_the_session() -> None:
    connector = make_connector(FakeSession())
    await connector.close()
    assert connector.session is None


async def test_not_connected_raises() -> None:
    connector = McpConnector(ConnectorConfig(name="test", transport="stdio", timeout_s=1.0))
    with pytest.raises(RuntimeError, match="not connected"):
        await connector.list_tools()


async def test_connect_requires_command_for_stdio() -> None:
    connector = McpConnector(ConnectorConfig(name="test", transport="stdio", timeout_s=1.0))
    with pytest.raises(RuntimeError, match="no command"):
        await connector.connect()


async def test_connect_requires_url_for_http() -> None:
    connector = McpConnector(ConnectorConfig(name="test", transport="http", timeout_s=1.0))
    with pytest.raises(RuntimeError, match="no url"):
        await connector.connect()


async def test_connect_rejects_unknown_transport() -> None:
    connector = McpConnector(ConnectorConfig(name="test", transport="carrier-pigeon", timeout_s=1.0))
    with pytest.raises(RuntimeError, match="unknown transport"):
        await connector.connect()


def test_config_from_descriptor_http() -> None:
    descriptor = ConnectorDescriptor(
        name="github", plugin="p", target="https://api.github.com/mcp", operations=["read", "write"]
    )
    config = config_from_descriptor(descriptor)
    assert config == ConnectorConfig(
        name="github",
        transport="http",
        command=None,
        args=[],
        url="https://api.github.com/mcp",
        timeout_s=DEFAULT_TIMEOUT_S,
    )


def test_config_from_descriptor_stdio_defaults() -> None:
    config = config_from_descriptor(ConnectorDescriptor(name="local", plugin="p"))
    assert config.transport == "stdio"
    assert config.command is None
    assert config.url is None
    assert config.args == []
    assert config.timeout_s == DEFAULT_TIMEOUT_S


def test_config_from_descriptor_mapping() -> None:
    config = config_from_descriptor({"name": "local", "target": "npx", "args": ["-y", "server", ""]})
    assert config.transport == "stdio"
    assert config.command == "npx"
    assert config.args == ["-y", "server"]


def test_config_from_descriptor_requires_name() -> None:
    with pytest.raises(ValueError, match="non-empty name"):
        config_from_descriptor(ConnectorDescriptor(name="", plugin="p"))


def test_installed_sdk_exposes_the_transport_factories() -> None:
    """Fail loudly if the mcp SDK renames what the connector imports."""
    stdio_source = Path(mcp.client.stdio.__file__).read_text(encoding="utf-8")
    http_source = Path(mcp.client.streamable_http.__file__).read_text(encoding="utf-8")
    assert "async def stdio_client(" in stdio_source
    assert "async def streamable_http_client(" in http_source
    assert mcp_client.stdio_client is mcp.client.stdio.stdio_client
    assert mcp_client.streamable_http_client is mcp.client.streamable_http.streamable_http_client
