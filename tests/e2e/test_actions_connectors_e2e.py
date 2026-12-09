"""E2E: the actions framework and connector tools through the SDK's in-memory client.

Every call goes over a real MCP session (``Client(build_server(svc))``), so the
assertions check what a client actually receives, never just that a call did
not raise.

* ``actions_list`` / ``actions_invoke`` expose the process-local action
  registry: the built-in read-only actions, plus anything registered at runtime
  - the test registers a spend action through ``mcp_server.action_registry()``
  to prove confirmation is enforced before its handler runs.
* ``connector_call`` resolves a connector config, lists the connector's tools
  and calls one. With no connector configured nothing is started and the
  documented dry run comes back. A fake session injected through
  ``mcp_server._CONNECTOR_SESSION_FACTORY`` stands in for a real MCP server, so
  the whole connector path runs without a subprocess or a network call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from vicp import mcp_server
from vicp.core.actions import ActionDescriptor, ActionRegistry
from vicp.server.mcp_client import ConnectorConfig
from vicp.service import Service

pytestmark = pytest.mark.anyio


async def call(c: Client, name: str, /, **args: Any) -> Any:
    r = await c.call_tool(name, args)
    assert not r.is_error, r.content[0].text  # type: ignore[union-attr]
    return r.structured_content if r.structured_content is not None else r.content


async def call_error(c: Client, name: str, /, **args: Any) -> str:
    """Call a tool expected to fail, returning the error text the client sees."""
    r = await c.call_tool(name, args)
    assert r.is_error, r.structured_content
    return r.content[0].text  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


async def test_actions_list_returns_the_builtin_actions_with_effects(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        listing = await call(c, "actions_list")
        assert listing["count"] == len(listing["actions"])
        by_name = {action["name"]: action for action in listing["actions"]}
        assert {"list-pipelines", "list-projects"} <= set(by_name)
        for name in ("list-pipelines", "list-projects"):
            assert by_name[name]["effects"] == ["read"]
            assert by_name[name]["summary"]
            assert by_name[name]["input_schema"]["type"] == "object"

        # The effect filter keeps only actions that carry it.
        read_only = await call(c, "actions_list", effect="read")
        assert {"list-pipelines", "list-projects"} <= {action["name"] for action in read_only["actions"]}
        assert all("read" in action["effects"] for action in read_only["actions"])

        text = await call_error(c, "actions_list", effect="charge")
        assert "unknown effect" in text
        assert "read, send, spend, write" in text


async def test_actions_invoke_runs_a_read_only_action(svc: Service, tmp_path: Path) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        pipelines = await call(c, "actions_invoke", name="list-pipelines")
        assert pipelines["count"] == len(pipelines["pipelines"]) > 0
        analysis = next(item for item in pipelines["pipelines"] if item["name"] == "analysis")
        assert analysis["stages"][0] == "scenes"
        assert analysis["render_runtime"] in {"remotion", "hyperframes", "ffmpeg"}

        # An argument declared by the action's schema reaches its handler.
        projects = await call(c, "actions_invoke", name="list-projects", arguments={"root": str(tmp_path)})
        assert projects == {"root": str(tmp_path), "count": 0, "projects": []}


async def test_actions_invoke_unknown_action_is_a_tool_error(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        text = await call_error(c, "actions_invoke", name="no-such-action")
        assert "unknown action 'no-such-action'" in text
        assert "list-pipelines" in text  # the message lists what does exist


async def test_actions_invoke_spend_action_needs_confirmation(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    # The registry is process-local and shared, so the test works on a fresh
    # instance (restored by monkeypatch) instead of leaking a spend action.
    monkeypatch.setattr(mcp_server, "_ACTION_REGISTRY", ActionRegistry())
    seen: list[dict[str, Any]] = []

    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        seen.append(arguments)
        return {"generated": arguments["prompt"], "spent": True}

    mcp_server.action_registry().register(
        ActionDescriptor(
            name="e2e-generate-clip",
            summary="Spend probe registered by the e2e test.",
            input_schema={"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]},
            effects=frozenset({"spend"}),
            handler=handler,
        )
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        refused = await call_error(c, "actions_invoke", name="e2e-generate-clip", arguments={"prompt": "a fox"})
        assert "requires confirmation" in refused
        assert seen == []  # the handler never ran

        result = await call(
            c, "actions_invoke", name="e2e-generate-clip", arguments={"prompt": "a fox", "confirmed": True}
        )
        assert result == {"generated": "a fox", "spent": True}
        assert seen == [{"prompt": "a fox"}]  # confirmed is consumed, not forwarded


# ---------------------------------------------------------------------------
# Connectors
# ---------------------------------------------------------------------------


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
    """Minimal stand-in for mcp.ClientSession: async methods and recorded calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> FakeListResult:
        return FakeListResult(
            [FakeTool(name="echo", description="Echo the arguments", input_schema={"type": "object"})]
        )

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> FakeCallResult:
        self.calls.append((name, arguments or {}))
        return FakeCallResult(content=[FakeText("done")], structured_content={"echo": arguments})


async def test_connector_call_without_a_connector_is_a_dry_run(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        dry = await call(c, "connector_call", connector="e2e-missing", tool="echo", arguments={"x": 1})
        assert dry["dry_run"] is True
        assert dry["connector"] == "e2e-missing"
        assert dry["tool"] == "echo"
        assert dry["arguments"] == {"x": 1}
        assert "no connector named 'e2e-missing' is configured" in dry["reason"]
        assert "e2e-missing" not in dry["available_connectors"]
        assert dry["how_to_configure"]  # the dry run says how to configure one


async def test_connector_call_lists_tools_and_returns_a_call_result(
    svc: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeSession()
    configs: list[ConnectorConfig] = []

    def factory(config: ConnectorConfig) -> FakeSession:
        configs.append(config)
        return fake

    monkeypatch.setattr(mcp_server, "_CONNECTOR_SESSION_FACTORY", factory)
    # A ConnectorConfig JSON object is accepted in place of a declared connector.
    connector = '{"name": "e2e", "transport": "stdio", "command": "fake-server"}'
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        result = await call(c, "connector_call", connector=connector, tool="echo", arguments={"x": 1})
        assert result == {"echo": {"x": 1}}
        assert fake.calls == [("echo", {"x": 1})]
        assert len(configs) == 1
        assert (configs[0].name, configs[0].transport, configs[0].command) == ("e2e", "stdio", "fake-server")

        # The connector's tool list is checked before the call reaches the session.
        text = await call_error(c, "connector_call", connector=connector, tool="nope")
        assert "unknown tool 'nope'" in text
        assert "echo" in text
        assert fake.calls == [("echo", {"x": 1})]  # nothing else was called
