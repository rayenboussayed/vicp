"""The machine-readable MCP tool contract."""

from __future__ import annotations

from vicp.core.contract import CONTRACT_VERSION, build_contract, tool_entry


def test_tool_entry_normalizes_both_casings() -> None:
    snake = tool_entry(
        {"name": "cut", "description": "Cut.", "input_schema": {"type": "object"}, "output_schema": {"type": "object"}}
    )
    camel = tool_entry(
        {"name": "cut", "description": "Cut.", "inputSchema": {"type": "object"}, "outputSchema": {"type": "object"}}
    )
    assert snake == camel
    assert snake == {
        "name": "cut",
        "description": "Cut.",
        "input_schema": {"type": "object"},
        "output_schema": {"type": "object"},
    }


def test_tool_entry_defaults() -> None:
    assert tool_entry({}) == {"name": "", "description": "", "input_schema": {}, "output_schema": None}


def test_build_contract_sorts_filters_and_counts() -> None:
    specs = [{"name": "z"}, {"name": "a", "description": "A"}]
    full = build_contract(specs)
    assert full["contract_version"] == CONTRACT_VERSION
    assert full["tool_count"] == 2 and [entry["name"] for entry in full["tools"]] == ["a", "z"]
    only = build_contract(specs, tool="z")
    assert only["tool_count"] == 1 and only["tools"][0]["name"] == "z"
    assert build_contract(specs, tool="missing") == {"contract_version": CONTRACT_VERSION, "tool_count": 0, "tools": []}
