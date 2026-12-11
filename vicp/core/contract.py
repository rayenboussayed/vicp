"""Machine-readable execution contract for the MCP tool surface.

Every MCP tool already carries a schema derived from its typed Python
signature; this module normalizes those specs into one stable JSON document
so an agent can plan calls (and check outputs) without reading the source.
Pure logic: the server supplies the specs, nothing here imports the SDK.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

CONTRACT_VERSION = "1.0"


def tool_entry(spec: Mapping[str, Any]) -> dict[str, Any]:
    """One normalized entry; accepts MCP specs in snake_case or camelCase."""
    return {
        "name": str(spec.get("name") or ""),
        "description": str(spec.get("description") or ""),
        "input_schema": spec.get("input_schema") or spec.get("inputSchema") or {},
        "output_schema": spec.get("output_schema") or spec.get("outputSchema"),
    }


def build_contract(specs: Sequence[Mapping[str, Any]], *, tool: str | None = None) -> dict[str, Any]:
    """The contract document (sorted by name), optionally filtered to one tool."""
    entries = sorted((tool_entry(spec) for spec in specs), key=lambda entry: entry["name"])
    if tool is not None:
        entries = [entry for entry in entries if entry["name"] == tool]
    return {"contract_version": CONTRACT_VERSION, "tool_count": len(entries), "tools": entries}
