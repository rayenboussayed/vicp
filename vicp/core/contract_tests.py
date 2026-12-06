"""Contract tests helper (OpenMontage): verify a tool satisfies BaseTool contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ContractResult:
    ok: bool
    checks: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def check_tool_contract(
    *,
    name: str,
    has_execute: bool,
    input_schema: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
    dependencies_ok: bool = True,
) -> ContractResult:
    res = ContractResult(ok=True)
    if not name:
        res.failures.append("missing name")
    if not has_execute:
        res.failures.append("missing execute")
    if input_schema is None:
        res.failures.append("missing input schema")
    if output_schema is None:
        res.failures.append("missing output schema")
    if not dependencies_ok:
        res.failures.append("dependencies not available")
    res.checks = ["name", "execute", "input_schema", "output_schema", "dependencies"]
    res.ok = not res.failures
    return res


def run_contracts(tools: list[dict[str, Any]]) -> list[ContractResult]:
    return [
        check_tool_contract(
            name=t.get("name", ""),
            has_execute=t.get("has_execute", False),
            input_schema=t.get("input_schema"),
            output_schema=t.get("output_schema"),
            dependencies_ok=t.get("dependencies_ok", True),
        )
        for t in tools
    ]
