"""Cost tracker lifecycle: estimate → reserve → reconcile (OpenMontage).

Adds approval threshold, modes, a reserve holdback, paid-tool approval and a
persisted cost log.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from vicp.core.budget import Budget, BudgetMode
from vicp.core.per_action_approval import ApprovalThreshold, decide


@dataclass
class CostEntry:
    action: str
    estimated: float
    reserved: float
    actual: float | None = None
    approved: bool = True
    timestamp: float = field(default_factory=time.time)


class ToolStatus(StrEnum):
    """Approval state of a paid tool."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


@dataclass
class ToolRequest:
    """Approval record for one paid tool."""

    tool: str
    cost_usd: float
    status: ToolStatus = ToolStatus.PENDING
    reason: str = ""
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolRequest:
        """Rebuild a record from its persisted form."""
        return cls(
            tool=str(data.get("tool", "")),
            cost_usd=float(data.get("cost_usd", 0.0)),
            status=ToolStatus(str(data.get("status", ToolStatus.PENDING.value))),
            reason=str(data.get("reason", "")),
            timestamp=float(data.get("timestamp", 0.0)),
        )


class CostTracker:
    def __init__(
        self,
        cap_usd: float = 10.0,
        mode: BudgetMode = BudgetMode.WARN,
        approval_threshold: float = 0.50,
        log_path: str | Path | None = None,
        reserve_ratio: float = 0.10,
    ) -> None:
        if not 0.0 <= reserve_ratio <= 1.0:
            raise ValueError("reserve_ratio must be between 0 and 1")
        self.budget = Budget(cap_usd=cap_usd, mode=mode)
        self.approval_threshold = approval_threshold
        self.reserve_ratio = float(reserve_ratio)
        self.log_path = Path(log_path) if log_path else None
        self.entries: list[CostEntry] = []
        self._tools: dict[str, ToolRequest] = {}

    def estimate(self, action: str, amount: float) -> CostEntry:
        est = self.budget.estimate(amount)
        entry = CostEntry(action=action, estimated=est, reserved=0.0)
        self.entries.append(entry)
        return entry

    def needs_approval(self, amount: float) -> bool:
        return amount >= self.approval_threshold

    def reserve_holdback_usd(self) -> float:
        """Part of the cap kept unavailable for new reserves."""
        return round(self.budget.cap_usd * self.reserve_ratio, 4)

    def effective_budget_usd(self) -> float:
        """The cap a reserve may use, i.e. the cap minus the holdback."""
        return round(self.budget.cap_usd * (1.0 - self.reserve_ratio), 4)

    def available_usd(self) -> float:
        """Budget still free for a new reserve after the holdback and commitments."""
        free = self.effective_budget_usd() - self.budget.spent_usd - self.budget.reserved_usd
        return round(max(0.0, free), 4)

    def reserve(self, entry: CostEntry, amount: float) -> bool:
        """Reserve ``amount`` for ``entry``; the holdback is never consumed."""
        ok = amount <= self.available_usd() and self.budget.reserve(amount)
        if ok:
            entry.reserved = amount
        return ok

    def reconcile(self, entry: CostEntry | float, actual: float) -> None:
        """Release the unused reserve and record what was actually spent.

        Accepts either a :class:`CostEntry` (its reserve is released and its
        ``actual`` filled in) or a bare reserved amount.
        """
        if isinstance(entry, CostEntry):
            self.budget.reconcile(entry.reserved, actual)
            entry.actual = actual
            return
        self.budget.reconcile(float(entry), actual)

    def request_tool(self, tool: str, cost_usd: float, approved: bool | None = None) -> ToolRequest:
        """Ask whether a paid tool may run and return its approval record.

        A tool seen before keeps its recorded decision (an approved tool is
        reused without asking again). A new tool costing more than the
        single-action threshold stays ``pending`` until ``approved`` is
        passed; a cheap one is approved straight away.
        """
        cost = round(float(cost_usd), 4)
        known = self._tools.get(tool)
        if known is not None:
            if approved is True:
                known.status = ToolStatus.APPROVED
                known.reason = "approved"
            elif approved is False:
                known.status = ToolStatus.DENIED
                known.reason = "denied"
            known.cost_usd = cost
            self.persist()
            return replace(known)

        threshold = ApprovalThreshold(threshold_usd=self.approval_threshold, require_approval_above=True)
        allowed, reason = decide(cost, threshold, approved=approved is True)
        if allowed:
            status = ToolStatus.APPROVED
        elif approved is False:
            status, reason = ToolStatus.DENIED, "denied"
        else:
            status = ToolStatus.PENDING
        request = ToolRequest(tool=tool, cost_usd=cost, status=status, reason=reason)
        self._tools[tool] = request
        self.persist()
        return replace(request)

    def tools(self) -> dict[str, ToolRequest]:
        """Tool approval records known to this tracker, keyed by tool name."""
        return dict(self._tools)

    def persist(self) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entries": [e.__dict__ for e in self.entries],
            "tools": {name: asdict(req) for name, req in self._tools.items()},
        }
        self.log_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    def load(self) -> None:
        """Restore entries and tool approvals written by :meth:`persist`."""
        if self.log_path is None or not self.log_path.exists():
            return
        try:
            raw: object = json.loads(self.log_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(raw, list):
            self.entries = [CostEntry(**item) for item in raw if isinstance(item, dict)]
            return
        if not isinstance(raw, dict):
            return
        entries = raw.get("entries", [])
        if isinstance(entries, list):
            self.entries = [CostEntry(**item) for item in entries if isinstance(item, dict)]
        tools = raw.get("tools", {})
        if isinstance(tools, dict):
            self._tools = {
                str(name): ToolRequest.from_dict(item) for name, item in tools.items() if isinstance(item, dict)
            }

    def total_spent(self) -> float:
        return self.budget.spent_usd

    def over_cap(self) -> bool:
        return self.budget.over_cap()
