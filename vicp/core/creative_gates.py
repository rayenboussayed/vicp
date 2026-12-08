"""Creative gates for board hold states (OpenMontage #41).

A :class:`CreativeGate` represents a point where a creative decision is held
waiting for a reply in chat.  Pure helpers mutate and return the gate so the
board can show *waiting* plus *why*, and chat can supply an answer.

No framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CreativeGate:
    """A gate that may be held waiting for a chat reply."""

    name: str
    waiting: bool
    reason: str
    answer: str | None


def hold(gate: CreativeGate, reason: str) -> CreativeGate:
    """Mark *gate* as waiting with *reason* and return it."""
    gate.waiting = True
    gate.reason = reason
    return gate


def answer(gate: CreativeGate, answer: str) -> CreativeGate:
    """Resolve *gate* with *answer* and return it."""
    gate.waiting = False
    gate.answer = answer
    return gate


def is_waiting(gate: CreativeGate) -> bool:
    """Return ``True`` when *gate* is currently waiting."""
    return bool(gate.waiting)


def pending_gates(gates: list[CreativeGate]) -> list[CreativeGate]:
    """Return the gates from *gates* that are still waiting."""
    return [gate for gate in gates if gate.waiting]


def to_dict(gate: CreativeGate) -> dict[str, object]:
    """Serialize *gate* to a plain dict."""
    return {
        "name": gate.name,
        "waiting": gate.waiting,
        "reason": gate.reason,
        "answer": gate.answer,
    }
