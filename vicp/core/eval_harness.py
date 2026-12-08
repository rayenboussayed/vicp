"""Eval harness (OpenMontage #75): golden replay with tolerance-based comparison.

An eval case pairs an input with the output a known-good run produced (the
golden). Replaying the input through the current implementation and diffing
the result against the golden turns a silent regression into a named,
tolerated-or-not difference.

Pure Python: no framework dependencies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# A replayed operation: takes a case input and returns the observed output.
EvalFn = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class EvalCase:
    """One golden replay: the input to run and the output it must reproduce."""

    name: str
    input_data: dict[str, Any]
    expected: dict[str, Any]
    tolerance: float = 0.0


@dataclass
class EvalResult:
    """Outcome of one case: pass/fail, the observed output and the field-level diff."""

    case_name: str
    passed: bool
    actual: dict[str, Any]
    diff: list[str]
    message: str


def _is_number(value: Any) -> bool:
    # bool subclasses int: True must be compared exactly, never by tolerance.
    return isinstance(value, int | float) and not isinstance(value, bool)


def compare(actual: dict[str, Any], expected: dict[str, Any], tolerance: float = 0.0) -> tuple[bool, list[str]]:
    """Compare two result dicts; numeric values match within ``tolerance``.

    Non-numeric values (booleans included) must be equal, and the key sets must
    match exactly: a missing or an unexpected field is a difference.
    """
    diff: list[str] = []
    for key in sorted(expected):
        want = expected[key]
        if key not in actual:
            diff.append(f"{key}: missing (expected {want!r})")
            continue
        got = actual[key]
        if _is_number(got) and _is_number(want):
            if abs(got - want) > tolerance:
                diff.append(f"{key}: {got!r} != {want!r} (tolerance {tolerance})")
        elif got != want:
            diff.append(f"{key}: {got!r} != {want!r}")
    for key in sorted(actual):
        if key not in expected:
            diff.append(f"{key}: unexpected {actual[key]!r}")
    return (not diff, diff)


def run_case(case: EvalCase, fn: EvalFn) -> EvalResult:
    """Replay one case through ``fn`` and compare its output to the golden.

    A case that raises is reported as failed instead of aborting the suite.
    """
    try:
        actual = fn(case.input_data)
    except Exception as exc:  # a broken case is a failed eval, not a crashed harness
        detail = f"raised {type(exc).__name__}: {exc}"
        return EvalResult(case_name=case.name, passed=False, actual={}, diff=[detail], message=detail)
    passed, diff = compare(actual, case.expected, case.tolerance)
    message = "ok" if passed else f"{len(diff)} difference(s)"
    return EvalResult(case_name=case.name, passed=passed, actual=actual, diff=diff, message=message)


def run_suite(cases: list[EvalCase], fn: EvalFn) -> list[EvalResult]:
    """Run every case, in order, against the same replayed operation."""
    return [run_case(case, fn) for case in cases]


def summarize(results: list[EvalResult]) -> dict[str, int | float]:
    """Aggregate results into ``{total, passed, failed, pass_rate}``."""
    total = len(results)
    passed = sum(result.passed for result in results)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0.0,
    }
