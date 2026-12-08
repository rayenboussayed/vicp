"""QA integration (OpenMontage #74): real-tool QA checks.

Small, dependency-free helpers for aggregating the results of individual
quality-assurance checks into a single :class:`QAReport`, plus a handful of
checks that probe the local toolchain (``ffprobe``, ``ffmpeg`` and the
running Python interpreter).

Pure stdlib only.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class QACheck:
    """A single quality-assurance check result.

    Attributes:
        name: Short, stable identifier for the check.
        passed: ``True`` when the check succeeded.
        message: Human-readable description of the outcome.
        severity: One of ``"info"``, ``"warning"`` or ``"error"``.
    """

    name: str
    passed: bool
    message: str
    severity: str = "info"


@dataclass
class QAReport:
    """Aggregated result of running a collection of :class:`QACheck` items.

    Attributes:
        checks: The individual check results that were aggregated.
        passed: ``True`` when no check with ``severity == "error"`` failed.
        errors: Messages of failed checks with ``severity == "error"``.
        warnings: Messages of failed checks with ``severity == "warning"``.
    """

    checks: list[QACheck] = field(default_factory=list)
    passed: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def run_checks(checks: list[QACheck]) -> QAReport:
    """Aggregate ``checks`` into a single :class:`QAReport`.

    Failed checks are bucketed into ``errors`` / ``warnings`` according to
    their severity. The report is considered passed when no error-severity
    check failed.

    Args:
        checks: The checks to aggregate (in input order).

    Returns:
        A populated :class:`QAReport`.
    """
    errors: list[str] = [c.message for c in checks if not c.passed and c.severity == "error"]
    warnings: list[str] = [c.message for c in checks if not c.passed and c.severity == "warning"]
    return QAReport(
        checks=list(checks),
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )


def check_ffprobe_available() -> QACheck:
    """Check whether ``ffprobe`` is available on ``PATH``."""
    found = shutil.which("ffprobe") is not None
    return QACheck(
        name="ffprobe_available",
        passed=found,
        message="ffprobe found on PATH" if found else "ffprobe not found on PATH",
        severity="error",
    )


def check_ffmpeg_available() -> QACheck:
    """Check whether ``ffmpeg`` is available on ``PATH``."""
    found = shutil.which("ffmpeg") is not None
    return QACheck(
        name="ffmpeg_available",
        passed=found,
        message="ffmpeg found on PATH" if found else "ffmpeg not found on PATH",
        severity="error",
    )


def check_python_version(min_major: int = 3, min_minor: int = 10) -> QACheck:
    """Check that the running interpreter meets a minimum version.

    Args:
        min_major: Minimum required major version.
        min_minor: Minimum required minor version.

    Returns:
        A :class:`QACheck` describing the outcome.
    """
    info = sys.version_info
    passed = info.major > min_major or (info.major == min_major and info.minor >= min_minor)
    message = (
        f"Python {info.major}.{info.minor}.{info.micro} meets minimum {min_major}.{min_minor}"
        if passed
        else f"Python {info.major}.{info.minor}.{info.micro} is below minimum {min_major}.{min_minor}"
    )
    return QACheck(
        name="python_version",
        passed=passed,
        message=message,
        severity="error",
    )


def to_dict(report: QAReport) -> dict[str, Any]:
    """Serialise a :class:`QAReport` to a plain dictionary.

    Args:
        report: The report to serialise.

    Returns:
        A dictionary with ``checks``, ``passed``, ``errors`` and ``warnings`` keys.
    """
    return asdict(report)
