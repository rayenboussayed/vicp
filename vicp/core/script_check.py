"""Script validation (OpenMontage script artifact).

Pure, framework-free helpers for validating a narration script expressed as a
list of lines. No external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["ScriptReport", "check_script", "hook_score", "reading_time"]

_CTA_KEYWORDS: frozenset[str] = frozenset(
    {
        "subscribe",
        "like",
        "comment",
        "follow",
        "share",
        "click",
        "visit",
        "learn",
        "sign",
        "join",
        "download",
        "try",
        "start",
        "watch",
        "read",
        "buy",
        "get",
    }
)

_MAX_LINE_WORDS = 40


@dataclass
class ScriptReport:
    """Validation report for a script.

    Attributes:
        lines: Original script lines.
        word_count: Total word count across all lines.
        reading_time_s: Estimated reading time in seconds.
        has_hook: Whether the first line works as a hook.
        issues: List of validation issue descriptions.
    """

    lines: list[str]
    word_count: int
    reading_time_s: float
    has_hook: bool
    issues: list[str] = field(default_factory=list)


def reading_time(lines: list[str], wpm: float = 150.0) -> float:
    """Estimate reading time in seconds for ``lines`` at ``wpm`` words per minute."""
    if wpm <= 0:
        return 0.0
    words = sum(len(line.split()) for line in lines)
    return words / wpm * 60.0


def hook_score(first_line: str) -> float:
    """Return a 0..1 score for a hook line.

    Shorter lines score higher; a trailing question mark or a digit adds a
    small bonus. Empty input scores 0.
    """
    words = first_line.split()
    if not words:
        return 0.0
    base = max(0.0, 1.0 - len(words) / 12.0)
    bonus = 0.0
    stripped = first_line.strip()
    if "?" in stripped:
        bonus += 0.15
    if any(ch.isdigit() for ch in stripped):
        bonus += 0.1
    return min(1.0, base + bonus)


def check_script(
    lines: list[str],
    *,
    wpm: float = 150.0,
    hook_max_words: int = 12,
) -> ScriptReport:
    """Validate a script and return a :class:`ScriptReport`.

    Checks performed:
        * total word count and reading time,
        * hook presence (first non-empty line has at most ``hook_max_words``),
        * empty lines,
        * lines longer than 40 words,
        * presence of at least one CTA keyword.
    """
    issues: list[str] = []
    word_count = sum(len(line.split()) for line in lines)
    rt = reading_time(lines, wpm)

    first_line = ""
    for line in lines:
        if line.strip():
            first_line = line.strip()
            break
    has_hook = bool(first_line) and len(first_line.split()) <= hook_max_words
    if not has_hook:
        issues.append("missing hook (first line too long or empty)")

    for idx, line in enumerate(lines):
        if not line.strip():
            issues.append(f"empty line at index {idx}")

    for idx, line in enumerate(lines):
        n = len(line.split())
        if n > _MAX_LINE_WORDS:
            issues.append(f"line {idx} too long ({n} words > {_MAX_LINE_WORDS})")

    joined = " ".join(lines).lower()
    tokens = set(joined.split())
    has_cta = any(kw in tokens for kw in _CTA_KEYWORDS) or any(
        kw in joined for kw in ("learn more", "sign up", "get started")
    )
    if not has_cta:
        issues.append("missing CTA keywords")

    return ScriptReport(
        lines=list(lines),
        word_count=word_count,
        reading_time_s=rt,
        has_hook=has_hook,
        issues=issues,
    )
