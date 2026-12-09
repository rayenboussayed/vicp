"""The Makefile is a thin, documented wrapper and `make help` stays complete."""

from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAKEFILE = ROOT / "Makefile"

# A recipe part may open with shell syntax before the command itself.
SHELL_WORDS = {"set", "cd", "echo", "if", "then", "else", "elif", "fi", "for", "do", "done", "exit", "true", "command"}
# Binaries documented outside pyproject.toml: README.md / AGENTS.md (python, pip, docker) and the Makefile itself.
DOCUMENTED_BINARIES = {"make", "python", "pip", "docker"}


def _lines() -> list[str]:
    return MAKEFILE.read_text(encoding="utf-8").splitlines()


def _targets(lines: list[str]) -> set[str]:
    targets: set[str] = set()
    for line in lines:
        if line.startswith(("\t", "#")):
            continue
        if re.match(r"^[A-Za-z0-9_-]+\s*[:+?]?=", line):  # variable assignment, not a rule
            continue
        match = re.match(r"^([A-Za-z0-9_-]+):(?!=)", line)
        if match:
            targets.add(match.group(1))
    return targets


def _phony(lines: list[str]) -> set[str]:
    phony: set[str] = set()
    for line in lines:
        match = re.match(r"^\.PHONY:\s*(.+)$", line)
        if match:
            phony.update(match.group(1).split())
    return phony


def _help_listing(lines: list[str]) -> set[str]:
    listed: set[str] = set()
    in_help = False
    for line in lines:
        if not line.startswith("\t"):
            in_help = line.strip() == "help:"
            continue
        if not in_help:
            continue
        match = re.match(r'^@echo "  ([A-Za-z0-9_-]+)\s', line.lstrip("\t"))
        if match:
            listed.add(match.group(1))
    return listed


def _recipe_parts(lines: list[str]) -> list[str]:
    parts: list[str] = []
    for line in lines:
        if not line.startswith("\t"):
            continue
        recipe = line.strip().lstrip("@-+")
        parts.extend(part.strip() for part in re.split(r"&&|\|\||;", recipe) if part.strip())
    return parts


def _invocations(lines: list[str]) -> set[tuple[str, str]]:
    """Every command a recipe runs as (kind, name): binary, python module, or script path."""
    invocations: set[tuple[str, str]] = set()
    for part in _recipe_parts(lines):
        words = shlex.split(part)
        if words and words[0] == "echo":  # message text, not a command
            continue
        while words and words[0] in SHELL_WORDS:
            words.pop(0)
        if not words or words[0].startswith("-"):
            continue
        if words[0] in {"python", "python3"} and len(words) > 2 and words[1] == "-m":
            invocations.add(("module", words[2]))
        elif words[0] in {"python", "python3"} and len(words) > 1 and words[1].startswith("scripts/"):
            invocations.add(("script", words[1]))
        else:
            invocations.add(("binary", words[0]))
    return invocations


def _documented() -> tuple[set[str], set[str]]:
    """Commands the project documents: entry points, dev tools, and python -m modules in README/AGENTS."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    binaries = set(DOCUMENTED_BINARIES) | set(project["scripts"])
    binaries |= {re.split(r"[<>=!~\[; ]", dep, maxsplit=1)[0] for dep in project["optional-dependencies"]["dev"]}
    binaries.add("lint-imports")  # the console script import-linter installs
    prose = "\n".join((ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "AGENTS.md"))
    return binaries, set(re.findall(r"python -m ([\w.]+)", prose))


def test_every_target_is_phony() -> None:
    lines = _lines()
    targets = _targets(lines)
    assert targets, "the Makefile declares no targets"
    assert targets == _phony(lines), f"not .PHONY: {sorted(targets - _phony(lines))}"


def test_help_lists_every_target() -> None:
    lines = _lines()
    targets = _targets(lines)
    listed = _help_listing(lines)
    missing, unknown = sorted(targets - listed), sorted(listed - targets)
    assert targets == listed, f"missing from help: {missing}, unknown in help: {unknown}"


def test_help_is_the_default_target() -> None:
    assert ".DEFAULT_GOAL := help" in _lines()


def test_recipe_commands_are_documented() -> None:
    binaries, modules = _documented()
    for kind, name in _invocations(_lines()):
        if kind == "binary":
            assert name in binaries, f"Makefile runs {name!r}, which pyproject.toml/README do not document"
        elif kind == "module":
            assert name in modules, f"Makefile runs 'python -m {name}', which README/AGENTS do not document"
        else:
            assert (ROOT / name).is_file(), f"Makefile runs {name!r}, which does not exist"


def test_imports_target_has_import_linter() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(dep.startswith("import-linter") for dep in pyproject["project"]["optional-dependencies"]["dev"])
    assert "importlinter" in pyproject["tool"]
