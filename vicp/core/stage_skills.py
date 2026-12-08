"""Stage director skills (OpenMontage #17): Markdown-based per-stage instruction files.

A :class:`StageSkill` captures the instructions, tools and success criteria for
a single pipeline stage, serialised as a small Markdown document.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["StageSkill", "load_skills", "parse_skill", "render_skill", "validate_skill"]


@dataclass
class StageSkill:
    """Instruction bundle for one pipeline stage.

    Attributes:
        stage: Stable machine identifier for the stage (e.g. ``"research"``).
        title: Human-readable stage title taken from the document heading.
        instructions: Body text of the ``## Instructions`` section.
        tools: Tool names listed under ``## Tools``.
        success_criteria: Criteria listed under ``## Success Criteria``.
    """

    stage: str
    title: str
    instructions: str
    tools: list[str] = field(default_factory=list)
    success_criteria: list[str] = field(default_factory=list)


def _slugify(value: str) -> str:
    """Return a stable, lowercase identifier derived from ``value``."""
    return "_".join(value.strip().lower().split())


def parse_skill(text: str) -> StageSkill:
    """Parse a Markdown skill document into a :class:`StageSkill`.

    Expected sections::

        # <title>
        ## Instructions
        <free text>
        ## Tools
        - <tool>
        ## Success Criteria
        - <criterion>
    """
    title = ""
    section = ""
    instructions_lines: list[str] = []
    tools: list[str] = []
    success_criteria: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if section == "instructions":
                instructions_lines.append("")
            continue
        if line.startswith("# ") and not line.startswith("## "):
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            section = line[3:].strip().lower()
            continue
        if section == "instructions":
            instructions_lines.append(raw_line)
        elif section == "tools" and line.startswith("- "):
            tools.append(line[2:].strip())
        elif section == "success criteria" and line.startswith("- "):
            success_criteria.append(line[2:].strip())

    instructions = "\n".join(instructions_lines).strip()
    return StageSkill(
        stage=_slugify(title),
        title=title,
        instructions=instructions,
        tools=tools,
        success_criteria=success_criteria,
    )


def render_skill(skill: StageSkill) -> str:
    """Serialise ``skill`` back into its Markdown representation."""
    parts: list[str] = [f"# {skill.title}", "", "## Instructions", skill.instructions]
    if skill.tools:
        parts.extend(["", "## Tools"])
        parts.extend(f"- {tool}" for tool in skill.tools)
    if skill.success_criteria:
        parts.extend(["", "## Success Criteria"])
        parts.extend(f"- {c}" for c in skill.success_criteria)
    return "\n".join(parts).rstrip() + "\n"


def validate_skill(skill: StageSkill) -> list[str]:
    """Return validation errors for ``skill`` (empty list means valid)."""
    errors: list[str] = []
    if not skill.stage or not skill.stage.strip():
        errors.append("stage must not be empty")
    if not skill.title or not skill.title.strip():
        errors.append("title must not be empty")
    if not skill.instructions or not skill.instructions.strip():
        errors.append("instructions must not be empty")
    return errors


def load_skills(directory: str) -> list[StageSkill]:
    """Load every ``*.md`` file in ``directory`` as a :class:`StageSkill`."""
    path = Path(directory)
    if not path.is_dir():
        return []
    skills: list[StageSkill] = []
    for entry in sorted(path.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".md":
            try:
                text = entry.read_text(encoding="utf-8")
            except OSError:
                continue
            skills.append(parse_skill(text))
    return skills
