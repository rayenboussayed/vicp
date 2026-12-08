"""Character QA report artifact (OpenMontage #83).

Pure data model for a character QA result: rig/motion/render readiness plus
recorded issues and a pass/fail verdict. No framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CharacterQA:
    """QA report for a single character.

    Attributes:
        character_id: Identifier of the character under review.
        rig_ok: Whether the rig validation passed.
        motion_ok: Whether motion/action validation passed.
        render_ready: Whether the character is ready to render.
        issues: List of recorded issues.
        verdict: ``"pass"`` when all checks ok, otherwise ``"fail"``.
    """

    character_id: str
    rig_ok: bool
    motion_ok: bool
    render_ready: bool
    issues: list[str] = field(default_factory=list)
    verdict: str = "fail"


def build_qa(
    character_id: str,
    rig_ok: bool,
    motion_ok: bool,
    render_ready: bool,
    issues: list[str] | None = None,
) -> CharacterQA:
    """Build a :class:`CharacterQA` computing the verdict.

    Verdict is ``"pass"`` when ``rig_ok``, ``motion_ok`` and ``render_ready``
    are all true, otherwise ``"fail"``.
    """
    issue_list = list(issues) if issues is not None else []
    verdict = "pass" if (rig_ok and motion_ok and render_ready) else "fail"
    return CharacterQA(
        character_id=character_id,
        rig_ok=rig_ok,
        motion_ok=motion_ok,
        render_ready=render_ready,
        issues=issue_list,
        verdict=verdict,
    )


def to_dict(qa: CharacterQA) -> dict[str, Any]:
    """Serialize a :class:`CharacterQA` to a plain dict."""
    return {
        "character_id": qa.character_id,
        "rig_ok": qa.rig_ok,
        "motion_ok": qa.motion_ok,
        "render_ready": qa.render_ready,
        "issues": list(qa.issues),
        "verdict": qa.verdict,
    }


def from_dict(data: dict[str, Any]) -> CharacterQA:
    """Deserialize a :class:`CharacterQA` from a plain dict."""
    issues_raw = data.get("issues", [])
    issues = [str(x) for x in issues_raw] if isinstance(issues_raw, list) else []
    return CharacterQA(
        character_id=str(data.get("character_id", "")),
        rig_ok=bool(data.get("rig_ok", False)),
        motion_ok=bool(data.get("motion_ok", False)),
        render_ready=bool(data.get("render_ready", False)),
        issues=issues,
        verdict=str(data.get("verdict", "fail")),
    )
