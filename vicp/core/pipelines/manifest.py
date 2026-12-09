"""YAML pipeline manifest loader (OpenMontage-style)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml  # type: ignore[import-untyped]


@dataclass
class Stage:
    name: str
    director_skill: str = ""
    tools: list[str] = field(default_factory=list)
    review_criteria: list[str] = field(default_factory=list)
    human_gate: bool = False
    success_gate: str = ""
    produces: list[str] = field(default_factory=list)
    artifact: str = ""


@dataclass
class PipelineManifest:
    name: str
    description: str = ""
    stages: list[Stage] = field(default_factory=list)
    render_runtime: str = "remotion"  # remotion | hyperframes | ffmpeg
    platform_profiles: list[str] = field(default_factory=list)
    validate_artifacts: bool = False  # opt-in: validate each stage's artifacts before its checkpoint write

    def stage_by_name(self, name: str) -> Stage | None:
        for s in self.stages:
            if s.name == name:
                return s
        return None


def _names(raw: object) -> list[str]:
    """Normalize a manifest name list: one name may be written as a bare string."""
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(item) for item in raw]
    return []


def load_manifest(path: str | Path) -> PipelineManifest:
    """Load a pipeline manifest from YAML. Raises ValueError on malformed input."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("manifest must be a mapping")
    stages_raw = raw.get("stages") or []
    stages: list[Stage] = []
    for s in stages_raw:
        if not isinstance(s, dict) or "name" not in s:
            raise ValueError("stage missing name")
        stages.append(
            Stage(
                name=str(s["name"]),
                director_skill=str(s.get("director_skill", "")),
                tools=list(s.get("tools") or []),
                review_criteria=list(s.get("review_criteria") or []),
                human_gate=bool(s.get("human_gate", False)),
                success_gate=str(s.get("success_gate", "")),
                produces=_names(s.get("produces")),
                artifact=str(s.get("artifact", "")),
            )
        )
    return PipelineManifest(
        name=str(raw.get("name", p.stem)),
        description=str(raw.get("description", "")),
        stages=stages,
        render_runtime=str(raw.get("render_runtime", "remotion")),
        platform_profiles=list(raw.get("platform_profiles") or []),
        validate_artifacts=bool(raw.get("validate_artifacts", False)),
    )
