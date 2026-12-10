"""YAML pipeline manifest loader (OpenMontage-style)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml  # type: ignore[import-untyped]

# Manifests ship inside the package (vicp/core/pipeline_defs/) so they are
# present in the built wheel and Docker image, not only in a source checkout.
PIPELINE_DEFS_DIR: Path = Path(__file__).resolve().parent.parent / "pipeline_defs"


def pipeline_defs_dir() -> Path:
    """Directory holding the bundled pipeline manifest YAML files."""
    return PIPELINE_DEFS_DIR


def list_pipeline_names() -> list[str]:
    """Sorted stems of the bundled pipeline manifests (empty if missing)."""
    if not PIPELINE_DEFS_DIR.is_dir():
        return []
    return sorted(p.stem for p in PIPELINE_DEFS_DIR.glob("*.yaml"))


def pipeline_manifest_path(name: str) -> Path:
    """Path to a bundled manifest by stem, e.g. ``"polish"`` -> ``polish.yaml``.

    Only a plain stem is accepted; path separators are rejected so callers
    cannot escape the bundled directory.
    """
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"invalid pipeline name: {name!r}")
    return PIPELINE_DEFS_DIR / f"{name}.yaml"


@dataclass
class Stage:
    name: str
    director_skill: str = ""
    tools: list[str] = field(default_factory=list)
    review_criteria: list[str] = field(default_factory=list)
    human_gate: bool = False
    success_gate: str = ""


@dataclass
class PipelineManifest:
    name: str
    description: str = ""
    stages: list[Stage] = field(default_factory=list)
    render_runtime: str = "remotion"  # remotion | hyperframes | ffmpeg
    platform_profiles: list[str] = field(default_factory=list)

    def stage_by_name(self, name: str) -> Stage | None:
        for s in self.stages:
            if s.name == name:
                return s
        return None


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
            )
        )
    return PipelineManifest(
        name=str(raw.get("name", p.stem)),
        description=str(raw.get("description", "")),
        stages=stages,
        render_runtime=str(raw.get("render_runtime", "remotion")),
        platform_profiles=list(raw.get("platform_profiles") or []),
    )
