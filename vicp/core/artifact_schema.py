"""Named artifact schemas for pipeline stage outputs (OpenMontage audit #70).

An :class:`ArtifactSchema` is the structural contract of one canonical artifact: the keys it must carry
and the Python type of every key that is typed.  :data:`SCHEMAS` covers the 20 artifact names of
:data:`vicp.core.artifacts.ARTIFACT_TYPES`, and
:class:`~vicp.core.pipelines.runner.PipelineRunner` consults it before writing a stage checkpoint when
artifact validation is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ArtifactSchema:
    """Structural contract of one canonical pipeline artifact.

    Attributes:
        name: Artifact name, e.g. ``"script"``.
        required_keys: Keys every instance must carry.
        key_types: Expected Python type per key, checked whenever the key is present.
    """

    name: str
    required_keys: list[str]
    key_types: dict[str, type]

    def validate(self, data: dict[str, Any]) -> list[str]:
        """Return one message per missing required key or wrongly typed key.

        Args:
            data: Artifact payload to check.

        Returns:
            Human-readable errors; empty when *data* satisfies the schema.
        """
        errors = [f"{self.name}: missing required key: {key}" for key in self.required_keys if key not in data]
        for key, expected in self.key_types.items():
            if key in data and not _matches(data[key], expected):
                errors.append(f"{self.name}: key {key!r} expected {expected.__name__}, got {type(data[key]).__name__}")
        return errors


def _matches(value: Any, expected: type) -> bool:
    """``isinstance`` with the JSON quirks: a bool is never an int, and ints satisfy float."""
    if expected is bool:
        return isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, expected)


def _schema(name: str, required: dict[str, type], optional: dict[str, type] | None = None) -> ArtifactSchema:
    """Build a schema from its required and optional typed keys."""
    return ArtifactSchema(name=name, required_keys=list(required), key_types={**required, **(optional or {})})


SCHEMAS: dict[str, ArtifactSchema] = {
    schema.name: schema
    for schema in (
        _schema("research_brief", {"topic": str}, {"sources": list, "brief": str}),
        _schema("proposal_packet", {"title": str}, {"concepts": list, "chosen": str}),
        _schema("brief", {"title": str}, {"topic": str, "audience": str, "duration_s": float}),
        _schema("script", {"lines": list}, {"word_count": int}),
        _schema("scene_plan", {"scenes": list}),
        _schema("asset_manifest", {"assets": list}),
        _schema("edit_decisions", {"decisions": list}),
        _schema("render_report", {"output": str}, {"ok": bool, "duration_s": float, "layers": int}),
        _schema("publish_log", {"platforms": list}),
        _schema("review", {"verdict": str}, {"score": float, "notes": list}),
        _schema("cost_log", {"entries": list}, {"total_usd": float}),
        _schema("decision_log", {"decisions": list}),
        _schema("final_review", {"verdict": str}, {"approved": bool}),
        _schema("source_media_review", {"files": list}),
        _schema("video_analysis_brief", {"path": str}, {"duration_s": float, "scenes": list}),
        _schema("character_design", {"characters": list}),
        _schema("rig_plan", {"parts": list}),
        _schema("pose_library", {"poses": list}),
        _schema("action_timeline", {"actions": list}),
        _schema("character_qa_report", {"verdict": str}, {"character_id": str, "issues": list}),
    )
}


def schema_for(name: str) -> ArtifactSchema | None:
    """Return the schema registered as *name*, or ``None`` when unknown."""
    return SCHEMAS.get(name)


def validate_named(name: str, data: dict[str, Any]) -> list[str]:
    """Validate *data* against the schema registered as *name*.

    Args:
        name: Artifact schema name.
        data: Artifact payload to check.

    Returns:
        The schema errors, or one error when *name* is not a known schema.
    """
    schema = schema_for(name)
    if schema is None:
        return [f"unknown artifact schema: {name}"]
    return schema.validate(data)
