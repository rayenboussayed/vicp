"""Style playbooks (OpenMontage): YAML-based visual style definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


@dataclass
class StylePlaybook:
    name: str
    typography: dict[str, Any] = field(default_factory=dict)
    colors: dict[str, Any] = field(default_factory=dict)
    motion: dict[str, Any] = field(default_factory=dict)
    audio: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, Any] = field(default_factory=dict)


def load_playbook(path: str | Path) -> StylePlaybook:
    p = Path(path)
    if not p.exists():
        return StylePlaybook(name=p.stem)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raw = {}
    return StylePlaybook(
        name=raw.get("name", p.stem),
        typography=raw.get("typography", {}) or {},
        colors=raw.get("colors", {}) or {},
        motion=raw.get("motion", {}) or {},
        audio=raw.get("audio", {}) or {},
        quality=raw.get("quality", {}) or {},
    )


def list_playbooks(directory: str | Path) -> list[str]:
    d = Path(directory)
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.yaml")) + sorted(p.stem for p in d.glob("*.yml"))


PLAYBOOKS_DIR = Path(__file__).parent / "playbooks"


def bundled_playbooks() -> list[str]:
    """Sorted stems of the shipped playbooks (mirrors ``list_pipeline_names``)."""
    return list_playbooks(PLAYBOOKS_DIR)


def load_bundled(name: str) -> StylePlaybook:
    """Load a shipped playbook by stem; separators are rejected (no escaping the bundle)."""
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"invalid playbook name: {name!r}")
    return load_playbook(PLAYBOOKS_DIR / f"{name}.yaml")
