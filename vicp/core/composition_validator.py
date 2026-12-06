"""Composition validator (OpenMontage): validates a timeline/composition before render."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CompositionIssue:
    severity: str  # error | warning
    message: str
    location: str = ""


@dataclass
class ValidationResult:
    ok: bool
    issues: list[CompositionIssue] = field(default_factory=list)


def validate_composition(comp: dict[str, Any]) -> ValidationResult:
    issues: list[CompositionIssue] = []
    if "width" not in comp or "height" not in comp:
        issues.append(CompositionIssue("error", "missing width/height", "root"))
    if "fps" not in comp:
        issues.append(CompositionIssue("warning", "missing fps; defaulting to 30", "root"))
    layers = comp.get("layers", [])
    if not isinstance(layers, list):
        issues.append(CompositionIssue("error", "layers must be a list", "layers"))
    else:
        for i, layer in enumerate(layers):
            if not isinstance(layer, dict):
                issues.append(CompositionIssue("error", f"layer {i} not a dict", f"layers[{i}]"))
                continue
            if "start" not in layer or "end" not in layer:
                issues.append(CompositionIssue("warning", f"layer {i} missing start/end", f"layers[{i}]"))
            s = layer.get("start", 0)
            e = layer.get("end", 0)
            if isinstance(s, (int, float)) and isinstance(e, (int, float)) and e <= s:
                issues.append(CompositionIssue("error", f"layer {i} end <= start", f"layers[{i}]"))
    # audio levels check
    audio = comp.get("audio", [])
    if isinstance(audio, list):
        for i, a in enumerate(audio):
            if isinstance(a, dict):
                gain = a.get("gain_db", 0)
                if isinstance(gain, (int, float)) and gain > 6:
                    issues.append(CompositionIssue("warning", f"audio {i} gain {gain}dB high", f"audio[{i}]"))
    ok = not any(i.severity == "error" for i in issues)
    return ValidationResult(ok=ok, issues=issues)
