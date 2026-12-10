"""Overrides layer: hand edits stored separately from generated code (OpenFilm).

Overrides are applied on top of a generated timeline without modifying source.

Override shape (per layer/clip id, values read from the JSON store)::

    {
      "x": 0.25, "y": 0.75, "scale": 1.2, "rotation": 15, "opacity": 0.5,
      "translate": [0.25, 0.75],          # alias for x/y
      "transform": {"x": ..., ...},       # nested form of the flat fields above
      "text": "replacement copy",         # text layers only
      "enabled": false
    }

Non-numeric transform values, a non-string ``text`` and a non-bool ``enabled``
are ignored, so a malformed entry cannot corrupt the base timeline.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, overload

from vicp.core.schemas import Timeline


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _transform_updates(ov: Mapping[str, Any]) -> dict[str, float]:
    nested = ov.get("transform")
    merged: dict[str, Any] = dict(nested) if isinstance(nested, Mapping) else {}
    for key in ("x", "y", "scale", "rotation", "opacity"):
        if key in ov:
            merged[key] = ov[key]
    translate = ov.get("translate")
    if isinstance(translate, (list, tuple)) and len(translate) >= 2:
        merged["x"], merged["y"] = translate[0], translate[1]
    updates: dict[str, float] = {}
    for key, value in merged.items():
        number = _num(value)
        if number is not None and key in ("x", "y", "scale", "rotation", "opacity"):
            updates[key] = number
    # Keep a Timeline-model round trip valid even for out-of-range hand edits.
    if "scale" in updates:
        updates["scale"] = max(0.0, updates["scale"])
    if "opacity" in updates:
        updates["opacity"] = max(0.0, min(1.0, updates["opacity"]))
    return updates


def _apply_layer_dict(layer: dict[str, Any], ov: Mapping[str, Any]) -> None:
    transform = layer.get("transform")
    if not isinstance(transform, dict):
        transform = {}
        layer["transform"] = transform
    transform.update(_transform_updates(ov))
    source = layer.get("source")
    text = ov.get("text")
    # TextSource requires 1..2000 chars; an empty/overlong hand edit is
    # malformed input and is ignored rather than failing re-validation.
    if isinstance(source, dict) and source.get("kind") == "text" and isinstance(text, str) and 1 <= len(text) <= 2000:
        source["text"] = text
    if isinstance(ov.get("enabled"), bool):
        layer["enabled"] = ov["enabled"]


class OverrideStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("{}", encoding="utf-8")

    def set(self, clip_id: str, overrides: dict[str, Any]) -> None:
        data = self.read()
        data[clip_id] = {**data.get(clip_id, {}), **overrides}
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def get(self, clip_id: str) -> dict[str, Any]:
        value = self.read().get(clip_id, {})
        return dict(value) if isinstance(value, Mapping) else {}

    def remove(self, clip_id: str) -> None:
        data = self.read()
        data.pop(clip_id, None)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _apply_layer_list(self, layers: list[Any]) -> None:
        store = self.read()
        for layer in layers:
            if isinstance(layer, dict) and isinstance(layer.get("id"), str) and layer["id"] in store:
                ov = store[layer["id"]]
                if isinstance(ov, Mapping):
                    _apply_layer_dict(layer, ov)

    @overload
    def apply(self, base: Timeline) -> Timeline: ...

    @overload
    def apply(self, base: dict[str, Any]) -> dict[str, Any]: ...

    def apply(self, base: Timeline | dict[str, Any]) -> Timeline | dict[str, Any]:
        """Apply stored overrides to a Timeline model or a timeline dict.

        A dict with a ``layers`` list is treated as a timeline dict and each
        layer whose ``id`` matches a stored key gets the transform/text/
        enabled edits from the module docstring. A dict with ``clips`` keeps
        the legacy merge (clip dict updated in place). A Timeline model is
        round-tripped through its dict form and re-validated, so the result
        is always a valid Timeline.
        """
        if isinstance(base, Timeline):
            data: dict[str, Any] = copy.deepcopy(base.model_dump())
            self._apply_layer_list(data["layers"])
            return Timeline.model_validate(data)
        out: dict[str, Any] = copy.deepcopy(base)
        if isinstance(out.get("layers"), list):
            self._apply_layer_list(out["layers"])
            return out
        clips = out.get("clips")
        if isinstance(clips, dict):
            for cid, ov in self.read().items():
                if cid in clips and isinstance(clips[cid], dict):
                    clips[cid].update(ov)
        return out
