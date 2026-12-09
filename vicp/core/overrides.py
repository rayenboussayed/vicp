"""Overrides layer: hand edits stored separately from generated code (OpenFilm).

Overrides are applied on top of a generated timeline without modifying source.
:class:`OverrideStore` persists them as JSON and :func:`apply_overrides` turns
them into a new :class:`vicp.core.schemas.Timeline` right before rendering, so a
regenerated timeline keeps the person's tweaks.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from vicp.core.schemas import Layer, Motion, TextSource, Timeline, Transform, VideoSource

logger = logging.getLogger(__name__)

#: Override store file name inside a project or session directory.
STORE_NAME = "overrides.json"

# Transform fields a ``transform`` override may touch; anchor, fit and scale stay as authored.
_TRANSFORM_KEYS = frozenset({"x", "y", "width", "height", "rotation", "opacity"})
# Every key the override contract knows. style, locked and disabled are known but have no Layer
# field on this schema, so they are ignored rather than reported as unsupported.
_KNOWN_KEYS = frozenset({"text", "style", "transform", "fade", "volume", "locked", "disabled", "split_at"})


def store_path(directory: str | Path) -> Path:
    """The override store file of a project or session directory: ``<directory>/overrides.json``."""
    return Path(directory) / STORE_NAME


def read_store(path: str | Path) -> dict[str, Any]:
    """Read an override store without creating it: a missing file is an empty store.

    A malformed document is logged and read as empty, so a broken hand-edited file can
    never fail a render; callers apply it best-effort and skip what does not fit.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("ignoring unreadable override store %s: %s", path, exc)
        return {}
    if not isinstance(raw, dict):
        logger.warning("ignoring override store %s: expected a JSON object", path)
        return {}
    return raw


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
        return self.read().get(clip_id, {})  # type: ignore[no-any-return]

    def remove(self, clip_id: str) -> None:
        data = self.read()
        data.pop(clip_id, None)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def read(self) -> dict[str, Any]:
        return read_store(self.path)

    def apply(self, base: dict[str, Any]) -> dict[str, Any]:
        """Merge overrides into a base timeline dict (clip_id -> overrides)."""
        out = json.loads(json.dumps(base))
        if not isinstance(out, dict):
            return base
        clips = out.get("clips", {})
        if not isinstance(clips, dict):
            clips = {}
            out["clips"] = clips
        for cid, ov in self.read().items():
            if isinstance(clips, dict) and cid in clips and isinstance(clips[cid], dict):
                clips[cid].update(ov)
        return out


def _as_dict(value: object) -> dict[str, Any] | None:
    """``value`` as a string-keyed dict, or None for the junk a hand-edited JSON store can hold."""
    return value if isinstance(value, dict) else None


def _number(value: object) -> float | None:
    """``value`` as a float when it is a real number (``bool`` does not count as one here)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _with_text(layer: Layer, value: object) -> Layer:
    """Replace a text layer's string; no other source carries text."""
    source = layer.source
    if not isinstance(value, str) or not isinstance(source, TextSource):
        return layer
    return layer.model_copy(update={"source": TextSource.model_validate({**source.model_dump(), "text": value})})


def _with_transform(layer: Layer, value: object) -> Layer:
    """Merge x/y/width/height/rotation/opacity into the layer transform."""
    if not isinstance(value, dict):
        return layer
    patch: dict[str, Any] = {
        key: item for key, item in value.items() if isinstance(key, str) and key in _TRANSFORM_KEYS
    }
    if not patch:
        return layer
    transform = Transform.model_validate({**layer.transform.model_dump(), **patch})
    return layer.model_copy(update={"transform": transform})


def _fade_motion(current: Motion | None, seconds: float | None, fps: int) -> Motion | None:
    """The enter/exit motion a fade leaves behind: unchanged without a value, cleared at 0, else a fade."""
    if seconds is None:
        return current
    if seconds <= 0:
        return None if isinstance(current, Motion) and current.type == "fade" else current
    return Motion(type="fade", frames=min(600, max(1, round(seconds * fps))))


def _with_fade(layer: Layer, value: object, fps: int) -> Layer:
    """Map ``{"in": s, "out": s}`` onto the layer's enter/exit fade motions (the timing is kept)."""
    if not isinstance(value, dict):
        return layer
    enter = _fade_motion(layer.enter, _number(value.get("in")), fps)
    exit_ = _fade_motion(layer.exit, _number(value.get("out")), fps)
    if enter is layer.enter and exit_ is layer.exit:
        return layer
    return layer.model_copy(update={"enter": enter, "exit": exit_})


def _with_volume(layer: Layer, value: object) -> Layer:
    """Set a video layer's gain: a linear volume, stored as dB in the audio range."""
    source = layer.source
    gain = _number(value)
    if gain is None or not isinstance(source, VideoSource):
        return layer
    db = -60.0 if gain <= 0 else max(-60.0, min(24.0, 20 * math.log10(gain)))
    return layer.model_copy(update={"source": source.model_copy(update={"volume_db": db})})


def _apply_edits(layer: Layer, edits: dict[str, Any], fps: int) -> Layer:
    """Apply every non-split key of one clip's overrides to ``layer``."""
    layer = _with_text(layer, edits.get("text"))
    layer = _with_transform(layer, edits.get("transform"))
    layer = _with_fade(layer, edits.get("fade"), fps)
    return _with_volume(layer, edits.get("volume"))


def _unique_id(base: str, taken: set[str]) -> str:
    """First free id at or after ``base`` (the schema caps layer ids at 64 chars)."""
    candidate = base[:64]
    suffix = 2
    while candidate in taken:
        tail = f"_{suffix}"
        candidate = base[: 64 - len(tail)] + tail
        suffix += 1
    return candidate


def _split_layer(tl: Timeline, layer: Layer, seconds: float) -> Timeline:
    """Split ``layer`` at ``seconds`` into itself and ``<id>_b``, re-basing keyframes on the right part."""
    at_f = round(seconds * tl.fps)
    if not layer.start_f < at_f < layer.end_f:
        return tl
    offset = at_f - layer.start_f
    left = layer.model_copy(update={"end_f": at_f, "keyframes": [k for k in layer.keyframes if k.f < offset]})
    right = layer.model_copy(
        update={
            "id": _unique_id(f"{layer.id}_b", {item.id for item in tl.layers}),
            "start_f": at_f,
            "keyframes": [k.model_copy(update={"f": k.f - offset}) for k in layer.keyframes if k.f >= offset],
        }
    )
    layers: list[Layer] = []
    for item in tl.layers:
        if item.id == layer.id:
            layers.extend((left, right))
        else:
            layers.append(item)
    return tl.model_copy(update={"layers": layers})


def apply_overrides(tl: Timeline, overrides: dict[str, dict[str, Any]]) -> Timeline:
    """Apply hand edits on top of ``tl`` and return a new Timeline.

    ``overrides`` maps a layer id to its edits:

    * ``text`` - the new string of a text layer (other sources have no text).
    * ``transform`` - ``x``/``y``/``width``/``height``/``rotation``/``opacity`` merged into the transform.
    * ``fade`` - ``{"in": seconds, "out": seconds}`` set as enter/exit ``Motion(type="fade")``; a picture
      fade in this schema is a motion, so the layer keeps its timing (``0`` clears an existing fade).
    * ``volume`` - a linear gain for a video layer, stored as ``VideoSource.volume_db``.
    * ``split_at`` - split the layer at that many seconds; the left part keeps the id, the right becomes
      ``<id>_b`` (a point outside the layer is ignored).

    ``style``, ``locked`` and ``disabled`` are part of the override contract but a Layer has no style,
    lock or enabled field (see docs/feature-matrix-openfilm.md #10/#49), so they are ignored; unknown
    keys are ignored too and :func:`unsupported_overrides` lists them. ``tl`` is never mutated.
    """
    out = tl.model_copy(deep=True)
    splits: list[tuple[Layer, float]] = []
    for layer_id, raw_edits in overrides.items():
        edits = _as_dict(raw_edits)
        if edits is None:
            continue
        layer = next((item for item in out.layers if item.id == layer_id), None)
        if layer is None:
            continue
        updated = _apply_edits(layer, edits, out.fps)
        out.layers = [updated if item.id == layer_id else item for item in out.layers]
        split_at = _number(edits.get("split_at"))
        if split_at is not None:
            splits.append((updated, split_at))
    for layer, split_at in splits:
        out = _split_layer(out, layer, split_at)
    return out


def unsupported_overrides(overrides: dict[str, dict[str, Any]]) -> list[str]:
    """Keys in ``overrides`` that :func:`apply_overrides` does not understand, sorted and unique.

    ``style``, ``locked`` and ``disabled`` are understood (and ignored on this schema), so they are
    not listed here; a key such as ``"speed"`` is.
    """
    keys = {
        key
        for edits in overrides.values()
        for key in (_as_dict(edits) or {})
        if isinstance(key, str) and key not in _KNOWN_KEYS
    }
    return sorted(keys)


def load_and_apply(tl: Timeline, store: OverrideStore) -> Timeline:
    """Apply every override persisted in ``store`` on top of ``tl``."""
    return apply_overrides(tl, store.read())
