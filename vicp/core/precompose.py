"""Pre-compose preparation and validation (OpenMontage/OpenFilm).

``precompose_gate`` blocks a render if the delivery promise is violated,
slideshow risk is critical, or the renderer family is missing.
``expand_compound`` inlines nested (compound) timelines before that gate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from vicp.core.delivery_promise import DeliveryPromise, validate_promise
from vicp.core.qc import slideshow_risk_score
from vicp.core.schemas import AudioTrack, CompoundSource, Keyframe, Layer, Timeline


@dataclass
class GateResult:
    ok: bool
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def precompose_gate(
    *,
    promise: DeliveryPromise,
    motion_ratio: float,
    has_source: bool = False,
    has_avatar: bool = False,
    has_screen: bool = False,
    slideshow_risk: dict[str, float] | None = None,
    renderer_available: bool = True,
) -> GateResult:
    blockers: list[str] = []
    warnings: list[str] = []
    blockers.extend(
        validate_promise(
            promise, motion_ratio=motion_ratio, has_source=has_source, has_avatar=has_avatar, has_screen=has_screen
        )
    )
    if slideshow_risk is not None:
        risk = slideshow_risk_score(**slideshow_risk)
        if risk.level == "critical":
            blockers.append(f"slideshow risk critical ({risk.score})")
        elif risk.level == "high":
            warnings.append(f"slideshow risk high ({risk.score})")
    if not renderer_available:
        blockers.append("renderer family missing")
    return GateResult(ok=not blockers, blockers=blockers, warnings=warnings)


_MOVING_SOURCES = frozenset({"video", "particles", "lottie"})


def motion_ratio(tl: Timeline) -> float:
    """Fraction of layer-frames that carry motion (for the delivery-promise gate).

    A layer counts as moving when its source animates by nature (video,
    particles, lottie) or when it declares keyframes, enter/exit motion or an
    idle. Static images, text and shapes count as still.
    """
    total = sum(layer.end_f - layer.start_f for layer in tl.layers)
    if total <= 0:
        return 0.0
    moving = sum(
        layer.end_f - layer.start_f
        for layer in tl.layers
        if layer.source.kind in _MOVING_SOURCES or layer.keyframes or layer.enter or layer.exit or layer.idle
    )
    return moving / total


def expand_compound(tl: Timeline, lookup: Callable[[str], Timeline], *, max_depth: int = 4) -> Timeline:
    """Inline every compound layer in ``tl`` (OpenFilm compound clips), recursively and bounded.

    ``lookup`` resolves a timeline name (the Service supplies the session's
    stored timelines). Raises ValueError for a missing nested timeline, a
    frame-size mismatch, a cycle, or nesting deeper than ``max_depth``.
    """
    # Fast path: most timelines contain no compound layers, so skip the full
    # layer copy and model_copy below.
    if not any(isinstance(layer.source, CompoundSource) for layer in tl.layers):
        return tl
    expanded = _expand(tl, lookup, depth=0, max_depth=max_depth, chain=())
    return expanded.model_copy(update={"duration_f": max(tl.duration_f, expanded.duration_f)})


def _expand(
    tl: Timeline, lookup: Callable[[str], Timeline], *, depth: int, max_depth: int, chain: tuple[str, ...]
) -> Timeline:
    if depth > max_depth:
        raise ValueError(f"compound nesting deeper than {max_depth} levels (cycle?): {' -> '.join(chain)}")
    layers: list[Layer] = []
    inlined_audio: list[AudioTrack] = []
    for layer in tl.layers:
        source = layer.source
        if not isinstance(source, CompoundSource):
            layers.append(layer)
            continue
        name = source.timeline
        if name in chain:
            raise ValueError(f"compound cycle: {' -> '.join((*chain, name))}")
        nested = lookup(name)
        if (nested.width, nested.height) != (tl.width, tl.height):
            raise ValueError(
                f"compound timeline {name!r} is {nested.width}x{nested.height}; "
                f"the outer timeline is {tl.width}x{tl.height} (sizes must match)"
            )
        inner = _expand(nested, lookup, depth=depth + 1, max_depth=max_depth, chain=(*chain, name))
        span = layer.end_f - layer.start_f
        # fframes Overlap::Previous: the nested content may start ``overlap_f``
        # frames before the compound layer and keep the window open as long
        # after it, so a scene can cross-fade with its neighbours.
        lead = source.overlap_f
        for child in inner.layers:
            raw_start = layer.start_f - lead + child.start_f
            start = max(0, raw_start)
            end = min(layer.start_f - lead + child.end_f, layer.start_f + span + lead, tl.duration_f)
            if end <= start:
                continue  # outside the (extended) compound window
            updates: dict[str, object] = {
                "id": f"{layer.id}/{child.id}",
                "start_f": start,
                "end_f": end,
                "z": layer.z + child.z,
                "enabled": layer.enabled and child.enabled,
            }
            if lead and not any(k.opacity is not None for k in child.keyframes) and not child.loop_f:
                # Cross-fade in over the overlap: opacity 0 at the shifted start,
                # back to the child's own opacity where it originally began. The
                # fade is bounded by the visible span (a short child must still
                # reach full opacity) and skipped for looped children (they would
                # flash to transparent at every loop boundary).
                fade = max(1, layer.start_f + child.start_f - start)
                if end - start <= 1:
                    updates["transform"] = child.transform  # a single frame: no fade possible
                else:
                    fade = min(fade, end - start - 1)
                    keyframes = [k for k in child.keyframes if k.f != fade]
                    keyframes.append(Keyframe(f=fade, opacity=child.transform.opacity))
                    updates["transform"] = child.transform.model_copy(update={"opacity": 0.0})
                    updates["keyframes"] = sorted(keyframes, key=lambda k: k.f)
            layers.append(child.model_copy(update=updates))
        # Nested audio travels with the compound clip: shift each track by the
        # same offset as the picture (including the scene overlap) and clamp at
        # the timeline start. The nested timeline's own expansion already
        # merged deeper compound audio, so one shift per level is enough.
        if layer.enabled:  # a disabled compound clip is muted like a disabled video layer
            for track in inner.audio:
                inlined_audio.append(track.model_copy(update={"start_f": max(0, layer.start_f - lead + track.start_f)}))
    return tl.model_copy(update={"layers": layers, "audio": [*tl.audio, *inlined_audio]})
