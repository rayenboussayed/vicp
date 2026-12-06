"""Delivery promise classifier (OpenMontage).

A delivery promise is the contract a production makes about what the final
video will be (motion-led, source-led, data-explainer, ...). Each promise
carries rules (min motion ratio, still fallback allowed, ...) that the
pre-compose gate and post-render self-review enforce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PromiseType(StrEnum):
    MOTION_LED = "motion_led"
    SOURCE_LED = "source_led"
    DATA_EXPLAINER = "data_explainer"
    TEACHER_EXPLAINER = "teacher_explainer"
    SCREEN_DEMO = "screen_demo"
    AVATAR_PRESENTER = "avatar_presenter"
    HYBRID = "hybrid"
    LOCALIZATION = "localization"


@dataclass(frozen=True)
class DeliveryPromise:
    promise_type: PromiseType
    min_motion_ratio: float = 0.0
    still_fallback_allowed: bool = False
    requires_source_media: bool = False
    requires_avatar: bool = False
    requires_screen_capture: bool = False
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


PROMISES: dict[PromiseType, DeliveryPromise] = {
    PromiseType.MOTION_LED: DeliveryPromise(PromiseType.MOTION_LED, min_motion_ratio=0.7, still_fallback_allowed=False),
    PromiseType.SOURCE_LED: DeliveryPromise(
        PromiseType.SOURCE_LED, min_motion_ratio=0.3, still_fallback_allowed=True, requires_source_media=True
    ),
    PromiseType.DATA_EXPLAINER: DeliveryPromise(
        PromiseType.DATA_EXPLAINER, min_motion_ratio=0.6, still_fallback_allowed=False
    ),
    PromiseType.TEACHER_EXPLAINER: DeliveryPromise(
        PromiseType.TEACHER_EXPLAINER, min_motion_ratio=0.5, still_fallback_allowed=True
    ),
    PromiseType.SCREEN_DEMO: DeliveryPromise(
        PromiseType.SCREEN_DEMO, min_motion_ratio=0.4, still_fallback_allowed=True, requires_screen_capture=True
    ),
    PromiseType.AVATAR_PRESENTER: DeliveryPromise(
        PromiseType.AVATAR_PRESENTER, min_motion_ratio=0.3, still_fallback_allowed=True, requires_avatar=True
    ),
    PromiseType.HYBRID: DeliveryPromise(PromiseType.HYBRID, min_motion_ratio=0.5, still_fallback_allowed=True),
    PromiseType.LOCALIZATION: DeliveryPromise(
        PromiseType.LOCALIZATION, min_motion_ratio=0.3, still_fallback_allowed=True
    ),
}


def classify_promise(
    *,
    has_source_media: bool = False,
    has_avatar: bool = False,
    has_screen_capture: bool = False,
    data_heavy: bool = False,
    teacher_led: bool = False,
) -> DeliveryPromise:
    """Classify a production into a delivery promise from its inputs."""
    if has_screen_capture:
        return PROMISES[PromiseType.SCREEN_DEMO]
    if has_avatar:
        return PROMISES[PromiseType.AVATAR_PRESENTER]
    if data_heavy:
        return PROMISES[PromiseType.DATA_EXPLAINER]
    if teacher_led:
        return PROMISES[PromiseType.TEACHER_EXPLAINER]
    if has_source_media:
        return PROMISES[PromiseType.SOURCE_LED]
    return PROMISES[PromiseType.MOTION_LED]


def validate_promise(
    promise: DeliveryPromise,
    *,
    motion_ratio: float,
    has_source: bool = False,
    has_avatar: bool = False,
    has_screen: bool = False,
) -> list[str]:
    """Return a list of violations (empty == ok)."""
    issues: list[str] = []
    if motion_ratio < promise.min_motion_ratio:
        issues.append(f"motion_ratio {motion_ratio:.2f} < min {promise.min_motion_ratio:.2f}")
    if promise.requires_source_media and not has_source:
        issues.append("source media required but missing")
    if promise.requires_avatar and not has_avatar:
        issues.append("avatar required but missing")
    if promise.requires_screen_capture and not has_screen:
        issues.append("screen capture required but missing")
    return issues
