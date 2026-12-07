"""Avatar & lip-sync artifacts (OpenMontage #57): avatar selection, voice, sync plan.

Data models and validation for the avatar pipeline. Actual generation is
delegated to provider adapters (HeyGen/Kling/SadTalker) behind the engines layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Avatar:
    id: str
    provider: str
    voice_id: str | None = None
    style: str = "professional"
    image_asset: str | None = None

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.id:
            errors.append("missing avatar id")
        if not self.provider:
            errors.append("missing provider")
        return errors


@dataclass
class LipSyncPlan:
    avatar_id: str
    audio_asset: str
    video_asset: str | None = None
    model: str = "sync-2.0"
    start_f: int = 0
    end_f: int = 0
    notes: list[str] = field(default_factory=list)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.avatar_id:
            errors.append("missing avatar_id")
        if not self.audio_asset:
            errors.append("missing audio_asset")
        if self.end_f <= self.start_f:
            errors.append("end_f must be greater than start_f")
        return errors


@dataclass
class AvatarScene:
    avatar: Avatar
    lip_sync: LipSyncPlan
    background: str | None = None
    captions: bool = True


def build_avatar_bundle(scenes: list[AvatarScene]) -> dict[str, Any]:
    errors: list[str] = []
    for i, scene in enumerate(scenes):
        for err in scene.avatar.validate():
            errors.append(f"scene {i} avatar: {err}")
        for err in scene.lip_sync.validate():
            errors.append(f"scene {i} lip_sync: {err}")
    return {
        "ok": not errors,
        "errors": errors,
        "scenes": [
            {
                "avatar": scene.avatar.__dict__,
                "lip_sync": scene.lip_sync.__dict__,
                "background": scene.background,
                "captions": scene.captions,
            }
            for scene in scenes
        ],
    }


def estimate_duration_s(plan: LipSyncPlan, fps: int = 30) -> float:
    if plan.end_f <= plan.start_f:
        return 0.0
    return round((plan.end_f - plan.start_f) / fps, 3)
