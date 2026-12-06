"""Playback transforms: speed, reverse, volume automation, fades, disabled clips."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class VolumePoint:
    t: float
    gain_db: float


@dataclass
class ClipTransform:
    speed: float = 1.0  # 0.1..100
    reverse: bool = False
    muted: bool = False
    disabled: bool = False
    volume_points: list[VolumePoint] = field(default_factory=list)
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0

    def ffmpeg_atempo(self) -> str:
        # atempo supports 0.5..100; chain for extremes
        s = self.speed
        chain: list[str] = []
        while s > 2.0:
            chain.append("atempo=2.0")
            s /= 2.0
        while s < 0.5:
            chain.append("atempo=0.5")
            s *= 2.0
        chain.append(f"atempo={s:.4f}")
        return ",".join(chain) if not self.reverse else "areverse," + ",".join(chain)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speed": self.speed,
            "reverse": self.reverse,
            "muted": self.muted,
            "disabled": self.disabled,
            "volume_points": [{"t": v.t, "gain_db": v.gain_db} for v in self.volume_points],
            "fade_in_s": self.fade_in_s,
            "fade_out_s": self.fade_out_s,
        }
