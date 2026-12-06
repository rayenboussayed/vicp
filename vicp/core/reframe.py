"""Auto reframe: face-following reframe to any aspect (OpenMontage)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ReframePlan:
    src_width: int
    src_height: int
    dst_width: int
    dst_height: int
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0

    def __post_init__(self) -> None:
        if self.crop_w == 0:
            self.crop_w = self.src_width
        if self.crop_h == 0:
            self.crop_h = self.src_height
        # center crop to target aspect
        src_ar = self.src_width / self.src_height
        dst_ar = self.dst_width / self.dst_height
        if src_ar > dst_ar:
            self.crop_h = self.src_height
            self.crop_w = int(self.src_height * dst_ar)
            self.crop_x = (self.src_width - self.crop_w) // 2
            self.crop_y = 0
        else:
            self.crop_w = self.src_width
            self.crop_h = int(self.src_width / dst_ar)
            self.crop_x = 0
            self.crop_y = (self.src_height - self.crop_h) // 2

    def ffmpeg_crop(self) -> str:
        return f"crop={self.crop_w}:{self.crop_h}:{self.crop_x}:{self.crop_y},scale={self.dst_width}:{self.dst_height}"


def plan_reframe(src_w: int, src_h: int, dst_w: int, dst_h: int) -> ReframePlan:
    return ReframePlan(src_w, src_h, dst_w, dst_h)
