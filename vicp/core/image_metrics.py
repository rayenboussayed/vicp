"""Image quality metrics (OpenMontage analysis #56): sharpness, exposure, contrast, colorfulness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class ImageMetrics:
    width: int
    height: int
    sharpness: float  # variance of Laplacian (higher = sharper)
    brightness: float  # mean luma 0..255
    contrast: float  # luma stddev
    colorfulness: float  # Hasler-Süsstrunk metric
    overexposed_ratio: float
    underexposed_ratio: float
    issues: list[str]


def analyze_image(path: str) -> ImageMetrics:
    """Compute quality metrics for an image."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # Laplacian variance (3x3) without OpenCV.
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    from scipy.signal import convolve2d

    lap = convolve2d(luma, kernel, mode="same", boundary="symm")
    sharpness = float(lap.var())
    brightness = float(luma.mean())
    contrast = float(luma.std())
    rg = arr[..., 0] - arr[..., 1]
    yb = 0.5 * (arr[..., 0] + arr[..., 1]) - arr[..., 2]
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    over = float((luma >= 250).mean())
    under = float((luma <= 5).mean())
    issues: list[str] = []
    if sharpness < 20:
        issues.append("soft / low sharpness")
    if brightness < 30:
        issues.append("underexposed")
    elif brightness > 225:
        issues.append("overexposed")
    if contrast < 15:
        issues.append("low contrast")
    if over > 0.1:
        issues.append("clipped highlights")
    if under > 0.1:
        issues.append("crushed shadows")
    return ImageMetrics(
        width=w,
        height=h,
        sharpness=round(sharpness, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        colorfulness=round(colorfulness, 2),
        overexposed_ratio=round(over, 4),
        underexposed_ratio=round(under, 4),
        issues=issues,
    )
