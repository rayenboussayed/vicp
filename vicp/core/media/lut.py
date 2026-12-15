"""Color transform (LUT) loading and application.

Supports the common ``.cube`` (3D LUT, ASCII) format used by OpenColorIO/ASC.
Application is pure numpy; no heavy deps. .ctf/.clf are not parsed here (future).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def load_cube(path: str | Path) -> dict[str, Any] | None:
    """Parse a .cube LUT. Returns {size, table (N,N,N,3 float32)} or None."""
    p = Path(path)
    if not p.is_file():
        return None
    size = 0
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    table: list[list[float]] = []
    try:
        for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            low = line.lower()
            if low.startswith("lut_3d_size"):
                size = int(line.split()[-1])
                continue
            if low.startswith("title"):
                continue
            if low.startswith("domain_min") or low.startswith("domain_max"):
                parts = line.split()
                if len(parts) == 4:
                    try:
                        parsed: tuple[float, float, float] = (float(parts[1]), float(parts[2]), float(parts[3]))
                    except ValueError:
                        continue
                    if low.startswith("domain_min"):
                        domain_min = parsed
                    else:
                        domain_max = parsed
                continue
            parts = line.split()
            if len(parts) == 3:
                try:
                    table.append([float(x) for x in parts])
                except ValueError:
                    continue
    except OSError:
        return None
    if size <= 0 or len(table) != size * size * size:
        return None
    if any(hi <= lo for lo, hi in zip(domain_min, domain_max, strict=True)):
        return None  # a zero/negative-span domain cannot be remapped
    arr = np.asarray(table, dtype=np.float32).reshape(size, size, size, 3)
    return {"size": size, "table": arr, "domain_min": domain_min, "domain_max": domain_max}


def apply_cube(img: Image.Image, lut: dict[str, Any]) -> Image.Image:
    """Apply a 3D .cube LUT to an RGB/RGBA image via trilinear interpolation."""
    size = int(lut["size"])
    table = lut["table"]
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    # Remap the LUT's input domain onto [0, 1] first (identity unless the file
    # declares DOMAIN_MIN/DOMAIN_MAX); values outside the domain clip.
    domain_min = np.asarray(lut.get("domain_min", (0.0, 0.0, 0.0)), dtype=np.float32)
    domain_max = np.asarray(lut.get("domain_max", (1.0, 1.0, 1.0)), dtype=np.float32)
    arr = np.clip((arr - domain_min) / (domain_max - domain_min), 0.0, 1.0)
    # scale to [0, size-1]
    scaled = arr * (size - 1)
    lo = np.floor(scaled).astype(np.int64)
    hi = np.clip(lo + 1, 0, size - 1)
    frac = scaled - lo
    # gather 8 corners
    r0, g0, b0 = lo[..., 0], lo[..., 1], lo[..., 2]
    r1, g1, b1 = hi[..., 0], hi[..., 1], hi[..., 2]
    fr, fg, fb = frac[..., 0], frac[..., 1], frac[..., 2]
    c000 = table[r0, g0, b0]
    c100 = table[r1, g0, b0]
    c010 = table[r0, g1, b0]
    c110 = table[r1, g1, b0]
    c001 = table[r0, g0, b1]
    c101 = table[r1, g0, b1]
    c011 = table[r0, g1, b1]
    c111 = table[r1, g1, b1]
    out = (
        c000 * (1 - fr)[..., None] * (1 - fg)[..., None] * (1 - fb)[..., None]
        + c100 * fr[..., None] * (1 - fg)[..., None] * (1 - fb)[..., None]
        + c010 * (1 - fr)[..., None] * fg[..., None] * (1 - fb)[..., None]
        + c110 * fr[..., None] * fg[..., None] * (1 - fb)[..., None]
        + c001 * (1 - fr)[..., None] * (1 - fg)[..., None] * fb[..., None]
        + c101 * fr[..., None] * (1 - fg)[..., None] * fb[..., None]
        + c011 * (1 - fr)[..., None] * fg[..., None] * fb[..., None]
        + c111 * fr[..., None] * fg[..., None] * fb[..., None]
    )
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)
