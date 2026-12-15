"""Color grading via a .cube LUT through ffmpeg's lut3d filter (OpenFilm/OpenMontage)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def apply_lut(input_path: str | Path, lut_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Apply a .cube LUT via ffmpeg lut3d filter. Returns status dict."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return {"ok": False, "error": "ffmpeg not found"}
    if Path(lut_path).suffix.lower() != ".cube":
        return {"ok": False, "error": "only .cube LUTs are supported (.ctf/.clf are not parsed)"}
    if not Path(lut_path).exists():
        return {"ok": False, "error": f"lut not found: {lut_path}"}
    try:
        out = subprocess.run(
            [ffmpeg, "-y", "-i", str(input_path), "-vf", f"lut3d='{lut_path}'", str(output_path)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        return {"ok": out.returncode == 0, "returncode": out.returncode, "stderr": (out.stderr or "")[-500:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}
