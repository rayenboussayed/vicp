"""Color grading via LUT (.cube/.ctf/.clf) (OpenFilm/OpenMontage)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .media.lut import detect_format, load_lut, to_sdr, transfer_from_hlg, transfer_from_pq

INPUT_TRANSFERS = ("sdr", "hlg", "pq")
_TRANSFER_CURVE_SIZE = 1024


def _transfer_curve(input_transfer: str) -> NDArray[np.float32] | None:
    """Encoded HDR -> SDR curve for ffmpeg's lut1d, or None for SDR input."""
    decode = {"hlg": transfer_from_hlg, "pq": transfer_from_pq}.get(input_transfer)
    if decode is None:
        return None
    return to_sdr(decode(np.linspace(0.0, 1.0, _TRANSFER_CURVE_SIZE)))


def _cube_text(table: NDArray[np.float32]) -> str:
    """Serialise a (N, N, N, 3) table as a .cube file body (red index fastest)."""
    rows = [f"LUT_3D_SIZE {table.shape[0]}"]
    rows.extend(" ".join(f"{value:.6f}" for value in entry) for entry in table.reshape(-1, 3))
    return "\n".join(rows) + "\n"


def _cube1d_text(curve: NDArray[np.float32]) -> str:
    """Serialise one per-channel curve as a 1D .cube file body."""
    rows = [f"LUT_1D_SIZE {curve.size}"]
    rows.extend(f"{value:.6f} {value:.6f} {value:.6f}" for value in curve)
    return "\n".join(rows) + "\n"


def apply_lut(
    input_path: str | Path,
    lut_path: str | Path,
    output_path: str | Path,
    input_transfer: str = "sdr",
) -> dict[str, Any]:
    """Apply a .cube/.ctf/.clf LUT via ffmpeg's lut3d filter. Returns status dict.

    ``input_transfer`` declares the input signal: ``"sdr"`` (default), ``"hlg"``
    or ``"pq"``. HDR input is decoded to linear light and mapped back to SDR with
    the transfer helpers in :mod:`vicp.core.media.lut` (as a 1D lut1d curve)
    before the SDR LUT is applied; the default issues exactly the same ffmpeg
    command as before.
    """
    if input_transfer not in INPUT_TRANSFERS:
        raise ValueError(f"input_transfer must be one of {INPUT_TRANSFERS}, got {input_transfer!r}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return {"ok": False, "error": "ffmpeg not found"}
    if not Path(lut_path).exists():
        return {"ok": False, "error": f"lut not found: {lut_path}"}
    with tempfile.TemporaryDirectory(prefix="vicp-lut-") as tmp:
        try:
            lut_file = str(lut_path)
            if detect_format(lut_path) != "cube":
                parsed = load_lut(lut_path)
                if parsed is None:
                    return {"ok": False, "error": f"invalid lut: {lut_path}"}
                converted = Path(tmp) / "lut.cube"
                converted.write_text(_cube_text(parsed["table"]), encoding="utf-8")
                lut_file = str(converted)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        filters: list[str] = []
        curve = _transfer_curve(input_transfer)
        if curve is not None:
            curve_file = Path(tmp) / f"{input_transfer}-to-sdr.cube"
            curve_file.write_text(_cube1d_text(curve), encoding="utf-8")
            filters.append(f"lut1d='{curve_file}'")
        filters.append(f"lut3d='{lut_file}'")
        try:
            out = subprocess.run(
                [ffmpeg, "-y", "-i", str(input_path), "-vf", ",".join(filters), str(output_path)],
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            return {"ok": out.returncode == 0, "returncode": out.returncode, "stderr": (out.stderr or "")[-500:]}
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": str(exc)}
