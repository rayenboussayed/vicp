"""Color transform (LUT) loading and application.

Supports ``.cube`` (3D ASCII), Resolve ``.ctf`` (Color Transform Format) and
Common LUT Format ``.clf`` files. XML LUTs are read for their ``LUT1D`` /
``LUT3D`` nodes and normalized into the same ``{size, table}`` representation
:func:`load_cube` returns, so :func:`apply_cube` works on all three formats.
``Matrix``, ``Range`` and ``ColorCorrection`` nodes are not evaluated, and a
``LUT1D`` is expanded into the equivalent separable 3D grid (resampled to at
most 65 points per axis).

The HDR helpers convert between encoded HDR signals and linear light so HDR
footage can be fed to an SDR LUT chain: :func:`transfer_from_hlg` and
:func:`transfer_from_pq` decode to linear light, and :func:`to_sdr` re-encodes
as SDR BT.709.

Application is pure numpy; no heavy deps.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

# Extension -> format; content sniffing covers files with any other suffix.
LUT_EXTENSIONS: dict[str, str] = {".cube": "cube", ".ctf": "ctf", ".clf": "clf"}
_MAX_1D_GRID = 65


def detect_format(path_or_text: str | Path) -> str:
    """Return ``"cube"``, ``"ctf"`` or ``"clf"`` for a LUT path or LUT text.

    The file extension decides when it is one of the known LUT extensions;
    otherwise the content is sniffed (XML with ``ColorCorrection`` bothers is a
    Resolve CTF, other LUT XML is CLF, ``LUT_*_SIZE`` means a cube LUT).
    Raises ``ValueError`` when neither the extension nor the content matches.
    """
    value = str(path_or_text)
    suffix = Path(value).suffix.lower()
    if suffix in LUT_EXTENSIONS:
        return LUT_EXTENSIONS[suffix]
    path = Path(value)
    content = value
    try:
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:  # long XML text is not a usable path
        pass
    head = content.lstrip("\ufeff \t\r\n")[:4096]
    if head.startswith("<") or "<ProcessList" in head:
        # CTF is Resolve's ProcessList superset; the color-correction nodes are
        # the only reliable marker, plain LUT XML is treated as CLF.
        if "<ColorCorrection" in content or "<SOPNode" in content or "<SatNode" in content:
            return "ctf"
        return "clf"
    upper = head.upper()
    if "LUT_3D_SIZE" in upper or "LUT_1D_SIZE" in upper:
        return "cube"
    raise ValueError(f"unrecognized LUT format (expected .cube, .ctf or .clf): {value[:60]!r}")


def load_cube(path: str | Path) -> dict[str, Any] | None:
    """Parse a .cube LUT. Returns {size, table (N,N,N,3 float32)} or None."""
    p = Path(path)
    if not p.is_file():
        return None
    size = 0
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
            if low.startswith("title") or low.startswith("domain_"):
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
    arr = np.asarray(table, dtype=np.float32).reshape(size, size, size, 3)
    return {"size": size, "table": arr}


def load_ctf(path: str | Path) -> dict[str, Any] | None:
    """Parse the LUT nodes of a Resolve .ctf file into {size, table}; None if missing.

    Raises ``ValueError`` for malformed XML or LUT data.
    """
    return _load_xml_lut(path)


def load_clf(path: str | Path) -> dict[str, Any] | None:
    """Parse the LUT nodes of a Common LUT Format .clf file into {size, table}; None if missing.

    Raises ``ValueError`` for malformed XML or LUT data.
    """
    return _load_xml_lut(path)


def load_lut(path: str | Path) -> dict[str, Any] | None:
    """Load any supported LUT (.cube/.ctf/.clf) into {size, table}; None when invalid."""
    try:
        fmt = detect_format(path)
    except ValueError:
        return None
    if fmt == "cube":
        return load_cube(path)
    return load_ctf(path) if fmt == "ctf" else load_clf(path)


def _load_xml_lut(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return _parse_xml_lut(text)


def _local_name(element: ET.Element) -> str:
    """Element tag without its XML namespace (``{ns}LUT1D`` -> ``LUT1D``)."""
    tag = element.tag
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _bit_depth_scale(spec: str | None) -> float:
    """Largest code value for a CTF/CLF bit depth: 1023 for ``10i``, 1.0 for ``32f``/``nop``."""
    if spec is None or spec == "nop":
        return 1.0
    digits, kind = spec[:-1], spec[-1:].lower()
    if digits.isdigit() and kind == "i":
        return float(2 ** int(digits) - 1)
    if digits.isdigit() and kind == "f":
        return 1.0
    raise ValueError(f"unsupported LUT bit depth {spec!r} (expected e.g. 10i, 16i or 32f)")


def _parse_xml_lut(text: str) -> dict[str, Any] | None:
    """LUT1D/LUT3D nodes of a ProcessList, composed in document order."""
    upper = text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise ValueError("invalid LUT XML: DTDs and entity declarations are not supported")
    try:
        # DTDs and entities are rejected above, so ElementTree cannot be made to expand anything.
        root = ET.fromstring(text)  # noqa: S314
    except ET.ParseError as exc:
        raise ValueError(f"invalid LUT XML: {exc}") from exc
    table: NDArray[np.float32] | None = None
    for element in root.iter():
        name = _local_name(element)
        if name not in {"LUT1D", "LUT3D"}:
            continue
        node_table = _parse_lut_element(element, name)
        table = node_table if table is None else _compose_tables(table, node_table)
    if table is None:
        return None
    return {"size": int(table.shape[0]), "table": table}


def _parse_lut_element(element: ET.Element, name: str) -> NDArray[np.float32]:
    """One LUT1D/LUT3D node as a normalized 3D table."""
    # The input domain spans the whole code range, which we normalize to [0, 1]
    # by construction; only the output scale has to be undone on the table.
    _bit_depth_scale(element.get("inBitDepth"))
    out_scale = _bit_depth_scale(element.get("outBitDepth"))
    array = next((child for child in element if _local_name(child) == "Array"), None)
    if array is None or not (array.text or "").strip():
        raise ValueError(f"{name} has no Array data")
    dims_text = array.get("dim") or ""
    try:
        dims = [int(part) for part in dims_text.split()]
    except ValueError as exc:
        raise ValueError(f"{name} Array has an invalid dim attribute: {dims_text!r}") from exc
    try:
        values = np.array((array.text or "").split(), dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"{name} Array data is not numeric: {exc}") from exc
    if int(np.prod(dims)) != values.size:
        raise ValueError(f"{name} Array dim {dims_text!r} does not match {values.size} values")
    values = values / out_scale
    if name == "LUT1D":
        if len(dims) != 2 or dims[1] != 3 or dims[0] < 2:
            raise ValueError(f"LUT1D Array dim must be 'N 3' with N >= 2, got {dims_text!r}")
        return _lut1d_to_table(values.reshape(dims[0], 3))
    if len(dims) != 4 or dims[3] != 3 or dims[0] < 2 or dims[1] != dims[0] or dims[2] != dims[0]:
        raise ValueError(f"LUT3D Array dim must be 'N N N 3' with N >= 2, got {dims_text!r}")
    size = dims[0]
    return np.asarray(values.reshape(size, size, size, 3), dtype=np.float32)


def _lut1d_to_table(curves: NDArray[np.float64]) -> NDArray[np.float32]:
    """Expand per-channel 1D curves into the separable 3D table the cube path uses.

    The grid follows the .cube data order (red index fastest), so the result is
    interchangeable with an equivalent 3D LUT.
    """
    count = int(curves.shape[0])
    size = min(count, _MAX_1D_GRID)
    if size != count:
        src = np.linspace(0.0, 1.0, count)
        dst = np.linspace(0.0, 1.0, size)
        curves = np.stack([np.interp(dst, src, curves[:, channel]) for channel in range(3)], axis=1)
    index = np.arange(size)
    b_idx, g_idx, r_idx = np.meshgrid(index, index, index, indexing="ij")
    table = np.stack([curves[r_idx, 0], curves[g_idx, 1], curves[b_idx, 2]], axis=-1)
    return np.asarray(table, dtype=np.float32)


def _compose_tables(inner: NDArray[np.float32], outer: NDArray[np.float32]) -> NDArray[np.float32]:
    """Table that applies ``inner`` and then ``outer``, sampled on outer's grid."""
    size = int(outer.shape[0])
    axis = np.linspace(0.0, 1.0, size)
    b_idx, g_idx, r_idx = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r_idx, g_idx, b_idx], axis=-1)
    return np.asarray(_sample_table(outer, _sample_table(inner, grid)), dtype=np.float32)


def _sample_table(table: NDArray[np.float32], rgb: NDArray[np.floating]) -> NDArray[np.float64]:
    """Trilinear lookup of ``rgb`` (..., 3) in ``table`` (N, N, N, 3).

    ``table`` follows the .cube data order - red index fastest - so it is
    indexed as ``table[b][g][r]``. Indexing it as ``[r][g][b]`` would swap the
    red and blue channels (an identity LUT must return its input).
    """
    size = int(table.shape[0])
    scaled = np.clip(rgb, 0.0, 1.0) * (size - 1)
    lo = np.floor(scaled).astype(np.int64)
    hi = np.clip(lo + 1, 0, size - 1)
    frac = scaled - lo
    r0, g0, b0 = lo[..., 0], lo[..., 1], lo[..., 2]
    r1, g1, b1 = hi[..., 0], hi[..., 1], hi[..., 2]
    fr, fg, fb = frac[..., 0], frac[..., 1], frac[..., 2]
    c000 = table[b0, g0, r0]
    c100 = table[b0, g0, r1]
    c010 = table[b0, g1, r0]
    c110 = table[b0, g1, r1]
    c001 = table[b1, g0, r0]
    c101 = table[b1, g0, r1]
    c011 = table[b1, g1, r0]
    c111 = table[b1, g1, r1]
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
    return np.asarray(out, dtype=np.float64)


def apply_cube(img: Image.Image, lut: dict[str, Any]) -> Image.Image:
    """Apply a 3D LUT table to an RGB/RGBA image via trilinear interpolation."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    out = np.clip(_sample_table(lut["table"], arr) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


# --- HDR transfers -------------------------------------------------------------------------------
# HLG (BT.2100 / ARIB STD-B67) inverse OETF constants.
_HLG_A = 0.17883277
_HLG_B = 0.28466892
_HLG_C = 0.55991073
# ST 2084 (PQ) EOTF constants.
_PQ_M1 = 2610.0 / 16384.0
_PQ_M2 = 2523.0 / 4096.0 * 128.0
_PQ_C1 = 3424.0 / 4096.0
_PQ_C2 = 2413.0 / 4096.0 * 32.0
_PQ_C3 = 2392.0 / 4096.0 * 32.0


def transfer_from_hlg(encoded: NDArray[np.floating]) -> NDArray[np.float32]:
    """Decode BT.2100 HLG to scene-linear light in [0, 1] (inverse OETF).

    0.0 -> 0.0, 0.5 -> 1/12, 1.0 -> 1.0. Values outside [0, 1] are clipped so the
    endpoints stay exact.
    """
    x = np.clip(np.asarray(encoded, dtype=np.float64), 0.0, 1.0)
    low = x * x / 3.0
    high = (np.exp((x - _HLG_C) / _HLG_A) + _HLG_B) / 12.0
    return np.asarray(np.clip(np.where(x <= 0.5, low, high), 0.0, 1.0), dtype=np.float32)


def transfer_from_pq(encoded: NDArray[np.floating]) -> NDArray[np.float32]:
    """Decode SMPTE ST 2084 (PQ) to display-linear light in [0, 1].

    Follows the ST 2084 EOTF, so 1.0 is 10 000 cd/m^2; 0.0 -> 0.0 and
    1.0 -> 1.0 exactly. Values outside [0, 1] are clipped.
    """
    x = np.clip(np.asarray(encoded, dtype=np.float64), 0.0, 1.0)
    p = np.power(x, 1.0 / _PQ_M2)
    num = np.maximum(p - _PQ_C1, 0.0)
    den = _PQ_C2 - _PQ_C3 * p
    return np.asarray(np.clip(np.power(num / den, 1.0 / _PQ_M1), 0.0, 1.0), dtype=np.float32)


def to_sdr(linear: NDArray[np.floating]) -> NDArray[np.float32]:
    """Encode linear light as SDR BT.709 values in [0, 1] (the output side of the HDR path).

    Highlights above 1.0 are clipped, so HDR detail over SDR white is lost; the
    curve is the BT.709 OETF, hence 0.0 -> 0.0 and 1.0 -> 1.0.
    """
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.asarray(np.where(x < 0.018, 4.5 * x, 1.099 * np.power(x, 0.45) - 0.099), dtype=np.float32)
