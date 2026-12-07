"""Enhancement tools: upscale, background removal, face restore.

Offline-first: uses Pillow for basic operations; upgrades to Real-ESRGAN/rembg/
CodeFormer/GFPGAN when installed. No API keys required.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from PIL import Image

from vicp.core.enhance.onnx_runner import ENHANCE_MODELS, onnx_available, run_onnx

__all__ = [
    "ENHANCE_MODELS",
    "available_models",
    "available_tools",
    "model_info",
    "remove_background",
    "restore_face",
    "upscale",
]


def available_models() -> list[str]:
    """Return the ONNX enhancement model names known to the runner."""
    from vicp.core.enhance.onnx_runner import available_models as _available

    return _available()


def model_info(name: str) -> dict[str, Any] | None:
    """Return metadata for a known ONNX enhancement model."""
    from vicp.core.enhance.onnx_runner import model_info as _info

    return _info(name)


def available_tools() -> dict[str, bool]:
    return {
        "realesrgan": importlib.util.find_spec("realesrgan") is not None,
        "rembg": importlib.util.find_spec("rembg") is not None,
        "codeformer": importlib.util.find_spec("codeformer") is not None,
        "gfpgan": importlib.util.find_spec("gfpgan") is not None,
        "pillow": True,
        "onnxruntime": onnx_available(),
        "hf_hub": importlib.util.find_spec("huggingface_hub") is not None,
    }


def upscale(path: str, scale: int = 2, output: str | None = None) -> dict[str, Any]:
    """Upscale an image. Uses Real-ESRGAN if available, else Lanczos (Pillow)."""
    src = Path(path)
    if not src.exists():
        return {"ok": False, "error": f"file not found: {path}"}
    try:
        img = Image.open(src).convert("RGB")
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    new_size = (img.width * scale, img.height * scale)
    out_img: Image.Image | None = None
    if onnx_available():
        key = f"realesrgan_x{scale}" if f"realesrgan_x{scale}" in ENHANCE_MODELS else "realesrgan_x2"
        out_img = run_onnx(img, ENHANCE_MODELS[key], src.parent)
        if out_img is not None:
            out_img = out_img.resize(new_size, Image.Resampling.LANCZOS)
    if out_img is None:
        out_img = img.resize(new_size, Image.Resampling.LANCZOS)
    dest = Path(output) if output else src.with_name(src.stem + f"_x{scale}" + src.suffix)
    out_img.save(dest)
    return {"ok": True, "tool": "pillow-lanczos", "path": str(dest), "scale": scale, "size": list(new_size)}


def remove_background(path: str, output: str | None = None, threshold: int = 230) -> dict[str, Any]:
    """Remove background. Uses rembg if available, else simple luminance keying."""
    src = Path(path)
    if not src.exists():
        return {"ok": False, "error": f"file not found: {path}"}
    try:
        img = Image.open(src).convert("RGBA")
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    if onnx_available():
        mask_img = run_onnx(img, ENHANCE_MODELS["u2net"], src.parent)
        if mask_img is not None:
            mask = mask_img.convert("L").resize(img.size, Image.Resampling.BILINEAR)
            img.putalpha(mask)
            dest = Path(output) if output else src.with_name(src.stem + "_nobg.png")
            img.save(dest)
            return {"ok": True, "tool": "onnx-u2net", "path": str(dest)}
    # Simple luminance-based keying: make near-white pixels transparent
    data = list(img.getdata())
    new_data: list[tuple[int, int, int, int]] = []
    for item in data:
        r, g, b, _a = item
        if r >= threshold and g >= threshold and b >= threshold:
            new_data.append((r, g, b, 0))
        else:
            new_data.append(item)
    img.putdata(new_data)
    dest = Path(output) if output else src.with_name(src.stem + "_nobg.png")
    img.save(dest)
    return {"ok": True, "tool": "pillow-keying", "path": str(dest)}


def restore_face(path: str, output: str | None = None) -> dict[str, Any]:
    """Restore/enhance face. Uses CodeFormer/GFPGAN if available, else sharpen."""
    src = Path(path)
    if not src.exists():
        return {"ok": False, "error": f"file not found: {path}"}
    try:
        img = Image.open(src).convert("RGB")
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    if onnx_available():
        restored = run_onnx(img, ENHANCE_MODELS["gfpgan"], src.parent)
        if restored is not None:
            dest = Path(output) if output else src.with_name(src.stem + "_restored.png")
            restored.save(dest)
            return {"ok": True, "tool": "onnx-gfpgan", "path": str(dest)}
    # Fallback: unsharp mask
    from PIL import ImageFilter

    out_img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    dest = Path(output) if output else src.with_name(src.stem + "_sharpened.png")
    out_img.save(dest)
    return {"ok": True, "tool": "pillow-unsharp", "path": str(dest)}
