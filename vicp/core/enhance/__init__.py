"""Enhancement tools: upscale, background removal, face restore.

Offline-first: uses Pillow for basic operations; upgrades to Real-ESRGAN/rembg/
CodeFormer/GFPGAN when installed. No API keys required.
"""

from __future__ import annotations

import importlib.util
from enum import StrEnum
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

from vicp.core.enhance.onnx_runner import ENHANCE_MODELS, ModelSpec, onnx_available, run_onnx

__all__ = [
    "ENHANCE_MODELS",
    "MattingQuality",
    "available_models",
    "available_tools",
    "model_info",
    "plan_matting",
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


class MattingQuality(StrEnum):
    """How much effort background removal spends on the alpha matte."""

    FAST = "fast"
    HIGH = "high"
    ULTRA = "ultra"


# The documented quality -> matting mapping. Keep in sync with plan_matting.
_MATTING_PLANS: dict[MattingQuality, dict[str, Any]] = {
    MattingQuality.FAST: {
        "model": "u2netp",
        "refine_edges": False,
        "feather_px": 0,
        "describe": "u2netp (small U2-Net), no refinement: fastest, preview-quality cutout",
    },
    MattingQuality.HIGH: {
        "model": "u2net",
        "refine_edges": False,
        "feather_px": 1,
        "describe": "u2net with a 1 px alpha feather: the default balance of speed and edges",
    },
    MattingQuality.ULTRA: {
        "model": "isnet",
        "refine_edges": True,
        "feather_px": 1,
        "describe": "IS-Net with edge refinement and a 1 px feather: slowest, cleanest cutout",
    },
}

# When the planned model is not on disk, try the next best matting model.
_MATTING_FALLBACKS: dict[str, tuple[str, ...]] = {
    "isnet": ("isnet", "u2net", "u2netp"),
    "u2net": ("u2net", "u2netp"),
    "u2netp": ("u2netp", "u2net"),
}


def plan_matting(quality: MattingQuality = MattingQuality.HIGH) -> dict[str, Any]:
    """Return the matting plan for a quality mode.

    The mapping is:

    - ``FAST``: ``u2netp`` (the small U2-Net), no edge refinement, no feather.
    - ``HIGH``: ``u2net``, no edge refinement, a light 1 px alpha feather.
    - ``ULTRA``: ``isnet`` (IS-Net general use), edge refinement, a 1 px feather.

    ``remove_background`` walks a fallback chain when the planned ONNX model is
    not cached: ``isnet -> u2net -> u2netp``, ``u2net -> u2netp`` and
    ``u2netp -> u2net``.

    Raises:
        ValueError: if ``quality`` is not a :class:`MattingQuality`.
    """
    try:
        mode = MattingQuality(quality)
    except ValueError as exc:
        valid = ", ".join(q.value for q in MattingQuality)
        raise ValueError(f"unknown matting quality {quality!r}; expected one of: {valid}") from exc
    return dict(_MATTING_PLANS[mode])


def _local_model_file(spec: ModelSpec, cache_dir: Path) -> Path:
    """Where the runner looks for a cached model, without creating anything."""
    return cache_dir / spec.name / Path(spec.filename).name


def _matting_model_chain(primary: str, cache_dir: Path) -> list[str]:
    """Order the planned matting model and its fallbacks, preferring cached ones."""
    chain = _MATTING_FALLBACKS.get(primary, (primary,))
    ready = [
        name
        for name in chain
        if (spec := ENHANCE_MODELS.get(name)) is not None and _local_model_file(spec, cache_dir).exists()
    ]
    if ready:
        return ready
    # Nothing cached yet: try the planned model so opt-in auto-download can fetch it.
    return [primary] if primary in ENHANCE_MODELS else []


def _refine_alpha(alpha: Image.Image, plan: dict[str, Any]) -> Image.Image:
    """Polish a raw matte with PIL according to a matting plan."""
    out = alpha.convert("L")
    if plan["refine_edges"]:
        # Drop the low-confidence halo, solidify the core, then despeckle.
        out = out.point(lambda v: 0 if v < 16 else 255 if v > 240 else v)
        out = out.filter(ImageFilter.MedianFilter(3))
    feather = int(plan["feather_px"])
    if feather > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius=feather))
    return out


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


def remove_background(
    path: str,
    output: str | None = None,
    threshold: int = 230,
    quality: MattingQuality = MattingQuality.HIGH,
) -> dict[str, Any]:
    """Remove the background, choosing how much effort goes into the matte.

    ``quality`` selects a plan from :func:`plan_matting`:

    - ``FAST`` runs the small ``u2netp`` model with no alpha refinement.
    - ``HIGH`` (the default) runs ``u2net`` and feathers the alpha by 1 px.
    - ``ULTRA`` runs ``isnet`` when available, refines the edges and feathers 1 px.

    The planned ONNX model is used when it is cached, otherwise the next
    available matting model is tried. If no ONNX model can run, luminance
    keying produces the initial alpha and the plan's post-processing is still
    applied with PIL.

    Backward compatibility: for the default, the model, ``tool`` id and output
    naming are unchanged, but the alpha now gets the plan's 1 px feather instead
    of being used raw. u2net already emits a soft matte, so the feather only
    smooths the outermost ramp: it changes pixel values, not the cutout's shape,
    and it cannot be dropped while ``HIGH`` keeps its documented light feather.
    """
    plan = plan_matting(quality)
    src = Path(path)
    if not src.exists():
        return {"ok": False, "error": f"file not found: {path}"}
    try:
        img = Image.open(src).convert("RGBA")
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    if onnx_available():
        for name in _matting_model_chain(str(plan["model"]), src.parent):
            mask_img = run_onnx(img, ENHANCE_MODELS[name], src.parent)
            if mask_img is None:
                continue
            mask = mask_img.convert("L").resize(img.size, Image.Resampling.BILINEAR)
            img.putalpha(_refine_alpha(mask, plan))
            dest = Path(output) if output else src.with_name(src.stem + "_nobg.png")
            img.save(dest)
            return {"ok": True, "tool": f"onnx-{name}", "path": str(dest)}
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
    img.putalpha(_refine_alpha(img.getchannel("A"), plan))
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
