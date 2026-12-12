"""Enhancement tools: upscale, background removal, face restore.

Offline-first: uses Pillow for basic operations; upgrades to Real-ESRGAN/rembg/
CodeFormer/GFPGAN when installed. No API keys required.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any, cast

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
        # spandrel needs torch to run a loaded model; either one alone is unusable.
        "spandrel": importlib.util.find_spec("spandrel") is not None and importlib.util.find_spec("torch") is not None,
        "pillow": True,
        "onnxruntime": onnx_available(),
        "hf_hub": importlib.util.find_spec("huggingface_hub") is not None,
    }


def _optional_module(name: str) -> Any | None:
    """Import an optional backend, returning None when it is not installed."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _try_rembg(img: Image.Image) -> Image.Image | None:
    """Background removal with rembg when installed; never raises."""
    rembg = _optional_module("rembg")
    if rembg is None:
        return None
    try:
        out = rembg.remove(img)
    except Exception:
        return None
    return out if isinstance(out, Image.Image) else None


def _try_realesrgan(img: Image.Image, weights: str | None, scale: int) -> Image.Image | None:
    """Upscale with Real-ESRGAN when installed and ``weights`` is given; never raises.

    RealESRGANer requires a loaded torch model (``model=``) and consumes BGR
    ndarrays (it converts BGR->RGB internally), so both are handled here.
    """
    if weights is None:
        return None
    realesrgan = _optional_module("realesrgan")
    arch = _optional_module("basicsr.archs.rrdbnet_arch")
    if realesrgan is None or arch is None:
        return None
    try:
        import numpy as np

        model = arch.RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)
        upsampler = realesrgan.RealESRGANer(scale=scale, model_path=weights, model=model)
        bgr = np.asarray(img.convert("RGB"))[:, :, ::-1]  # RGB -> BGR
        out, _ = upsampler.enhance(bgr, outscale=scale)
        return Image.fromarray(np.ascontiguousarray(np.asarray(out)[:, :, ::-1]))  # BGR -> RGB
    except Exception:
        return None


def _try_gfpgan(img: Image.Image, weights: str | None) -> Image.Image | None:
    """Face restore with GFPGAN when installed and ``weights`` is given; never raises."""
    if weights is None:
        return None
    gfpgan = _optional_module("gfpgan")
    if gfpgan is None:
        return None
    try:
        import numpy as np

        # GFPGAN (facexlib/cv2 based) reads and returns BGR ndarrays, not PIL.
        restorer = gfpgan.GFPGANer(model_path=weights, upscale=1)
        bgr = np.asarray(img.convert("RGB"))[:, :, ::-1]
        _cropped, _restored, pasted = restorer.enhance(bgr, has_aligned=False, only_center_face=False, paste_back=True)
        if pasted is None:  # no face detected
            return None
        out = np.asarray(pasted)
        if out.ndim != 3 or out.shape[-1] != 3:
            return None
        return Image.fromarray(np.ascontiguousarray(out[:, :, ::-1]))
    except Exception:
        return None


def _upscale_spandrel(img: Image.Image, weights: str, scale: int) -> Image.Image:  # pragma: no cover
    """Upscale ``img`` with a spandrel model loaded from ``weights``.

    Raises whatever the optional stack raises (missing torch/spandrel, unreadable
    weights, OOM, unsupported architecture); :func:`upscale` catches it and falls
    back, so this helper stays a thin seam over the real inference call.
    """
    import numpy as np

    # Dynamic imports (house pattern, see engines.models.optional): torch/spandrel
    # are heavy ``ai``-extra deps, so a top-level import would slow -- or, on a
    # Pillow-only install, break -- ``import vicp.core.enhance``. Importing here
    # also keeps mypy strict green where they are not installed, and a missing
    # dep surfaces as ImportError for upscale() to record.
    torch = importlib.import_module("torch")
    spandrel = importlib.import_module("spandrel")
    model = spandrel.ModelLoader().load_from_file(weights)
    model.eval()
    # CHW float32 in 0..1 via numpy: spandrel/torchvision conventions without
    # taking a torchvision dependency (not in the ai extra). .copy() makes the
    # transposed array contiguous for torch.from_numpy.
    arr: np.ndarray[Any, Any] = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())
    with torch.no_grad():  # inference only: no autograd graph to retain/pin memory
        out = model(tensor)
    out_arr: np.ndarray[Any, Any] = out.detach().cpu().numpy()
    # Tolerate wrappers that keep a batch dim (NCHW) or emit one channel.
    if out_arr.ndim == 4:
        out_arr = np.squeeze(out_arr, axis=0)
    if out_arr.ndim == 3 and out_arr.shape[0] in (1, 3):
        out_arr = np.transpose(out_arr, (1, 2, 0))
    if out_arr.ndim == 3 and out_arr.shape[-1] == 1:
        out_arr = out_arr[:, :, 0]
    result = Image.fromarray((np.clip(out_arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    if result.mode != "RGB":
        result = result.convert("RGB")
    # The weights' architecture scale (often x4) may differ from the caller's:
    # Lanczos to the exact requested size keeps upscale()'s size contract.
    exact_size = (img.width * scale, img.height * scale)
    if result.size != exact_size:
        result = result.resize(exact_size, Image.Resampling.LANCZOS)
    return result


def upscale(path: str, scale: int = 2, output: str | None = None, weights: str | None = None) -> dict[str, Any]:
    """Upscale an image.

    Tries spandrel first when ``weights`` is given (vicp ships no weights and
    spandrel's architecture detection needs a file), then ONNX Real-ESRGAN if a
    model is cached, else Lanczos (Pillow). A spandrel failure never fails the
    tool: it falls through and reports ``spandrel_error`` for observability.
    """
    if not 1 <= scale <= 8:
        return {"ok": False, "error": "scale must be in 1..8"}
    src = Path(path)
    if not src.exists():
        return {"ok": False, "error": f"file not found: {path}"}
    try:
        img = Image.open(src).convert("RGB")
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    new_size = (img.width * scale, img.height * scale)
    out_img: Image.Image | None = None
    tool = "pillow-lanczos"
    spandrel_error: str | None = None
    if weights is not None:
        # Attempted unconditionally (not find_spec-gated) so missing deps surface
        # through the same recorded-error path as a bad weights file/OOM; the
        # helper's lazy imports are that probe. No weights -> no attempt at all.
        try:
            out_img = _upscale_spandrel(img, weights, scale)
            tool = "spandrel"  # pragma: no cover - only reached on real spandrel success
        except Exception as exc:
            spandrel_error = str(exc)[:200] or type(exc).__name__
    if out_img is None:
        out_img = _try_realesrgan(img, weights, scale)
        if out_img is not None:
            tool = "realesrgan"
            out_img = out_img.resize(new_size, Image.Resampling.LANCZOS)
    if out_img is None and onnx_available():
        key = f"realesrgan_x{scale}" if f"realesrgan_x{scale}" in ENHANCE_MODELS else "realesrgan_x2"
        out_img = run_onnx(img, ENHANCE_MODELS[key], src.parent)
        if out_img is not None:
            tool = f"onnx-{key}"
            out_img = out_img.resize(new_size, Image.Resampling.LANCZOS)
    if out_img is None:
        out_img = img.resize(new_size, Image.Resampling.LANCZOS)
    dest = Path(output) if output else src.with_name(src.stem + f"_x{scale}" + src.suffix)
    out_img.save(dest)
    result: dict[str, Any] = {"ok": True, "tool": tool, "path": str(dest), "scale": scale, "size": list(new_size)}
    if spandrel_error is not None:
        result["spandrel_error"] = spandrel_error
    return result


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
    rembg_img = _try_rembg(img)
    if rembg_img is not None:
        dest = Path(output) if output else src.with_name(src.stem + "_nobg.png")
        rembg_img.save(dest)
        return {"ok": True, "tool": "rembg", "path": str(dest)}
    # Simple luminance-based keying: make near-white pixels transparent
    data = cast(list[tuple[int, int, int, int]], img.get_flattened_data())  # getdata() deprecated in Pillow 13+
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


def restore_face(path: str, output: str | None = None, weights: str | None = None) -> dict[str, Any]:
    """Restore/enhance a face.

    Tries ONNX GFPGAN when a model is cached, then GFPGAN when installed and
    ``weights`` points at a model file, else an unsharp mask.
    """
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
            restored = restored.resize(img.size, Image.Resampling.LANCZOS)  # ONNX runs at 512x512
            dest = Path(output) if output else src.with_name(src.stem + "_restored.png")
            restored.save(dest)
            return {"ok": True, "tool": "onnx-gfpgan", "path": str(dest)}
    gfpgan_img = _try_gfpgan(img, weights)
    if gfpgan_img is not None:
        dest = Path(output) if output else src.with_name(src.stem + "_restored.png")
        gfpgan_img.save(dest)
        return {"ok": True, "tool": "gfpgan", "path": str(dest)}
    # Fallback: unsharp mask
    from PIL import ImageFilter

    out_img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    dest = Path(output) if output else src.with_name(src.stem + "_sharpened.png")
    out_img.save(dest)
    return {"ok": True, "tool": "pillow-unsharp", "path": str(dest)}
