"""ONNX-based enhancement model runner with HuggingFace model download.

Fully offline after the first download. Models are cached under the configured
data directory; if huggingface_hub or onnxruntime are missing, callers fall
back to Pillow.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def onnx_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def hf_available() -> bool:
    return importlib.util.find_spec("huggingface_hub") is not None


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    filename: str
    scale: int = 1
    input_size: int | None = None
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)


# Small, widely mirrored ONNX models. Downloads happen once and are cached.
# The three matting models are interchangeable for background removal: u2netp is
# the fast small variant, u2net the default, isnet the high-quality one.
ENHANCE_MODELS: dict[str, ModelSpec] = {
    "realesrgan_x2": ModelSpec("realesrgan_x2", "Xenova/Real-ESRGAN-x2", "onnx/model.onnx", scale=2),
    "realesrgan_x4": ModelSpec("realesrgan_x4", "Xenova/Real-ESRGAN-x4", "onnx/model.onnx", scale=4),
    "u2net": ModelSpec("u2net", "Xenova/u2net", "onnx/model.onnx", scale=1, input_size=320),
    "u2netp": ModelSpec("u2netp", "Heliosoph/u2net-onnx", "u2netp.onnx", scale=1, input_size=320),
    # IS-Net expects (pixel / 255 - 0.5), hence the 0.5 mean with a unit std.
    "isnet": ModelSpec(
        "isnet",
        "Ko033/isnet-general-use-onnx",
        "onnx/model.onnx",
        scale=1,
        input_size=1024,
        mean=(0.5, 0.5, 0.5),
    ),
    "gfpgan": ModelSpec("gfpgan", "Xenova/gfpgan", "onnx/model.onnx", scale=1, input_size=512),
}


def model_path(spec: ModelSpec, cache_dir: str | Path) -> Path:
    """Resolve (and optionally download) the ONNX model file.

    Downloads are opt-in via ``VICP_ENHANCE_AUTO_DOWNLOAD=1`` so tests and
    offline runs never block on network access.
    """
    import os

    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    local = root / spec.name / Path(spec.filename).name
    if local.exists():
        return local
    if not hf_available() or os.environ.get("VICP_ENHANCE_AUTO_DOWNLOAD") != "1":
        return local
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=spec.repo_id, filename=spec.filename, cache_dir=str(root / spec.name))
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(Path(downloaded).read_bytes())
    return local


def run_onnx(image: Image.Image, spec: ModelSpec, cache_dir: str | Path) -> Image.Image | None:
    """Run a model on an image. Returns None if the model cannot be loaded."""
    if not onnx_available():
        return None
    path = model_path(spec, cache_dir)
    if not path.exists():
        return None
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        img = image.convert("RGB")
        w, h = img.size
        target = spec.input_size or 0
        if target:
            img = img.resize((target, target), Image.Resampling.BILINEAR)
        arr: np.ndarray[Any, Any] = np.asarray(img).astype(np.float32) / 255.0
        arr = (arr - np.array(spec.mean, dtype=np.float32)) / np.array(spec.std, dtype=np.float32)
        tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
        raw = sess.run(None, {inp.name: tensor})[0]
        out: np.ndarray[Any, Any] = np.squeeze(raw).astype(np.float32)
        if out.ndim == 3 and out.shape[0] in (1, 3):
            out = np.transpose(out, (1, 2, 0))
        out = np.clip(out, 0.0, 1.0)
        result = Image.fromarray((out * 255.0).astype(np.uint8))
        if spec.scale > 1:
            result = result.resize((w * spec.scale, h * spec.scale), Image.Resampling.LANCZOS)
        return result
    except Exception:  # pragma: no cover - optional heavy dep
        return None


def available_models() -> list[str]:
    return sorted(ENHANCE_MODELS)


def model_info(name: str) -> dict[str, Any] | None:
    spec = ENHANCE_MODELS.get(name)
    if spec is None:
        return None
    return {"name": spec.name, "repo_id": spec.repo_id, "filename": spec.filename, "scale": spec.scale}
