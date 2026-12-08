"""Embedder protocol and the optional CLIP implementation for corpus search.

The CLIP model is loaded lazily on the first embedding call, following the same
optional-dependency probe as :mod:`vicp.core.local_ai`: torch/open_clip/transformers
are never imported at module import time, so the corpus works without them.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any, Protocol

from vicp.core.local_ai import LocalAI, transformers_available

__all__ = ["ClipEmbedder", "Embedder", "cosine", "normalize"]

_OPEN_CLIP_MODEL = "ViT-B-32"
_OPEN_CLIP_PRETRAINED = "openai"
_HF_CLIP_MODEL = "openai/clip-vit-base-patch32"
_INSTALL_HINT = (
    "CLIP embeddings need torch plus open_clip or transformers: "
    "pip install torch open_clip_torch (or pip install -e '.[ai]')"
)


class Embedder(Protocol):
    """Maps text and image files into one shared vector space."""

    def embed_text(self, text: str) -> list[float]: ...

    def embed_image(self, path: str) -> list[float]: ...


def normalize(vector: list[float]) -> list[float]:
    """Scale ``vector`` to unit length; raise on an empty or zero vector."""
    norm = math.sqrt(math.fsum(v * v for v in vector))
    if not vector or norm == 0.0:
        raise ValueError("cannot normalise an empty or zero embedding")
    return [v / norm for v in vector]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity, validating that both vectors share one dimension."""
    if len(a) != len(b):
        raise ValueError(f"embedding dimension mismatch: {len(a)} != {len(b)}")
    norm_a = math.sqrt(math.fsum(x * x for x in a))
    norm_b = math.sqrt(math.fsum(y * y for y in b))
    if not a or norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cannot compare empty or zero embeddings")
    return math.fsum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class ClipEmbedder:
    """CLIP text/image embedder, loaded lazily through the local AI stack."""

    def __init__(self, local_ai: LocalAI | None = None) -> None:
        self._ai = local_ai if local_ai is not None else LocalAI()
        self._backend = ""
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self._processor: Any = None

    @staticmethod
    def available() -> bool:
        """True when torch plus open_clip or transformers is importable."""
        return (_module_available("open_clip") and _module_available("torch")) or transformers_available()

    def _ensure_loaded(self) -> None:
        if self._backend:
            return
        if _module_available("open_clip") and _module_available("torch"):
            import open_clip  # type: ignore[import-not-found]

            model, _, preprocess = open_clip.create_model_and_transforms(
                _OPEN_CLIP_MODEL, pretrained=_OPEN_CLIP_PRETRAINED
            )
            model.eval()
            self._model, self._preprocess = model, preprocess
            self._tokenizer = open_clip.get_tokenizer(_OPEN_CLIP_MODEL)
            self._backend = "open_clip"
            return
        if self._ai.available():
            from transformers import CLIPModel, CLIPProcessor  # type: ignore[import-not-found]

            self._model = CLIPModel.from_pretrained(_HF_CLIP_MODEL)
            self._model.eval()
            self._processor = CLIPProcessor.from_pretrained(_HF_CLIP_MODEL)
            self._backend = "transformers"
            return
        raise RuntimeError(_INSTALL_HINT)

    def embed_text(self, text: str) -> list[float]:
        """Embed ``text`` with CLIP's text tower."""
        self._ensure_loaded()
        import torch

        with torch.no_grad():
            if self._backend == "open_clip":
                features = self._model.encode_text(self._tokenizer([text]))
            else:
                inputs = self._processor(text=[text], return_tensors="pt", padding=True)
                features = self._model.get_text_features(**inputs)
        return normalize(features[0].tolist())

    def embed_image(self, path: str) -> list[float]:
        """Embed the image at ``path`` with CLIP's vision tower."""
        self._ensure_loaded()
        import torch
        from PIL import Image

        with Image.open(path) as image:
            rgb = image.convert("RGB")
            with torch.no_grad():
                if self._backend == "open_clip":
                    features = self._model.encode_image(self._preprocess(rgb).unsqueeze(0))
                else:
                    inputs = self._processor(images=rgb, return_tensors="pt")
                    features = self._model.get_image_features(**inputs)
        return normalize(features[0].tolist())
