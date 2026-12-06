"""Local AI models via HuggingFace transformers (offline, no API key).

Adaptive: detects device strength (weak/middle/strong) and picks a model
tier accordingly. Users can override per-capability via the dashboard.
transformers/torch are OPTIONAL; if missing, calls return a structured
"unavailable" result instead of raising.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger("vicp.local_ai")


def transformers_available() -> bool:
    return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None


class DeviceTier:
    WEAK = "weak"
    MIDDLE = "middle"
    STRONG = "strong"


def detect_device_tier() -> str:
    """Detect device strength: weak (cpu, <8GB ram), middle, strong (gpu>=8GB)."""
    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / (1024**3)
    except Exception:  # pragma: no cover
        ram_gb = 8.0
    gpu_vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            gpu_vram_gb = ram_gb * 0.5  # unified memory heuristic
    except Exception:  # pragma: no cover
        _log.debug("device detection failed", exc_info=True)
    if gpu_vram_gb >= 8 or ram_gb >= 32:
        return DeviceTier.STRONG
    if gpu_vram_gb >= 4 or ram_gb >= 16:
        return DeviceTier.MIDDLE
    return DeviceTier.WEAK


@dataclass(frozen=True)
class LocalModel:
    capability: str
    tier: str
    model_id: str
    task: str  # transformers pipeline task
    size_mb: int = 0
    notes: str = ""


# Catalog: capability -> tier -> model. Small models for weak devices.
CATALOG_ENTRIES: list[tuple[str, str, str, str, int, str]] = [
    ("text_generation", DeviceTier.WEAK, "sshleifer/tiny-gpt2", "text-generation", 5, "tiny, cpu-friendly"),
    ("text_generation", DeviceTier.MIDDLE, "Qwen/Qwen2.5-0.5B-Instruct", "text-generation", 500, "small instruct"),
    ("text_generation", DeviceTier.STRONG, "Qwen/Qwen2.5-7B-Instruct", "text-generation", 14000, "large instruct"),
    ("summarization", DeviceTier.WEAK, "sshleifer/distilbart-cnn-12-6", "summarization", 300, "distilled"),
    ("summarization", DeviceTier.MIDDLE, "facebook/bart-large-cnn", "summarization", 1600, "standard"),
    ("summarization", DeviceTier.STRONG, "facebook/bart-large-cnn", "summarization", 1600, "standard"),
    ("translation", DeviceTier.WEAK, "Helsinki-NLP/opus-mt-en-fr", "translation", 300, "small mt"),
    ("translation", DeviceTier.MIDDLE, "Helsinki-NLP/opus-mt-en-fr", "translation", 300, "small mt"),
    ("translation", DeviceTier.STRONG, "Helsinki-NLP/opus-mt-en-fr", "translation", 300, "small mt"),
    (
        "sentiment",
        DeviceTier.WEAK,
        "distilbert-base-uncased-finetuned-sst-2-english",
        "sentiment-analysis",
        260,
        "distilled",
    ),
    (
        "sentiment",
        DeviceTier.MIDDLE,
        "distilbert-base-uncased-finetuned-sst-2-english",
        "sentiment-analysis",
        260,
        "distilled",
    ),
    (
        "sentiment",
        DeviceTier.STRONG,
        "distilbert-base-uncased-finetuned-sst-2-english",
        "sentiment-analysis",
        260,
        "distilled",
    ),
    ("image_classification", DeviceTier.WEAK, "google/mobilenet_v2_1.0_224", "image-classification", 14, "mobile"),
    ("image_classification", DeviceTier.MIDDLE, "microsoft/resnet-50", "image-classification", 100, "resnet"),
    ("image_classification", DeviceTier.STRONG, "microsoft/resnet-50", "image-classification", 100, "resnet"),
    ("speech_to_text", DeviceTier.WEAK, "openai/whisper-tiny", "automatic-speech-recognition", 40, "tiny"),
    ("speech_to_text", DeviceTier.MIDDLE, "openai/whisper-base", "automatic-speech-recognition", 75, "base"),
    ("speech_to_text", DeviceTier.STRONG, "openai/whisper-small", "automatic-speech-recognition", 240, "small"),
    ("object_detection", DeviceTier.WEAK, "facebook/detr-resnet-50", "object-detection", 160, "detr"),
    ("object_detection", DeviceTier.MIDDLE, "facebook/detr-resnet-50", "object-detection", 160, "detr"),
    ("object_detection", DeviceTier.STRONG, "facebook/detr-resnet-50", "object-detection", 160, "detr"),
    ("image_to_text", DeviceTier.WEAK, "Salesforce/blip-image-captioning-base", "image-to-text", 990, "blip base"),
    ("image_to_text", DeviceTier.MIDDLE, "Salesforce/blip-image-captioning-large", "image-to-text", 1800, "blip large"),
    ("image_to_text", DeviceTier.STRONG, "Salesforce/blip-image-captioning-large", "image-to-text", 1800, "blip large"),
    ("text_to_speech", DeviceTier.WEAK, "microsoft/speecht5_tts", "text-to-speech", 200, "speecht5"),
    ("text_to_speech", DeviceTier.MIDDLE, "microsoft/speecht5_tts", "text-to-speech", 200, "speecht5"),
    ("text_to_speech", DeviceTier.STRONG, "microsoft/speecht5_tts", "text-to-speech", 200, "speecht5"),
    ("embedding", DeviceTier.WEAK, "sentence-transformers/all-MiniLM-L6-v2", "feature-extraction", 90, "minilm"),
    ("embedding", DeviceTier.MIDDLE, "sentence-transformers/all-mpnet-base-v2", "feature-extraction", 420, "mpnet"),
    ("embedding", DeviceTier.STRONG, "sentence-transformers/all-mpnet-base-v2", "feature-extraction", 420, "mpnet"),
]

CATALOG: dict[str, dict[str, LocalModel]] = {}
for cap, tier, mid, task, size, note in CATALOG_ENTRIES:
    CATALOG.setdefault(cap, {})[tier] = LocalModel(cap, tier, mid, task, size, note)


def list_capabilities() -> list[str]:
    return sorted(CATALOG)


def model_for(capability: str, tier: str | None = None, override: str | None = None) -> LocalModel | None:
    """Resolve the model for a capability, honoring override model_id."""
    if override:
        # find in catalog or build ad-hoc
        for t in (DeviceTier.WEAK, DeviceTier.MIDDLE, DeviceTier.STRONG):
            m = CATALOG.get(capability, {}).get(t)
            if m and m.model_id == override:
                return m
        # ad-hoc: assume override is a model_id with unknown task; default task from capability
        task_map = {
            "text_generation": "text-generation",
            "summarization": "summarization",
            "translation": "translation",
            "sentiment": "sentiment-analysis",
            "image_classification": "image-classification",
            "speech_to_text": "automatic-speech-recognition",
            "object_detection": "object-detection",
            "image_to_text": "image-to-text",
            "text_to_speech": "text-to-speech",
            "embedding": "feature-extraction",
        }
        return LocalModel(capability, tier or detect_device_tier(), override, task_map.get(capability, capability))
    if tier is None:
        tier = detect_device_tier()
    return CATALOG.get(capability, {}).get(tier)


class LocalAI:
    """Inference wrapper. Holds overrides per capability."""

    def __init__(self, overrides: dict[str, str] | None = None, tier: str | None = None) -> None:
        self.overrides = overrides or {}
        self.tier = tier or detect_device_tier()
        self._pipelines: dict[str, Any] = {}

    def override(self, capability: str, model_id: str) -> None:
        self.overrides[capability] = model_id

    def clear_override(self, capability: str) -> None:
        self.overrides.pop(capability, None)

    def resolve(self, capability: str) -> LocalModel | None:
        return model_for(capability, self.tier, self.overrides.get(capability))

    def available(self) -> bool:
        return transformers_available()

    def run(self, capability: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if not transformers_available():
            return {"ok": False, "error": "transformers/torch not installed", "capability": capability}
        m = self.resolve(capability)
        if m is None:
            return {"ok": False, "error": f"no model for {capability}", "capability": capability}
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore[import-not-found]

            if capability not in self._pipelines:
                self._pipelines[capability] = hf_pipeline(m.task, model=m.model_id)
            pipe = self._pipelines[capability]
            out = pipe(*args, **kwargs)
            return {"ok": True, "capability": capability, "model": m.model_id, "result": out}
        except Exception as exc:  # pragma: no cover - requires heavy deps
            _log.exception("local ai run failed")
            return {"ok": False, "error": str(exc), "capability": capability, "model": m.model_id}

    def unload(self, capability: str | None = None) -> None:
        if capability is None:
            self._pipelines.clear()
        else:
            self._pipelines.pop(capability, None)


def device_info() -> dict[str, Any]:
    info: dict[str, Any] = {"tier": detect_device_tier(), "transformers_available": transformers_available()}
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:  # pragma: no cover
        _log.debug("device detection failed", exc_info=True)
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover
        _log.debug("device detection failed", exc_info=True)
    return info
