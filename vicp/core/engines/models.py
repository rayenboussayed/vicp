"""Model weights: what can be installed, what is installed, where it lives, and how big it is.

Speech-to-text uses faster-whisper (CTranslate2) checkpoints; text-to-speech uses coqui-tts (the maintained
idiap fork). Both are optional extras, imported only when used, so the server runs without them.
"""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from ..stock_fetch import download

Engine = Literal["stt", "tts"]

# Approximate download sizes (MiB) of the faster-whisper checkpoints; all MIT licensed.
WHISPER = {
    "tiny": 75,
    "base": 145,
    "small": 484,
    "medium": 1530,
    "large-v3": 3090,
    "large-v3-turbo": 1620,
    "distil-large-v3": 1510,
    "distil-large-v3.5": 1510,
    "tiny.en": 75,
    "base.en": 145,
    "small.en": 484,
}

# Piper offline voices (ONNX, keyless download from rhasspy/piper-voices);
# keys are the upstream voice names, values approximate download sizes (MiB).
PIPER_VOICES = {
    "en_US-lessac-medium": 63,
    "en_US-amy-medium": 63,
    "en_GB-alan-medium": 63,
    "de_DE-thorsten-medium": 63,
    "fr_FR-siwis-medium": 63,
}


class ModelInfo(BaseModel):
    engine: Engine
    name: str
    installed: bool
    size_bytes: int
    license: str
    note: str = ""


def optional(module: str, extra: str) -> Any:
    """Import an optional dependency or explain which extra provides it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(f"{module} is not installed: pip install 'vicp[{extra}]'") from exc


def _du(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


class ModelManager:
    def __init__(self, root: Path) -> None:
        self.whisper_dir, self.coqui_dir = root / "whisper", root / "coqui"
        self.piper_dir = root / "piper"
        self.whisper_dir.mkdir(parents=True, exist_ok=True)
        self.coqui_dir.mkdir(parents=True, exist_ok=True)
        self.piper_dir.mkdir(parents=True, exist_ok=True)
        # coqui-tts finds and downloads models under $TTS_HOME/tts: point it inside our data directory.
        os.environ["TTS_HOME"] = str(self.coqui_dir)

    def path(self, engine: Engine, name: str) -> Path:
        if engine == "stt":
            return self.whisper_dir / name
        if name.startswith("piper:"):
            return self.piper_dir / f"{name.removeprefix('piper:')}.onnx"
        return self.coqui_dir / "tts" / name.replace("/", "--")

    def installed(self, engine: Engine, name: str) -> bool:
        p = self.path(engine, name)
        if name.startswith("piper:"):
            return p.is_file()
        return p.is_dir() and any(p.iterdir())

    def coqui_models(self) -> dict[str, dict[str, Any]]:
        """Every released coqui model with its metadata, or {} when coqui-tts is not installed."""
        try:
            manage = importlib.import_module("TTS.utils.manage")
        except ImportError:
            return {}
        models: dict[str, dict[str, Any]] = {}
        for model_type, langs in manage.ModelManager(progress_bar=False).models_dict.items():
            for lang, datasets in langs.items():
                for dataset, names in datasets.items():
                    for name, meta in names.items():
                        models[f"{model_type}/{lang}/{dataset}/{name}"] = meta
        return {k: v for k, v in models.items() if k.startswith("tts_models/")}

    def catalog(self) -> list[ModelInfo]:
        out = [
            ModelInfo(
                engine="stt",
                name=n,
                installed=self.installed("stt", n),
                size_bytes=_du(self.path("stt", n)),
                license="MIT",
                note=f"~{mb} MiB download",
            )
            for n, mb in WHISPER.items()
        ]
        for name, meta in self.coqui_models().items():
            note = "voice cloning from a reference clip" if "xtts" in name or "your_tts" in name else ""
            out.append(
                ModelInfo(
                    engine="tts",
                    name=name,
                    installed=self.installed("tts", name),
                    size_bytes=_du(self.path("tts", name)),
                    license=str(meta.get("license", "unknown")),
                    note=note,
                )
            )
        for voice, mb in PIPER_VOICES.items():
            p = self.path("tts", f"piper:{voice}")
            out.append(
                ModelInfo(
                    engine="tts",
                    name=f"piper:{voice}",
                    installed=p.is_file(),
                    size_bytes=p.stat().st_size if p.is_file() else 0,
                    license="MIT",
                    note=f"Piper offline voice, ~{mb} MiB download",
                )
            )
        return out

    def _install_piper(self, voice: str) -> Path:
        """Download a Piper voice (.onnx + .onnx.json) from the upstream index."""
        lang_code, voice_name, quality = voice.split("-")
        family = lang_code.split("_")[0]
        base = (
            "https://huggingface.co/rhasspy/piper-voices/resolve/main"
            f"/{family}/{lang_code}/{voice_name}/{quality}/{voice}"
        )
        dest = self.path("tts", f"piper:{voice}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        for suffix, target in ((".onnx", dest), (".onnx.json", Path(str(dest) + ".json"))):
            result = download(base + suffix + "?download=true", target)
            if not result.get("ok"):
                raise RuntimeError(f"piper voice download failed: {result.get('error')}")
        return dest

    def install(self, engine: Engine, name: str, tos_agreed: bool = False) -> Path:
        if name.startswith("piper:"):
            voice = name.removeprefix("piper:")
            if voice not in PIPER_VOICES:
                choices = ", ".join(f"piper:{v}" for v in PIPER_VOICES)
                raise ValueError(f"unknown piper voice {name!r}; choose from {choices}")
            return self._install_piper(voice)
        if engine == "stt":
            if name not in WHISPER:
                raise ValueError(f"unknown whisper model {name!r}; choose from {', '.join(WHISPER)}")
            fw = optional("faster_whisper", "stt")
            fw.download_model(name, output_dir=str(self.path("stt", name)))
            return self.path("stt", name)
        if name not in self.coqui_models():
            raise ValueError(f"unknown or unavailable coqui model {name!r} (is vicp[tts] installed?)")
        if "xtts" in name:
            if not tos_agreed:
                raise PermissionError(
                    "XTTS is under the Coqui Public Model License (non-commercial): accept it in "
                    "the dashboard (Config, 'coqui_tos_agreed') before installing"
                )
            os.environ["COQUI_TOS_AGREED"] = "1"
        manage = optional("TTS.utils.manage", "tts")
        manage.ModelManager(output_prefix=str(self.coqui_dir), progress_bar=False).download_model(name)
        return self.path("tts", name)

    def ensure(self, engine: Engine, name: str, auto_install: bool, tos_agreed: bool = False) -> Path:
        if self.installed(engine, name):
            return self.path(engine, name)
        if not auto_install:
            raise RuntimeError(f"{engine} model {name!r} is not installed; install it from the dashboard")
        return self.install(engine, name, tos_agreed)

    def remove(self, engine: Engine, name: str) -> None:
        # M1: names come from the dashboard form; resolve and confine the delete
        # to a strict child of this engine's directory so "../../..." and
        # "" / "." (which resolve to the directory itself) cannot escape or
        # wipe the whole model root. Whisper names additionally must be in the
        # static catalog; coqui names are dynamic (the catalog is empty when
        # coqui-tts is not installed), so confinement is their only gate -
        # that is what lets a downloaded model be deleted after uninstalling
        # the extra. Filesystem errors surface instead of being ignored.
        if name.startswith("piper:"):
            target = self.path(engine, name).resolve()
            if self.piper_dir.resolve() not in target.parents:
                raise ValueError(f"refusing to remove {name!r}: outside the piper model directory")
            target.unlink(missing_ok=True)
            Path(str(target) + ".json").unlink(missing_ok=True)
            return
        root = (self.whisper_dir if engine == "stt" else self.coqui_dir / "tts").resolve()
        target = self.path(engine, name).resolve()
        if root not in target.parents:
            raise ValueError(f"refusing to remove {name!r}: outside the {engine} model directory")
        if engine == "stt" and name not in WHISPER:
            raise ValueError(f"unknown whisper model {name!r}; choose from {', '.join(WHISPER)}")
        if not target.exists():
            return  # idempotent: removing an absent model is a no-op
        if target.is_dir():
            shutil.rmtree(target)
        else:  # a stray file/symlink where a model dir was expected
            target.unlink()


def torch_device(preference: str) -> str:
    if preference != "auto":
        return preference
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def ct2_device(preference: str) -> str:
    if preference != "auto":
        return preference
    ct2 = optional("ctranslate2", "stt")
    return "cuda" if ct2.get_cuda_device_count() > 0 else "cpu"
