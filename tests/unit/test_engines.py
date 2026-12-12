"""Model management, speech adapters (with stand-in models) and real Blender renders."""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import stat
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest
from PIL import Image
from pydantic import ValidationError

from tests.conftest import FF, FP
from vicp.core.engines import blender, models, speech
from vicp.core.engines.models import ModelManager
from vicp.core.jobs import ModelCache
from vicp.core.media import ffmpeg

# Heavy optional engines: bpy wheel is ~430MB and Blender binaries are not
# present in minimal containers. Skip (don't fail) when neither exists.
HAS_BPY = importlib.util.find_spec("bpy") is not None
HAS_BLENDER_BIN = shutil.which("blender") is not None
needs_blender = pytest.mark.skipif(
    not (HAS_BPY or HAS_BLENDER_BIN), reason="needs bpy wheel or Blender binary (vicp[blender])"
)


# The workbench engine needs a real GL context; a stub/mismatched libEGL
# crashes the worker process instead of erroring, so probe EGL for real:
# loadable libEGL whose eglInitialize succeeds on the default display.
def _egl_works() -> bool:
    import ctypes

    try:
        egl = ctypes.CDLL("libEGL.so.1")
    except OSError:
        return False
    egl.eglGetDisplay.restype = ctypes.c_void_p
    egl.eglInitialize.restype = ctypes.c_int
    display = egl.eglGetDisplay(None)
    if not display:
        return False
    major = ctypes.c_int(0)
    minor = ctypes.c_int(0)
    ok = egl.eglInitialize(ctypes.c_void_p(display), ctypes.byref(major), ctypes.byref(minor))
    if ok:
        egl.eglTerminate(ctypes.c_void_p(display))
    return bool(ok)


needs_dri = pytest.mark.skipif(not _egl_works(), reason="workbench GL needs a working EGL")
needs_tts = pytest.mark.skipif(importlib.util.find_spec("TTS") is None, reason="needs coqui-tts (vicp[tts])")


def fake_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def test_remove_model_refuses_traversal(tmp_path: Path) -> None:
    """M1: dashboard-supplied names cannot escape the engine directory."""
    from vicp.core.engines.models import ModelManager

    mm = ModelManager(tmp_path)
    legit = mm.path("tts", "tts_models/en/ljspeech/vits")
    legit.mkdir(parents=True)
    (legit / "m").write_bytes(b"1")
    mm.remove("tts", "tts_models/en/ljspeech/vits")
    assert not legit.exists()
    # path() flattens "/" to "--", so traversal needs a bare ".." segment.
    with pytest.raises(ValueError, match="outside the"):
        mm.remove("tts", "..")
    with pytest.raises(ValueError, match="outside the"):
        mm.remove("stt", "..")
    # "" and "." resolve to the model root itself; the root must never be deleted.
    with pytest.raises(ValueError, match="outside the"):
        mm.remove("stt", "")
    with pytest.raises(ValueError, match="outside the"):
        mm.remove("tts", "")
    assert mm.whisper_dir.is_dir() and mm.coqui_dir.is_dir()
    # Whisper names are gated by the static catalog; absent models are a no-op.
    with pytest.raises(ValueError, match="unknown whisper"):
        mm.remove("stt", "no-such-model")
    mm.remove("stt", "tiny")  # not installed: silently succeeds


def test_catalog_and_install_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("TTS", reason="needs coqui-tts (vicp[tts]) for the XTTS catalog entry")
    mm = ModelManager(tmp_path)
    assert os.environ["TTS_HOME"] == str(tmp_path / "coqui")
    cat = mm.catalog()
    assert any(m.engine == "stt" and m.name == "tiny" for m in cat)
    assert any(m.name == "tts_models/multilingual/multi-dataset/xtts_v2" and "cloning" in m.note for m in cat)
    with pytest.raises(ValueError, match="unknown whisper"):
        mm.install("stt", "huge")
    with pytest.raises(ValueError, match="unknown or unavailable"):
        mm.install("tts", "tts_models/xx/none/none")
    with pytest.raises(PermissionError, match="Coqui Public Model License"):
        mm.install("tts", "tts_models/multilingual/multi-dataset/xtts_v2")

    def download_model(name: str, output_dir: str) -> None:
        Path(output_dir).mkdir(parents=True)
        (Path(output_dir) / "model.bin").write_bytes(b"x" * 10)

    class Manager:
        def __init__(self, output_prefix: str, progress_bar: bool) -> None:
            self.prefix = output_prefix

        def download_model(self, name: str) -> None:
            path = Path(self.prefix) / "tts" / name.replace("/", "--")
            path.mkdir(parents=True)
            (path / "model.pth").write_bytes(b"y")

    real_optional = models.optional
    fakes = {
        "faster_whisper": fake_module("fw", download_model=download_model),
        "TTS.utils.manage": fake_module("m", ModelManager=Manager),
    }
    monkeypatch.setattr(models, "optional", lambda mod, extra: fakes.get(mod) or real_optional(mod, extra))
    assert mm.ensure("stt", "tiny", auto_install=True) == tmp_path / "whisper" / "tiny"
    assert mm.installed("stt", "tiny") and mm.ensure("stt", "tiny", auto_install=False).is_dir()
    xtts = "tts_models/multilingual/multi-dataset/xtts_v2"
    assert mm.install("tts", xtts, tos_agreed=True).is_dir() and os.environ["COQUI_TOS_AGREED"] == "1"
    assert next(m for m in mm.catalog() if m.name == "tiny").size_bytes == 10
    mm.remove("stt", "tiny")
    with pytest.raises(RuntimeError, match="not installed"):
        mm.ensure("stt", "tiny", auto_install=False)


def test_optional_imports_and_devices(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"vicp\[stt\]"):
        models.optional("no_such_module_xyz", "stt")
    assert models.torch_device("cuda") == "cuda" and models.torch_device("auto") == "cpu"
    assert models.ct2_device("cpu") == "cpu" and models.ct2_device("auto") == "cpu"
    real = importlib.import_module

    def missing(name: str, *a: Any) -> Any:
        if name in ("torch", "TTS.utils.manage"):
            raise ImportError(name)
        return real(name, *a)

    monkeypatch.setattr(importlib, "import_module", missing)
    assert models.torch_device("auto") == "cpu"
    assert ModelManager(tmp_path).coqui_models() == {}


class FakeTTS:
    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, name: str, progress_bar: bool, multi_lingual: bool = True, multi_speaker: bool = True) -> None:
        self.is_multi_lingual, self.is_multi_speaker, self.speakers = multi_lingual, multi_speaker, ["p1", "p2"]

    def to(self, device: str) -> FakeTTS:
        return self

    def tts_to_file(self, text: str, file_path: str, split_sentences: bool, **kw: Any) -> None:
        """Fake TTS file copy (split_sentences kept for API compatibility)."""
        _ = (text, split_sentences)
        FakeTTS.calls.append(kw)
        import shutil

        shutil.copyfile(FakeTTS.source, file_path)  # type: ignore[attr-defined]


def test_synthesize_picks_arguments_by_model(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeTTS.source = media["tone"]  # type: ignore[attr-defined]
    mm, cache = ModelManager(tmp_path), ModelCache()
    for name in ("multi", "single"):
        mm.path("tts", name).mkdir(parents=True)
        (mm.path("tts", name) / "m").write_bytes(b"1")
    flavours = {"multi": FakeTTS, "single": lambda n, progress_bar: FakeTTS(n, progress_bar, False, False)}
    real_optional = models.optional
    api = fake_module("api", TTS=lambda n, progress_bar: flavours[n](n, progress_bar))
    monkeypatch.setattr(speech, "optional", lambda mod, extra: api if mod == "TTS.api" else real_optional(mod, extra))
    common = {"device": "cpu", "limit": 1, "auto_install": False, "tos_agreed": False}
    info = speech.synthesize(
        mm, cache, model="multi", text="hi", out=tmp_path / "a.wav", speaker_wav=media["tone"], language="fr", **common
    )
    assert info == {"model": "multi", "device": "cpu", "language": "fr"}
    speech.synthesize(mm, cache, model="multi", text="hi", out=tmp_path / "b.wav", **common)
    speech.synthesize(mm, cache, model="single", text="hi", out=tmp_path / "c.wav", **common)
    assert FakeTTS.calls[-2] == {"language": "en", "speaker": "p1"} and FakeTTS.calls[-1] == {}
    assert cache.loaded() == {"tts:multi:cpu": 1, "tts:single:cpu": 1}


def test_synthesize_per_sentence_timings(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeTTS.source = media["tone"]  # type: ignore[attr-defined]
    mm, cache = ModelManager(tmp_path), ModelCache()
    mm.path("tts", "multi").mkdir(parents=True)
    (mm.path("tts", "multi") / "m").write_bytes(b"1")
    real_optional = models.optional
    api = fake_module("api", TTS=lambda n, progress_bar: FakeTTS(n, progress_bar))
    monkeypatch.setattr(speech, "optional", lambda mod, extra: api if mod == "TTS.api" else real_optional(mod, extra))
    common = {"device": "cpu", "limit": 1, "auto_install": False, "tos_agreed": False}
    info = speech.synthesize(
        mm,
        cache,
        model="multi",
        text="One. Two.",
        out=tmp_path / "sent.wav",
        sentences=["One.", "Two."],
        pause_s=0.5,
        ffmpeg_bin=FF,
        ffprobe_bin=FP,
        **common,
    )
    timings = info["sentences"]
    assert [t["text"] for t in timings] == ["One.", "Two."]
    assert timings[0]["start_s"] == 0.0
    assert timings[1]["start_s"] == pytest.approx(1.5, abs=0.05)  # 1s tone + 0.5s pause
    duration = float(ffmpeg.probe(FP, tmp_path / "sent.wav")["format"]["duration"])
    assert duration == pytest.approx(2.5, abs=0.1)
    # A single sentence falls back to the plain call, without timings.
    single = speech.synthesize(
        mm, cache, model="multi", text="Solo", out=tmp_path / "one.wav", sentences=["Solo"], **common
    )
    assert "sentences" not in single


def test_transcribe_returns_words_and_segments(
    tmp_path: Path, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    mm = ModelManager(tmp_path)
    mm.path("stt", "tiny").mkdir(parents=True)
    (mm.path("stt", "tiny") / "model.bin").write_bytes(b"1")
    word = types.SimpleNamespace(word=" Hello", start=0.1, end=0.4, probability=0.93)
    seg = types.SimpleNamespace(start=0.0, end=0.5, text=" Hello ", words=[word])
    bare = types.SimpleNamespace(start=0.5, end=0.6, text="", words=None)

    class Whisper:
        def __init__(self, path: str, device: str, compute_type: str) -> None:
            assert compute_type == "int8"

        def transcribe(self, samples: Any, **kw: Any) -> tuple[Any, Any]:
            assert samples.dtype.name == "float32" and kw["word_timestamps"]
            return iter([seg, bare]), types.SimpleNamespace(language="en", duration=1.0)

    real_optional = models.optional
    monkeypatch.setattr(
        speech,
        "optional",
        lambda mod, extra: (
            fake_module("fw", WhisperModel=Whisper) if mod == "faster_whisper" else real_optional(mod, extra)
        ),
    )
    out = speech.transcribe(
        mm, ModelCache(), model="tiny", audio=media["tone"], ffmpeg_bin=FF, device="cpu", limit=1, auto_install=False
    )
    assert out["words"] == [{"w": "Hello", "start": 0.1, "end": 0.4, "p": 0.93}]
    assert out["segments"][0]["text"] == "Hello" and out["language"] == "en"


SCENE = {
    "width": 64,
    "height": 36,
    "frames": 2,
    "samples": 2,
    "objects": [
        {
            "name": "c",
            "type": "cube",
            "bevel": 0.05,
            "keyframes": [{"frame": 1, "rotation": [0, 0, 0]}, {"frame": 2, "location": [0, 0, 1], "scale": [1, 1, 2]}],
        },
        {"name": "s", "type": "sphere", "material": {"emission": "#ffcc00", "emission_strength": 3}},
        {"name": "cy", "type": "cylinder"},
        {"name": "co", "type": "cone"},
        {"name": "t", "type": "torus"},
        {"name": "p", "type": "plane", "size": 10},
        {"name": "x", "type": "text", "text": "Hi"},
        {"name": "m", "type": "model", "model": "tri"},
    ],
    "lights": [{"type": "sun"}, {"type": "area", "energy": 100}, {"type": "point", "energy": 100}],
    "camera": {"keyframes": [{"frame": 2, "location": [5, -5, 4]}, {"frame": 2, "look_at": [0, 0, 1]}]},
    "world": {"hdri": "sky"},
}


@pytest.fixture(scope="module")
def tri(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    d = tmp_path_factory.mktemp("models")
    (d / "tri.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    Image.new("RGB", (8, 4), (90, 120, 200)).save(d / "sky.png")
    return {"tri": str(d / "tri.obj"), "sky": str(d / "sky.png")}


@needs_blender
def test_blender_renders_every_object_kind(tmp_path: Path, tri: dict[str, str]) -> None:
    scene = blender.BlenderScene.model_validate(SCENE)
    assert scene.refs() == ["tri", "sky"]
    info = blender.run(scene, tri, tmp_path / "out", None)
    assert info["frames"] == 2 and info["device"] == "CYCLES on CPU"
    assert sorted(p.name for p in (tmp_path / "out").glob("*.png")) == ["frame_0001.png", "frame_0002.png"]


@needs_blender
@needs_dri
def test_blender_still_engines_and_binary(tmp_path: Path) -> None:
    still = blender.BlenderScene(
        width=32,
        height=18,
        frames=1,
        transparent=True,
        engine="workbench",
        objects=[blender.Object3D(name="c", type="cube")],
    )
    assert blender.run(still, {}, tmp_path / "a", None)["device"] == "BLENDER_WORKBENCH on CPU"
    assert Image.open(tmp_path / "a" / "frame_0001.png").mode == "RGBA"
    fake = tmp_path / "blender"  # stands in for a Blender binary: runs the worker with this Python
    fake.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$6" "$8"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    cpu = still.model_copy(update={"transparent": False, "engine": "cycles", "device": "cpu", "samples": 1})
    assert blender.run(cpu, {}, tmp_path / "b", str(fake))["device"] == "CYCLES on CPU"
    with pytest.raises(RuntimeError, match="blender failed"):
        blender.run(
            blender.BlenderScene(objects=[blender.Object3D(name="m", type="model", model="x")]),
            {},
            tmp_path / "c",
            None,
        )
    with pytest.raises(ValidationError, match="stills only"):
        blender.BlenderScene(transparent=True, frames=2)


def test_blender_gpu_selection_logic() -> None:
    pytest.importorskip("bpy", reason="needs bpy wheel (vicp[blender]) for blender_worker")
    from vicp.core.engines import blender_worker as bw

    class Prefs:
        def __init__(self, gpu_backend: str | None) -> None:
            self.gpu, self.devices, self._type = gpu_backend, [], ""

        @property
        def compute_device_type(self) -> str:
            return self._type

        @compute_device_type.setter
        def compute_device_type(self, value: str) -> None:
            if value == "OPTIX":
                raise TypeError("not compiled in")
            self._type = value

        def get_devices(self) -> None:
            kinds = ["CPU"] + ([self._type] if self._type == self.gpu else [])
            self.devices = [types.SimpleNamespace(type=k, use=False) for k in kinds]

    prefs = Prefs("HIP")
    assert bw.enable_gpu(prefs) == "HIP" and [d.use for d in prefs.devices] == [False, True]
    assert bw.enable_gpu(Prefs(None)) is None
    assert bw.rgba("#ffffff80")[3] == pytest.approx(128 / 255)
