"""Unit tests for the builtin avatar engine and the backend registry."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vicp.core.avatar_render import MouthRegion, TalkingHeadParams, fit_portrait, openness_curve, warp_mouth
from vicp.core.engines import avatar as avatar_mod


def _tone(samples: int = 16000, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32) / 16000
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_openness_curve_shape_and_normalization() -> None:
    curve = openness_curve(_tone(), fps=25)
    assert curve.shape == (25,)
    assert float(curve.max()) <= 1.0 and float(curve.min()) >= 0.0
    assert float(curve.mean()) > 0.3  # a steady tone stays visibly open
    assert float(openness_curve(np.zeros(16000, np.float32), fps=25).max()) == 0.0


def test_openness_curve_without_smoothing() -> None:
    curve = openness_curve(_tone(), fps=10, smooth_frames=1)
    assert curve.shape == (10,)
    assert float(curve.max()) <= 1.0


def test_openness_curve_tracks_energy_over_time() -> None:
    samples = np.concatenate([np.zeros(8000, np.float32), _tone(8000)])
    curve = openness_curve(samples, fps=10)
    assert float(curve[:5].mean()) < float(curve[5:].mean())


def test_warp_mouth_only_changes_open_frames() -> None:
    img = Image.new("RGB", (64, 64), (200, 120, 80))
    params = TalkingHeadParams(mouth=MouthRegion())
    assert warp_mouth(img, 0.0, params) is img
    assert warp_mouth(img, 1.0, params).size == img.size


def test_warp_mouth_stretches_the_mouth_region() -> None:
    # A vertical gradient makes the vertical stretch visible in the pixels.
    rows = np.tile(np.arange(64, dtype=np.uint8)[:, None], (1, 64))
    img = Image.fromarray(np.stack([rows, rows, rows], axis=-1))
    opened = warp_mouth(img, 1.0, TalkingHeadParams(mouth=MouthRegion()))
    assert opened.size == img.size
    assert list(opened.get_flattened_data()) != list(img.get_flattened_data())


def test_warp_mouth_tiny_region_is_a_noop() -> None:
    img = Image.new("RGB", (8, 8), (10, 20, 30))
    params = TalkingHeadParams(mouth=MouthRegion(width=0.01, height=0.01))
    assert warp_mouth(img, 1.0, params) is img


def test_fit_portrait_letterboxes() -> None:
    fitted = fit_portrait(Image.new("RGB", (100, 50), (255, 0, 0)), (60, 60))
    assert fitted.size == (60, 60)
    assert fitted.getpixel((0, 0)) == (0, 0, 0)  # bars
    assert fitted.getpixel((30, 30)) == (255, 0, 0)  # picture


def test_backend_registry_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    backends = avatar_mod.available_backends()
    names = [backend["name"] for backend in backends]
    assert names[0] == avatar_mod.BUILTIN and backends[0]["available"] is True
    assert {"sadtalker", "musetalk", "wav2lip"} <= set(names)
    ml = next(backend for backend in backends if backend["name"] == "sadtalker")
    assert ml["capabilities"] and ml["install"] and ml["weights"]

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert avatar_mod.select_backend() == avatar_mod.BUILTIN
    assert avatar_mod.select_backend(avatar_mod.BUILTIN) == avatar_mod.BUILTIN
    with pytest.raises(ValueError, match="not installed"):
        avatar_mod.select_backend("sadtalker")
    with pytest.raises(ValueError, match="unknown avatar backend"):
        avatar_mod.select_backend("nope")

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    assert avatar_mod.select_backend("sadtalker") == "sadtalker"


def test_load_runner_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import types

    fake = types.ModuleType("fakeavatar")

    def render_talking_head(image: object, audio: object, out: object) -> dict[str, int]:
        Path(out).write_bytes(b"mp4")  # type: ignore[arg-type]
        return {"frames": 2}

    fake.render_talking_head = render_talking_head  # type: ignore[attr-defined]
    monkeypatch.setattr(avatar_mod.importlib, "import_module", lambda _name: fake)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    out = tmp_path / "x.mp4"
    assert avatar_mod.load_runner("sadtalker")(tmp_path / "i.png", tmp_path / "a.wav", out) == {"frames": 2}
    assert out.exists()

    with pytest.raises(ValueError, match="built in"):
        avatar_mod.load_runner(avatar_mod.BUILTIN)
    with pytest.raises(ValueError, match="unknown avatar backend"):
        avatar_mod.load_runner("nope")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(ValueError, match="not installed"):
        avatar_mod.load_runner("sadtalker")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(avatar_mod.importlib, "import_module", lambda _name: types.ModuleType("fakeavatar"))
    with pytest.raises(ValueError, match="does not expose"):
        avatar_mod.load_runner("sadtalker")
