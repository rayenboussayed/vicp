"""Spandrel wiring in enhance.upscale: opt-in, and never fatal to the tool.

Real inference needs torch + spandrel + a weights file vicp does not ship, so
it is env-gated (VICP_TEST_ESRGAN_WEIGHTS); everything else runs anywhere.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
from PIL import Image

import vicp.core.enhance.tools as tools_mod
from vicp.core.enhance.tools import available_tools, upscale

HAS_SPANDREL = importlib.util.find_spec("spandrel") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
SPANDREL_WEIGHTS = os.environ.get("VICP_TEST_ESRGAN_WEIGHTS")

spandrel_missing = pytest.mark.skipif(HAS_SPANDREL, reason="spandrel installed; missing-dep fallback not exercised")
needs_spandrel = pytest.mark.skipif(not (HAS_SPANDREL and HAS_TORCH), reason="needs spandrel + torch (vicp[ai])")
needs_real_weights = pytest.mark.skipif(
    not (HAS_SPANDREL and HAS_TORCH and SPANDREL_WEIGHTS),
    reason="needs spandrel + torch and VICP_TEST_ESRGAN_WEIGHTS pointing at ESRGAN weights",
)


def _tiny_image(path: Path) -> Path:
    Image.new("RGB", (8, 6), color=(200, 30, 30)).save(path)
    return path


def test_upscale_without_weights_uses_pillow(tmp_path: Path) -> None:
    src = _tiny_image(tmp_path / "in.png")
    out = tmp_path / "out.png"
    result = upscale(str(src), scale=2, output=str(out))
    assert result["ok"] is True
    assert result["tool"] == "pillow-lanczos"
    assert "spandrel_error" not in result
    assert out.exists()
    with Image.open(out) as img:
        assert img.size == (16, 12)


@spandrel_missing
def test_upscale_weights_without_spandrel_falls_back(tmp_path: Path) -> None:
    src = _tiny_image(tmp_path / "in.png")
    out = tmp_path / "out.png"
    result = upscale(str(src), scale=2, output=str(out), weights="dummy.pth")
    assert result["ok"] is True
    assert result["tool"] == "pillow-lanczos"
    # Names whichever import failed first (torch or spandrel); either is the cause.
    assert result["spandrel_error"]
    assert out.exists()


def test_upscale_spandrel_failure_falls_back_with_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(img: Image.Image, weights: str, scale: int) -> Image.Image:
        raise RuntimeError("boom")

    monkeypatch.setattr(tools_mod, "_upscale_spandrel", _boom)
    src = _tiny_image(tmp_path / "in.png")
    out = tmp_path / "out.png"
    result = upscale(str(src), scale=2, output=str(out), weights="dummy")
    assert result["ok"] is True
    assert result["tool"] == "pillow-lanczos"
    assert "boom" in result["spandrel_error"]
    assert out.exists()
    with Image.open(out) as img:
        assert img.size == (16, 12)


@needs_spandrel
def test_upscale_nonexistent_weights_falls_back(tmp_path: Path) -> None:
    src = _tiny_image(tmp_path / "in.png")
    out = tmp_path / "out.png"
    result = upscale(str(src), scale=2, output=str(out), weights=str(tmp_path / "nope.pth"))
    assert result["ok"] is True
    assert result["tool"] == "pillow-lanczos"
    assert result["spandrel_error"]


def test_upscale_missing_input_unchanged(tmp_path: Path) -> None:
    result = upscale(str(tmp_path / "missing.png"))
    assert result["ok"] is False
    assert "file not found" in result["error"]


def test_available_tools_reports_spandrel_key() -> None:
    tools = available_tools()
    assert isinstance(tools["spandrel"], bool)
    assert tools["spandrel"] is (HAS_SPANDREL and HAS_TORCH)


def test_enhance_onnx_success_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # ONNX-available branches in tools.py, driven with a stand-in runner
    # (real model weights are not shipped; onnx_runner itself is tested
    # with a fake InferenceSession in test_small_modules.py).
    from vicp.core.enhance.tools import remove_background, restore_face

    monkeypatch.setattr(tools_mod, "onnx_available", lambda: True)

    def fake_run_onnx(img: Image.Image, _spec: object, _dir: object) -> Image.Image:
        if img.mode == "L":
            return img
        return img.copy()

    monkeypatch.setattr(tools_mod, "run_onnx", fake_run_onnx)
    src = _tiny_image(tmp_path / "in.png")

    up = upscale(str(src), scale=3, output=str(tmp_path / "up.png"))
    assert up["ok"] is True and up["size"] == [24, 18]
    assert (tmp_path / "up.png").exists()

    bg = remove_background(str(src), output=str(tmp_path / "nobg.png"))
    assert bg["ok"] is True and bg["tool"] == "onnx-u2net"
    assert (tmp_path / "nobg.png").exists()

    def fake_mask(img: Image.Image, _spec: object, _dir: object) -> Image.Image:
        return Image.new("L", img.size, 90)

    monkeypatch.setattr(tools_mod, "run_onnx", fake_mask)
    bg2 = remove_background(str(src), output=str(tmp_path / "nobg2.png"))
    assert bg2["ok"] is True and bg2["tool"] == "onnx-u2net"
    with Image.open(tmp_path / "nobg2.png") as out:
        assert out.mode == "RGBA" and out.getpixel((0, 0))[3] == 90

    monkeypatch.setattr(tools_mod, "run_onnx", fake_run_onnx)
    face = restore_face(str(src), output=str(tmp_path / "face.png"))
    assert face["ok"] is True and face["tool"] == "onnx-gfpgan"
    assert (tmp_path / "face.png").exists()


def test_enhance_remaining_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.enhance.tools import remove_background, restore_face

    src = _tiny_image(tmp_path / "in.png")
    white = tmp_path / "white.png"
    Image.new("RGB", (4, 4), (255, 255, 255)).save(white)
    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"not an image")

    # Spandrel success seam (real inference is env-gated below).
    monkeypatch.setattr(tools_mod, "_upscale_spandrel", lambda img, _w, _s: img.resize((img.width * 2, img.height * 2)))
    sp = upscale(str(src), scale=2, output=str(tmp_path / "sp.png"), weights="fake-weights")
    assert sp["ok"] is True and sp["tool"] == "spandrel"

    # ONNX unavailable: upscale falls through to Pillow.
    monkeypatch.setattr(tools_mod, "onnx_available", lambda: False)
    assert upscale(str(src), scale=2, output=str(tmp_path / "pl.png"))["tool"] == "pillow-lanczos"

    # ONNX available but runner returns None: keying / unsharp fallbacks.
    monkeypatch.setattr(tools_mod, "onnx_available", lambda: True)
    monkeypatch.setattr(tools_mod, "run_onnx", lambda *_a: None)
    keyed = remove_background(str(white), output=str(tmp_path / "keyed.png"))
    assert keyed["tool"] == "pillow-keying"
    with Image.open(tmp_path / "keyed.png") as out:
        assert out.getpixel((0, 0))[3] == 0  # near-white pixel keyed transparent
    faced = restore_face(str(src), output=str(tmp_path / "faced.png"))
    assert faced["tool"] == "pillow-unsharp"

    # Corrupt inputs take the Image.open error branches.
    assert remove_background(str(corrupt))["ok"] is False
    assert restore_face(str(corrupt))["ok"] is False
    assert upscale(str(corrupt))["ok"] is False

    # ONNX unavailable: remove_background/restore_face take their fallbacks
    # without entering the ONNX branch at all.
    monkeypatch.setattr(tools_mod, "onnx_available", lambda: False)
    assert remove_background(str(white), output=str(tmp_path / "keyed2.png"))["tool"] == "pillow-keying"
    assert restore_face(str(src), output=str(tmp_path / "faced2.png"))["tool"] == "pillow-unsharp"


@needs_real_weights
def test_upscale_spandrel_real_weights(tmp_path: Path) -> None:
    assert SPANDREL_WEIGHTS is not None  # for type checkers; the skipif above is the real gate
    src = _tiny_image(tmp_path / "in.png")
    out = tmp_path / "out.png"
    result = upscale(str(src), scale=2, output=str(out), weights=SPANDREL_WEIGHTS)
    assert result["ok"] is True
    assert result["tool"] == "spandrel"
    assert out.exists()
    with Image.open(out) as img:
        assert img.width >= 8
        assert img.height >= 6
