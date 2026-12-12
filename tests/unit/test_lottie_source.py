"""Lottie sources: schema, frame-index mapping, missing-engine failure, and a real thorvg render."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from vicp.core.media.compositor import Compositor, _lottie_frame_index
from vicp.core.schemas import LottieSource, Timeline

# thorvg-python 1.1.x imports as thorvg_python; accept the thorvg alias too,
# mirroring the compositor's probe.
THORVG_AVAILABLE = (
    importlib.util.find_spec("thorvg_python") is not None or importlib.util.find_spec("thorvg") is not None
)


def _minimal_lottie() -> dict[str, Any]:
    """A 64x64, 2 s @ 30 fps lottie whose every frame is a full-canvas red rect."""
    return {
        "v": "5.7.4",
        "fr": 30,
        "ip": 0,
        "op": 60,
        "w": 64,
        "h": 64,
        "nm": "red square",
        "ddd": 0,
        "assets": [],
        "markers": [],
        "layers": [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "rect",
                "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [32, 32, 0]},
                    "a": {"a": 0, "k": [0, 0, 0]},
                    "s": {"a": 0, "k": [100, 100, 100]},
                },
                "ao": 0,
                "shapes": [
                    {
                        "ty": "gr",
                        "it": [
                            {
                                "ty": "rc",
                                "d": 1,
                                "s": {"a": 0, "k": [64, 64]},
                                "p": {"a": 0, "k": [0, 0]},
                                "r": {"a": 0, "k": 0},
                            },
                            {"ty": "fl", "c": {"a": 0, "k": [1, 0, 0, 1]}, "o": {"a": 0, "k": 100}},
                            {
                                "ty": "tr",
                                "p": {"a": 0, "k": [0, 0]},
                                "a": {"a": 0, "k": [0, 0]},
                                "s": {"a": 0, "k": [100, 100]},
                                "r": {"a": 0, "k": 0},
                                "o": {"a": 0, "k": 100},
                            },
                        ],
                    }
                ],
                "ip": 0,
                "op": 60,
                "st": 0,
                "bm": 0,
            }
        ],
    }


def _timeline() -> Timeline:
    return Timeline.model_validate(
        {
            "width": 128,
            "height": 128,
            "duration_f": 60,
            "background": "#000000",
            "layers": [{"id": "anim", "start_f": 0, "end_f": 60, "source": {"kind": "lottie", "asset": "anim"}}],
        }
    )


def _compositor(tmp_path: Path, payload: dict[str, Any]) -> Compositor:
    asset = tmp_path / "anim.json"
    asset.write_text(json.dumps(payload), encoding="utf-8")
    return Compositor(_timeline(), lambda ref: {"anim": asset}[ref])


def test_lottie_source_defaults() -> None:
    src = LottieSource.model_validate({"asset": "anim"})
    assert src.kind == "lottie" and src.speed == 1.0 and src.loop is False and src.start_s == 0.0


def test_lottie_start_delays_drawing(tmp_path: Path) -> None:
    # start_s gates drawing: before it the frame is transparent and no engine
    # is touched, so this works with or without thorvg installed.
    payload = _minimal_lottie()
    asset = tmp_path / "anim.json"
    asset.write_text(json.dumps(payload), encoding="utf-8")
    tl = _timeline().model_copy(
        update={
            "layers": [_timeline().layers[0].model_copy(update={"source": LottieSource(asset="anim", start_s=1.0)})]
        }
    )
    comp = Compositor(tl, lambda ref: asset)
    early = comp.source(tl.layers[0], 0)  # t = 0 < 1.0
    assert early.getbbox() is None
    comp.close()


@pytest.mark.parametrize("speed", [0.0, -1.0, 16.5, 17.0])
def test_lottie_source_speed_bounds(speed: float) -> None:
    with pytest.raises(ValidationError):
        LottieSource.model_validate({"asset": "anim", "speed": speed})


def test_lottie_source_speed_upper_bound_is_allowed() -> None:
    assert LottieSource.model_validate({"asset": "anim", "speed": 16}).speed == 16


def test_timeline_union_parses_lottie_kind() -> None:
    source = _timeline().layers[0].source
    assert isinstance(source, LottieSource)
    assert source.asset == "anim" and source.loop is False


@pytest.mark.parametrize(
    ("total", "duration", "t", "speed", "loop", "expected"),
    [
        (60.0, 2.0, 0.5, 1.0, False, 15.0),
        (60.0, 2.0, 10.0, 1.0, False, 59.0),
        (60.0, 2.0, 2.5, 1.0, True, 15.0),
        (60.0, 2.0, 1.0, 2.0, True, 0.0),
        (0.0, 0.0, 1.0, 2.0, False, 60.0),
        (10.0, 0.0, 1.0, 1.0, False, 9.0),
    ],
)
def test_lottie_frame_index(total: float, duration: float, t: float, speed: float, loop: bool, expected: float) -> None:
    assert _lottie_frame_index(total, duration, t, speed, loop, 30.0) == expected


@pytest.mark.skipif(THORVG_AVAILABLE, reason="thorvg installed")
def test_lottie_source_without_thorvg_raises(tmp_path: Path) -> None:
    comp = _compositor(tmp_path, _minimal_lottie())
    with pytest.raises(RuntimeError, match="lottie"):
        comp.source(comp.tl.layers[0], 0)


@pytest.mark.skipif(not THORVG_AVAILABLE, reason="thorvg not installed; install vicp[lottie]")
def test_lottie_source_renders_a_real_frame(tmp_path: Path) -> None:
    comp = _compositor(tmp_path, _minimal_lottie())
    layer = comp.tl.layers[0]
    first = comp.source(layer, 0)
    last = comp.source(layer, 59)
    comp.close()
    assert isinstance(first, Image.Image)
    assert first.size == (64, 64) and first.mode == "RGBA"
    assert first.getpixel((32, 32)) == (255, 0, 0, 255)
    # loop=False by default: past the animation's end the last frame stays posed,
    # and the returned image is a copy, unaffected by close()/canvas teardown.
    assert last.getpixel((32, 32)) == (255, 0, 0, 255)
