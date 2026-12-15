"""Skia backend tests — skipped on hosts without skia (needs libegl1)."""

from __future__ import annotations

import pytest


def _skia_importable() -> bool:
    try:
        import skia  # noqa: F401

        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _skia_importable(), reason="skia not importable (needs libegl1)")


def test_skia_canvas_round_trip() -> None:
    import numpy as np

    from vicp.core.media.skia_canvas import SkiaCanvas, skia_available

    assert skia_available()
    canvas = SkiaCanvas(64, 64)
    canvas.clear((10, 20, 30, 255))
    canvas.draw_circle(32, 32, 12, (255, 0, 0, 255))
    arr = canvas.to_numpy()
    assert arr.shape == (64, 64, 4)
    assert arr.dtype == np.uint8
    # red circle centre pixel is red
    assert arr[32, 32, 0] > 200
    canvas.close()


def test_skia_canvas_to_rgb() -> None:

    from vicp.core.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(32, 32)
    rgb = canvas.to_rgb()
    assert rgb.shape == (32, 32, 3)
    canvas.close()


def test_skia_exports() -> None:
    from vicp.core.media import SkiaCanvas as exported

    assert exported is not None


def test_make_canvas_cpu_fallback() -> None:
    from vicp.core.media.skia_canvas import make_canvas, skia_available

    if not skia_available():
        pytest.skip("skia not available")
    canvas = make_canvas(16, 16, gpu=False)
    assert canvas.gpu is False
    arr = canvas.to_numpy()
    assert arr.shape == (16, 16, 4)
    canvas.close()


_SHADER = """
uniform float amount;
half4 main(float2 coord) {
    return half4(amount, coord.x / 64.0, 0.25, 1.0);
}
"""


def test_draw_shader_renders_uniforms() -> None:
    from vicp.core.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(64, 64)
    canvas.draw_shader(_SHADER, [1.0])
    canvas.draw_shader(_SHADER, [0.5])  # second call reuses the compiled effect
    canvas.draw_shader(_SHADER, [1.0])
    arr = canvas.to_numpy()
    assert arr[0, 0, 0] == 255  # amount * 255
    assert arr[0, 63, 1] > arr[0, 0, 1]  # coord.x gradient
    canvas.close()


def test_draw_shader_rejects_bad_input() -> None:
    import pytest

    from vicp.core.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(8, 8)
    with pytest.raises(ValueError, match="non-empty"):
        canvas.draw_shader("  ", [])
    with pytest.raises(ValueError, match="failed to compile"):
        canvas.draw_shader("not sksl", [])
    with pytest.raises(ValueError, match="expects 1 uniform"):
        canvas.draw_shader(_SHADER, [])
    with pytest.raises(ValueError, match="generative shaders only"):
        canvas.draw_shader("uniform shader src; half4 main(float2 c) { return src.eval(c); }", [])
    canvas.close()


def test_draw_shader_none_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    import skia

    from vicp.core.media.skia_canvas import SkiaCanvas

    monkeypatch.setattr(skia.RuntimeEffect, "MakeForShader", staticmethod(lambda _sksl: None))
    canvas = SkiaCanvas(8, 8)
    with pytest.raises(ValueError, match="failed to compile"):
        canvas.draw_shader("half4 main(float2 c) { return half4(1); }", [])
    canvas.close()


def test_draw_shader_unknown_uniform_type(monkeypatch: pytest.MonkeyPatch) -> None:
    import skia

    from vicp.core.media.skia_canvas import SkiaCanvas

    class _Uniform:
        type = type("T", (), {"name": "kWeird"})()

    class _Effect:
        def children(self) -> list[object]:
            return []

        def uniforms(self) -> list[object]:
            return [_Uniform()]

    monkeypatch.setattr(skia.RuntimeEffect, "MakeForShader", staticmethod(lambda _s: _Effect()))
    canvas = SkiaCanvas(8, 8)
    with pytest.raises(ValueError, match="unsupported shader uniform type"):
        canvas.draw_shader("half4 main(float2 c) { return half4(1); }", [])
    canvas.close()


def test_draw_shader_uniform_type_errors() -> None:
    from vicp.core.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(8, 8)
    # int uniforms are packed as int32; an out-of-range value fails loudly
    with pytest.raises(ValueError, match="invalid shader uniform"):
        canvas.draw_shader("uniform int i; half4 main(float2 c) { return half4(i); }", [1e40])
    # float overflow
    with pytest.raises(ValueError, match="invalid shader uniform"):
        canvas.draw_shader("uniform float f; half4 main(float2 c) { return half4(f); }", [1e40])
    # Uniform arrays pack one slot block per element: 2 x float4 = 8 values.
    canvas.draw_shader("uniform float4 arr[2]; half4 main(float2 c) { return arr[0] + arr[1]; }", [0.0] * 8)
    with pytest.raises(ValueError, match="shader expects 8 uniform values, got 4"):
        canvas.draw_shader("uniform float4 arr[2]; half4 main(float2 c) { return arr[0]; }", [0.0, 0.0, 0.0, 0.0])
    canvas.close()


def test_draw_shader_rejected_uniform_data(monkeypatch: pytest.MonkeyPatch) -> None:
    import skia

    from vicp.core.media.skia_canvas import SkiaCanvas

    class _Uniform:
        name = "f"
        type = type("T", (), {"name": "kFloat"})()

    class _Effect:
        def children(self) -> list[object]:
            return []

        def uniforms(self) -> list[object]:
            return [_Uniform()]

        def makeShader(self, _data: object) -> None:
            return None

    monkeypatch.setattr(skia.RuntimeEffect, "MakeForShader", staticmethod(lambda _s: _Effect()))
    canvas = SkiaCanvas(8, 8)
    with pytest.raises(ValueError, match="rejected the uniform data"):
        canvas.draw_shader("uniform float f; half4 main(float2 c) { return half4(f); }", [1.0])
    canvas.close()


def test_uniform_array_counts_parse_declarations() -> None:
    from vicp.core.media.skia_canvas import SkiaCanvas

    src = (
        "uniform float4 arr[2]; // uniform float hidden[9];\n"
        "uniform float plain; /* uniform int ghost[3]; */ uniform int ids[3];"
    )
    assert SkiaCanvas._array_counts(src) == {"arr": 2, "plain": 1, "ids": 3}
