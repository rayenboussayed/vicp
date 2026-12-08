"""Tests for .ctf/.clf LUT parsing, format detection and HDR transfer helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from vicp.core.color_grade import apply_lut
from vicp.core.media.lut import (
    apply_cube,
    detect_format,
    load_clf,
    load_ctf,
    load_cube,
    load_lut,
    to_sdr,
    transfer_from_hlg,
    transfer_from_pq,
)

CTF_XML = """<?xml version="1.0" encoding="UTF-8"?>
<ProcessList id="ctf-test" version="1.2" compCLR="0">
  <ColorCorrection id="grade">
    <SOPNode>
      <Slope>1 1 1</Slope>
      <Offset>0 0 0</Offset>
      <Power>1 1 1</Power>
    </SOPNode>
    <SatNode>
      <Saturation>1</Saturation>
    </SatNode>
  </ColorCorrection>
  <LUT1D id="line" inBitDepth="10i" outBitDepth="10i">
    <Array dim="2 3">
      0 0 0
      1023 1023 1023
    </Array>
  </LUT1D>
</ProcessList>
"""

CLF_XML = """<?xml version="1.0" encoding="UTF-8"?>
<ProcessList id="clf-test" version="3.0" compCLR="0">
  <LUT3D id="cube" interpolation="trilinear" inBitDepth="32f" outBitDepth="32f">
    <Array dim="2 2 2 3">
      0 0 0
      1 0 0
      0 1 0
      1 1 0
      0 0 1
      1 0 1
      0 1 1
      1 1 1
    </Array>
  </LUT3D>
</ProcessList>
"""


def _identity_cube(path: Path, size: int = 2) -> dict[str, Any]:
    lines = ["TITLE identity", f"LUT_3D_SIZE {size}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(f"{r / (size - 1):.6f} {g / (size - 1):.6f} {b / (size - 1):.6f}")
    path.write_text("\n".join(lines) + "\n")
    lut = load_cube(path)
    assert lut is not None
    return lut


def _xml_lut(entries: str, dim: str = "2 3", in_depth: str = "10i", out_depth: str = "10i") -> str:
    return (
        f'<ProcessList version="1.2"><LUT1D inBitDepth="{in_depth}" outBitDepth="{out_depth}">'
        f'<Array dim="{dim}">{entries}</Array></LUT1D></ProcessList>'
    )


def _clip(tmp_path: Path) -> Path:
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=5:duration=0.4",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )
    return clip


# --- detect_format -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [("grade.cube", "cube"), ("grade.CTF", "ctf"), ("grade.clf", "clf"), ("grade.CLF", "clf")],
)
def test_detect_format_by_extension(tmp_path: Path, name: str, expected: str) -> None:
    assert detect_format(tmp_path / name) == expected


def test_detect_format_by_content(tmp_path: Path) -> None:
    assert detect_format("TITLE x\nLUT_3D_SIZE 2\n0 0 0\n") == "cube"
    assert detect_format("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n") == "cube"
    assert detect_format(CTF_XML) == "ctf"
    assert detect_format(CLF_XML) == "clf"
    unknown_suffix = tmp_path / "grade.lut"
    unknown_suffix.write_text(CLF_XML)
    assert detect_format(unknown_suffix) == "clf"


def test_detect_format_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="unrecognized LUT format"):
        detect_format("definitely not a lut")


# --- XML parsing -------------------------------------------------------------------------------


def test_load_ctf_lut1d_matches_equivalent_cube(tmp_path: Path) -> None:
    path = tmp_path / "identity.ctf"
    path.write_text(CTF_XML)
    lut = load_ctf(path)
    cube = _identity_cube(tmp_path / "identity.cube")
    assert lut is not None
    assert lut["size"] == 2
    np.testing.assert_array_equal(lut["table"], cube["table"])
    img = Image.new("RGB", (5, 5), (100, 150, 200))
    np.testing.assert_array_equal(np.asarray(apply_cube(img, lut)), np.asarray(apply_cube(img, cube)))


def test_load_clf_lut3d_matches_equivalent_cube(tmp_path: Path) -> None:
    path = tmp_path / "identity.clf"
    path.write_text(CLF_XML)
    lut = load_clf(path)
    cube = _identity_cube(tmp_path / "identity.cube")
    assert lut is not None
    assert lut["size"] == 2
    np.testing.assert_array_equal(lut["table"], cube["table"])


def test_load_clf_with_namespaced_xml(tmp_path: Path) -> None:
    path = tmp_path / "namespaced.clf"
    path.write_text(CLF_XML.replace("<ProcessList", '<ProcessList xmlns="urn:example:clf"'))
    lut = load_clf(path)
    assert lut is not None and lut["size"] == 2


def test_load_lut_dispatches_every_format(tmp_path: Path) -> None:
    _identity_cube(tmp_path / "identity.cube")
    (tmp_path / "identity.ctf").write_text(CTF_XML)
    (tmp_path / "identity.clf").write_text(CLF_XML)
    for name in ("identity.cube", "identity.ctf", "identity.clf"):
        parsed = load_lut(tmp_path / name)
        assert parsed is not None and parsed["size"] == 2
    assert load_lut(tmp_path / "missing.cube") is None
    (tmp_path / "garbage.lut").write_text("nope")
    assert load_lut(tmp_path / "garbage.lut") is None


def test_load_ctf_undoes_output_bit_depth(tmp_path: Path) -> None:
    path = tmp_path / "scale.ctf"
    path.write_text(_xml_lut("0 0 0 1023 511 0"))
    lut = load_ctf(path)
    assert lut is not None
    np.testing.assert_allclose(lut["table"][1, 1, 1], (1.0, 511 / 1023, 0.0), rtol=1e-6)


def test_load_clf_float_depth_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "float.clf"
    path.write_text(_xml_lut("0 0 0 0.25 0.5 0.75", out_depth="32f"))
    lut = load_clf(path)
    assert lut is not None
    np.testing.assert_allclose(lut["table"][1, 1, 1], (0.25, 0.5, 0.75), rtol=1e-6)


def test_lut1d_resampled_to_grid_cap(tmp_path: Path) -> None:
    count = 100
    entries = "\n".join(f"{i / (count - 1)} {i / (count - 1)} {i / (count - 1)}" for i in range(count))
    path = tmp_path / "big.ctf"
    path.write_text(_xml_lut(entries, dim=f"{count} 3", out_depth="32f"))
    lut = load_ctf(path)
    assert lut is not None
    assert lut["size"] == 65


def test_multiple_lut_nodes_compose_in_document_order(tmp_path: Path) -> None:
    xml = (
        "<ProcessList>"
        '<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">0 0 0 0.25 0.25 0.25 1 1 1</Array></LUT1D>'
        '<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="2 3">0 0 0 1 1 1</Array></LUT1D>'
        "</ProcessList>"
    )
    path = tmp_path / "compose.ctf"
    path.write_text(xml)
    lut = load_ctf(path)
    cube = _identity_cube(tmp_path / "identity.cube")
    assert lut is not None
    assert lut["size"] == 2  # the second node's grid wins
    np.testing.assert_allclose(lut["table"], cube["table"], atol=1e-6)


@pytest.mark.parametrize(
    ("xml", "match"),
    [
        ("<ProcessList><LUT1D></ProcessList>", "invalid LUT XML"),
        ('<ProcessList><LUT1D inBitDepth="32f" outBitDepth="32f"></LUT1D></ProcessList>', "no Array data"),
        (
            '<ProcessList><LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="2 3">0 0 0</Array>'
            "</LUT1D></ProcessList>",
            "does not match",
        ),
        (
            '<ProcessList><LUT1D inBitDepth="33x" outBitDepth="32f"><Array dim="2 3">0 0 0 1 1 1</Array>'
            "</LUT1D></ProcessList>",
            "unsupported LUT bit depth",
        ),
        (
            '<ProcessList><LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="2 3">0 0 red 1 1 1</Array>'
            "</LUT1D></ProcessList>",
            "not numeric",
        ),
        (
            '<ProcessList><LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="2 2 1 3">'
            "0 0 0 1 1 1 0 0 0 1 1 1</Array></LUT3D></ProcessList>",
            "LUT3D Array dim",
        ),
        (
            '<ProcessList><LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="1 3">0 0 0</Array>'
            "</LUT1D></ProcessList>",
            "LUT1D Array dim",
        ),
        (
            '<ProcessList><LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="two 3">0 0 0 1 1 1</Array>'
            "</LUT1D></ProcessList>",
            "invalid dim",
        ),
    ],
)
def test_malformed_xml_raises(tmp_path: Path, xml: str, match: str) -> None:
    path = tmp_path / "bad.ctf"
    path.write_text(xml)
    with pytest.raises(ValueError, match=match):
        load_ctf(path)


def test_xml_without_lut_nodes_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "empty.clf"
    path.write_text('<ProcessList version="3.0"><Description>no lut</Description></ProcessList>')
    assert load_clf(path) is None
    assert load_clf(tmp_path / "missing.clf") is None


def test_xml_with_doctype_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "doctype.ctf"
    path.write_text(
        '<!DOCTYPE ProcessList [<!ENTITY x "0">]>'
        '<ProcessList><LUT1D><Array dim="2 3">&x; 0 0 1 1 1</Array></LUT1D></ProcessList>'
    )
    with pytest.raises(ValueError, match="DTDs and entity declarations"):
        load_ctf(path)


def test_missing_bit_depth_defaults_to_unit_scale(tmp_path: Path) -> None:
    path = tmp_path / "plain.clf"
    path.write_text('<ProcessList><LUT1D><Array dim="2 3">0 0 0 0.5 0.5 0.5</Array></LUT1D></ProcessList>')
    lut = load_clf(path)
    assert lut is not None
    np.testing.assert_allclose(lut["table"][1, 1, 1], (0.5, 0.5, 0.5))


# --- HDR transfers -----------------------------------------------------------------------------


@pytest.mark.parametrize("decode", [transfer_from_hlg, transfer_from_pq])
def test_hdr_decode_monotonic_and_endpoints(decode: Any) -> None:
    x = np.linspace(0.0, 1.0, 257)
    linear = decode(x)
    assert linear.shape == x.shape
    assert np.all((linear >= 0) & (linear <= 1))
    assert linear[0] == 0.0
    assert float(linear[-1]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(linear) >= 0)
    sdr = to_sdr(linear)
    assert np.all((sdr >= 0) & (sdr <= 1))
    assert sdr[0] == 0.0
    assert float(sdr[-1]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(sdr) >= 0)


def test_hlg_decode_midpoint_and_clipping() -> None:
    assert float(transfer_from_hlg(0.5)) == pytest.approx(1 / 12, rel=1e-6)
    assert float(transfer_from_hlg(-0.5)) == 0.0
    assert float(transfer_from_hlg(1.5)) == pytest.approx(1.0, abs=1e-6)


def test_pq_decode_reference_levels() -> None:
    # ST 2084 code values for 100 cd/m^2 (SDR white) and 10 000 cd/m^2.
    assert float(transfer_from_pq(0.50807842)) == pytest.approx(0.01, abs=1e-4)
    assert float(transfer_from_pq(1.0)) == pytest.approx(1.0, abs=1e-6)
    assert float(transfer_from_pq(-1.0)) == 0.0


# --- apply_lut ---------------------------------------------------------------------------------


def test_apply_lut_default_command_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("vicp.core.color_grade.subprocess.run", fake_run)
    lut = tmp_path / "identity.cube"
    _identity_cube(lut)
    assert apply_lut("in.mp4", lut, "out.mp4")["ok"] is True
    assert apply_lut("in.mp4", lut, "out.mp4", input_transfer="sdr")["ok"] is True
    expected = [shutil.which("ffmpeg"), "-y", "-i", "in.mp4", "-vf", f"lut3d='{lut}'", "out.mp4"]
    assert calls == [expected, expected]


def test_apply_lut_real_clip_sdr_and_hdr(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    _identity_cube(tmp_path / "identity.cube")
    (tmp_path / "identity.ctf").write_text(CTF_XML)
    for lut_name, transfer in (("identity.cube", "sdr"), ("identity.cube", "hlg"), ("identity.ctf", "pq")):
        out = tmp_path / f"out-{lut_name}-{transfer}.mp4"
        result = apply_lut(clip, tmp_path / lut_name, out, input_transfer=transfer)
        assert result["ok"] is True, result
        assert out.stat().st_size > 0


def test_apply_lut_rejects_unknown_transfer() -> None:
    with pytest.raises(ValueError, match="input_transfer"):
        apply_lut("in.mp4", "lut.cube", "out.mp4", input_transfer="dolby")


def test_apply_lut_malformed_ctf_returns_error(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    bad = tmp_path / "bad.ctf"
    bad.write_text("<ProcessList><LUT1D></ProcessList>")
    result = apply_lut(clip, bad, tmp_path / "out.mp4")
    assert result["ok"] is False
    assert "invalid LUT XML" in str(result["error"])


def test_apply_lut_xml_without_lut_returns_error(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    empty = tmp_path / "empty.clf"
    empty.write_text('<ProcessList version="3.0"></ProcessList>')
    result = apply_lut(clip, empty, tmp_path / "out.mp4")
    assert result["ok"] is False
    assert "invalid lut" in str(result["error"])


def test_apply_lut_unrecognized_lut_returns_error(tmp_path: Path) -> None:
    clip = _clip(tmp_path)
    garbage = tmp_path / "garbage.lut"
    garbage.write_text("not a lut")
    result = apply_lut(clip, garbage, tmp_path / "out.mp4")
    assert result["ok"] is False
    assert "unrecognized LUT format" in str(result["error"])


def test_identity_cube_preserves_rgb() -> None:
    """Regression: the .cube table is stored red-fastest, so sampling must not swap R and B."""
    import tempfile
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from vicp.core.media.lut import apply_cube, load_cube

    lines = ["LUT_3D_SIZE 2"]
    for b in (0.0, 1.0):
        for g in (0.0, 1.0):
            for r in (0.0, 1.0):
                lines.append(f"{r} {g} {b}")
    with tempfile.NamedTemporaryFile("w", suffix=".cube", delete=False, encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        path = handle.name
    try:
        lut = load_cube(path)
    finally:
        Path(path).unlink()
    assert lut is not None
    colors = [(255, 0, 0), (0, 0, 255), (12, 200, 77), (0, 0, 0), (255, 255, 255)]
    for color in colors:
        out = apply_cube(Image.new("RGB", (1, 1), color), lut).getpixel((0, 0))
        assert out == color, (color, out)

    # A channel-swapping LUT must move red to blue, proving the convention is applied.
    swap = {"size": 2, "table": np.zeros((2, 2, 2, 3), dtype=np.float32)}
    for b in range(2):
        for g in range(2):
            for r in range(2):
                swap["table"][b, g, r] = (b, g, r)
    out = apply_cube(Image.new("RGB", (1, 1), (255, 0, 0)), swap).getpixel((0, 0))
    assert out == (0, 0, 255)
