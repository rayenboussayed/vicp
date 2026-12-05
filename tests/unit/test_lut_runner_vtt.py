"""Tests for LUT, pipeline runner, VTT word timings."""

from __future__ import annotations

from pathlib import Path

from vicp.core.film.vtt import parse_vtt
from vicp.core.media.lut import load_cube
from vicp.core.pipelines import CheckpointStore, PipelineManifest, PipelineRunner, Stage


def test_vtt_word_timings() -> None:
    text = "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n<00:00:00.000>hello <00:00:01.000>world\n"
    vtt = parse_vtt(text)
    assert len(vtt.cues) == 1
    assert vtt.cues[0].words
    assert vtt.cues[0].words[0][2] == "hello"


def test_load_cube_identity(tmp_path: Path) -> None:
    from vicp.core.media.lut import apply_cube

    size = 2
    lines = ["TITLE identity", f"LUT_3D_SIZE {size}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(f"{r / (size - 1):.6f} {g / (size - 1):.6f} {b / (size - 1):.6f}")
    p = tmp_path / "id.cube"
    p.write_text("\n".join(lines) + "\n")
    lut = load_cube(p)
    assert lut is not None and lut["size"] == size
    from PIL import Image

    img = Image.new("RGB", (4, 4), (100, 150, 200))
    out = apply_cube(img, lut)
    assert out.size == (4, 4)


def test_pipeline_runner(tmp_path: Path) -> None:
    manifest = PipelineManifest(name="p", stages=[Stage(name="s1", human_gate=False)])
    store = CheckpointStore(tmp_path)
    runner = PipelineRunner(manifest, store)

    def handler(cp: object) -> object:
        from vicp.core.pipelines.runner import StageResult

        return StageResult(stage="s1", ok=True, data={"x": 1})

    res = runner.run({"s1": handler})  # type: ignore[arg-type]
    assert res and res[0].ok is True
