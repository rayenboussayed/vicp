"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest9.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Of the suggested
APIs, ``rig_player.render_frame`` is already exercised by
``test_memory_latest9.py``, ``chroma_key.apply_key`` does not exist
(``chroma_key`` only has ``plan`` / ``validate`` / ``ffmpeg_filter`` /
``to_dict``, covered by ``test_memory_final3.py``), ``actions.ActionRegistry``
by ``test_memory_latest8.py``, ``job_events.latest`` by
``test_memory_latest7.py``, ``interchange.to_edl`` by
``test_memory_current.py``, ``checkpoint.can_complete`` by
``test_memory_latest6.py``, and ``plugin_runtime.call_plugin_tool`` sits in a
module ``test_memory_latest8.py`` already imports; there is no ``blend``
module at all - all left out. What remains here is uncovered: ``assets``,
``catalog``, ``sandbox``, ``uploads``, ``media.qc``, ``media.ffmpeg``,
``scene_detect`` and ``visual_qa``.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

import pytest

MIB = 1024 * 1024


def test_asset_store_ingest_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.assets import AssetStore, check_name, kind_of
    from vicp.core.db import Store

    store = Store(tmp_path / "assets.db")
    assets = AssetStore(tmp_path / "assets", store)
    payload = b"\x89PNG" + b"x" * 512
    blob = assets.ingest_bytes(payload, "png")  # warm-up
    assert blob.kind == "image" and blob.size == len(payload)
    assert assets.ingest_bytes(payload, "png").sha256 == blob.sha256

    probe = AssetStore(tmp_path / "probe", store)
    store_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(300):
        data = payload + bytes([index % 251])
        blob = assets.ingest_bytes(data, "png")
        assert blob.size == len(data)
        assert kind_of("MP4") == "video"
        assert check_name(f"asset-{index}") == f"asset-{index}"
        if index % 100 == 0:
            with pytest.raises(ValueError):
                kind_of("exe")
            with pytest.raises(ValueError):
                check_name("bad name")
    assert assets.gc() > 0
    _, peak = tracemalloc.get_traced_memory()
    del blob
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    store.close()

    assert store_ref() is None
    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_catalog_lookups_do_not_grow_memory() -> None:
    from vicp.core.catalog import asset_refs, catalog, check_timeline, font_refs
    from vicp.core.schemas import AudioTrack, Layer, TextSource, Timeline

    timeline = Timeline(
        duration_f=30,
        layers=[Layer(id="title", start_f=0, end_f=10, source=TextSource(text="Hello", font="Inter"))],
        audio=[AudioTrack(asset="music.wav", role="music")],
    )
    assert catalog("effects")["effects"]  # warm-up
    check_timeline(timeline)

    tracemalloc.start()
    for _ in range(2000):
        effects = catalog("effects")
        assert "brightness" in {item["name"] for item in effects["effects"]}
        assert asset_refs(timeline) == {"music.wav"}
        assert font_refs(timeline) == {"Inter"}
        check_timeline(timeline)
    _, peak = tracemalloc.get_traced_memory()
    del effects
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_sandbox_validate_does_not_grow_memory() -> None:
    from vicp.core.sandbox import SourceError, digest, validate

    source = "import numpy as np\n\ndef run(frame, t, params):\n    return frame\n"
    validate("frame_echo", source)  # warm-up

    tracemalloc.start()
    for index in range(2000):
        validate(f"frame_echo_{index % 10}", source)
        assert digest(source) == digest(source)
        if index % 500 == 0:
            with pytest.raises(SourceError):
                validate("broken", "def run(:\n")
            with pytest.raises(SourceError):
                validate("forbidden", "import os\n\ndef run(x):\n    return os.getcwd()\n")
            with pytest.raises(SourceError):
                validate("no_run", "value = 1\n")
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_upload_store_streaming_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.db import Store
    from vicp.core.uploads import UploadedFile, UploadStore

    store = Store(tmp_path / "uploads.db")
    uploads = UploadStore(tmp_path / "uploads", store)
    chunks = [b"x" * 256] * 4
    saved = uploads.save_stream("session1", "clip.txt", chunks, 1 << 20)  # warm-up
    assert saved.is_file()

    probe = UploadedFile(session_id="s", name="n.txt", path=saved, sha256="0" * 64, size=1, ext="txt", kind="data")
    file_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(200):
        saved = uploads.save_stream(f"session{index % 3}", f"clip{index % 4}.txt", chunks, 1 << 20)
        assert saved.is_file() and saved.stat().st_size == 1024
    _, peak = tracemalloc.get_traced_memory()
    del saved
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    store.close()

    assert file_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_qc_pace_stats_does_not_grow_memory() -> None:
    import numpy as np

    from vicp.core.media.qc import flash_scan, pace_stats

    diff = np.abs(np.random.default_rng(0).normal(3, 10, 300)).astype(np.float32)
    luma = np.random.default_rng(1).uniform(0, 255, 300).astype(np.float32)
    assert pace_stats(diff, luma)["dur_s"] == 10  # warm-up
    assert flash_scan(luma)["flashes"] >= 0

    tracemalloc.start()
    for index in range(500):
        stats = pace_stats(diff, luma if index % 2 else None)
        assert stats["dur_s"] == 10 and stats["moving_pct"] >= 0
        flashes = flash_scan(luma, jump=20.0 + index % 20)
        assert flashes["max_flashes_per_s"] >= 0
    _, peak = tracemalloc.get_traced_memory()
    del stats, flashes
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_ffmpeg_encoder_args_do_not_grow_memory() -> None:
    from vicp.core.media.ffmpeg import encoder_args

    assert encoder_args("libx264", 18, "medium") == ["-preset", "medium", "-crf", "18"]  # warm-up

    tracemalloc.start()
    for index in range(5000):
        crf = index % 51
        args = encoder_args("libx264", crf, "slow")
        assert args[-1] == str(crf)
        if index % 1000 == 0:
            for encoder in ("h264_nvenc", "h264_qsv", "h264_videotoolbox"):
                assert encoder_args(encoder, 20, "slow")
    _, peak = tracemalloc.get_traced_memory()
    del args
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_scene_detect_missing_file_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.scene_detect import Scene, SceneDetection, detect_scenes

    missing = tmp_path / "missing.mp4"
    assert detect_scenes(missing).scenes == []  # warm-up

    probe = Scene(start_s=0.0, end_s=1.5)
    scene_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        detection = detect_scenes(missing, threshold=(index % 10) / 10)
        assert isinstance(detection, SceneDetection)
        assert detection.scenes == [] and detection.count == 0
        assert Scene(start_s=1.0, end_s=3.0).duration_s == 2.0
    _, peak = tracemalloc.get_traced_memory()
    del detection
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert scene_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_visual_qa_missing_file_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.visual_qa import VisualQAResult, visual_qa

    missing = tmp_path / "missing.mp4"
    assert visual_qa(missing).ok is False  # warm-up

    probe = VisualQAResult(ok=True)
    result_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        result = visual_qa(missing)
        assert result.ok is False
        assert result.issues == ["file not found"]
        assert result.frame_count == 0
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert result_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
