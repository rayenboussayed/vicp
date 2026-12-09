"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest3.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Each API was grepped across every ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. The suggested
``replay_run.frames_at``, ``film.parser.parse_film``, ``audio_mixer.atempo_chain``
and ``stage_skills.render_skill`` APIs are already covered by another memory
test, ``profile_list`` has no ``to_dict``, and no module exposes "evidence
bundles", so those are left out. What remains here, with partial coverage
elsewhere noted: ``media.lut.apply_cube`` (``test_memory_last.py`` covers format
sniffing and the HDR transfers), ``scene_components.caption_line``
(``test_memory_parity.py`` only checks ``text_card``), ``svg_scene`` hashing and
validation (``test_phase3_memory.py`` renders and caches), ``library_view``
serializing (``test_phase3_memory.py`` only scans), and the fully uncovered
``render_report``, ``fonts`` script helpers and ``bundle`` readers.
"""

from __future__ import annotations

import gc
import json
import tracemalloc
import weakref
import zipfile
from pathlib import Path

import numpy as np

MIB = 1024 * 1024


def test_media_lut_apply_cube_does_not_grow_memory() -> None:
    from PIL import Image

    from vicp.core.media.lut import apply_cube

    size = 5
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    red, green, blue = np.meshgrid(axis, axis, axis, indexing="ij")
    lut = {"table": np.stack([red, green, blue], axis=-1).astype(np.float32)}
    source = Image.new("RGBA", (8, 8), (10, 20, 30, 40))
    assert apply_cube(source, lut).mode == "RGB"  # warm-up: table sampling

    tracemalloc.start()
    for index in range(200):
        image = Image.new("RGB", (4 + index % 12, 4 + index % 8), (index % 256, 40, 60))
        result = apply_cube(image, lut)
        assert result.size == image.size and result.mode == "RGB"
    _, peak = tracemalloc.get_traced_memory()
    del image, result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20 * MIB
    assert current < 5 * MIB


def test_scene_components_caption_line_does_not_grow_memory() -> None:
    from vicp.core.scene_components import caption_line

    assert caption_line("warm-up").tag == "svg"  # warm-up

    # Nothing at module level may keep a node alive once the caller drops it.
    probe = caption_line("probe")
    node_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        node = caption_line(
            f"line {index}", width=720 + index % 360, height=120 + index % 120, font_size=24 + index % 32
        )
        assert node.tag == "svg" and len(node.children) == 2
    _, peak = tracemalloc.get_traced_memory()
    del node
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert node_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_svg_scene_hash_and_validate_do_not_grow_memory() -> None:
    from vicp.core.svg_scene import circle, group, rect, static_hash, svg, text, validate

    tree = svg(320, 180, [group([rect(0, 0, 10, 10, fill="#fff"), text(5, 5, "warm-up")])])
    assert validate(tree) == [] and static_hash(tree) > 0  # warm-up

    probe = svg(16, 16, [rect(0, 0, 4, 4)])
    tree_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        node = svg(
            320,
            180,
            [
                group([rect(0, 0, 10 + index % 50, 10, fill="#fff"), text(5, 5, f"frame {index}", size=12)]),
                group([circle(10, 10, 5 + index % 9, fill="#000")]),
                group([rect(index % 20, index % 30, 8, 8, rx=2.0, stroke="#123", stroke_width=1.5)]),
            ],
        )
        assert validate(node) == []
        assert static_hash(node) > 0
    _, peak = tracemalloc.get_traced_memory()
    del node, tree
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert tree_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_library_view_serialization_does_not_grow_memory() -> None:
    from vicp.core.library_view import LibraryEntry, filter_by_status, sort_by_recent, to_dict

    entries = [
        LibraryEntry(f"p{index}", f"/tmp/p{index}", ("draft", "done")[index % 2], float(index), index * 10)
        for index in range(50)
    ]
    assert len(to_dict(entries)) == 50  # warm-up

    # Serializing must not retain the entries themselves.
    probe = LibraryEntry("probe", "/tmp/probe", "draft", 0.0, 0)
    entry_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        batch = [
            LibraryEntry(f"p{step}", f"/tmp/p{step}", ("draft", "done")[step % 2], float(step + index), step)
            for step in range(index % 5)
        ]
        payload = to_dict(batch)
        recent = sort_by_recent(batch)
        drafts = filter_by_status(batch, "draft")
        assert len(payload) == len(batch)
        assert len(drafts) == sum(1 for entry in batch if entry.status == "draft")
        assert [entry.updated_at for entry in recent] == sorted((entry.updated_at for entry in batch), reverse=True)
    _, peak = tracemalloc.get_traced_memory()
    del batch, payload, recent, drafts
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert entry_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_render_report_promise_and_serialization_do_not_grow_memory() -> None:
    from vicp.core.render_report import RenderReport, to_dict, verify_promise

    report = RenderReport(path="out.mp4", ok=True, duration_s=10.0, has_video=True, has_audio=True)
    assert verify_promise(report, 5.0) == []  # warm-up

    probe = RenderReport(path="probe.mp4", ok=True)
    report_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(5000):
        current = RenderReport(
            path=f"out-{index % 7}.mp4",
            ok=index % 5 != 0,
            duration_s=float(index % 60),
            fps=30.0,
            width=1080,
            height=1920,
            has_video=True,
            has_audio=index % 2 == 0,
            frame_count=index,
            lufs=-14.0 - index % 5,
        )
        payload = to_dict(current)
        violations = verify_promise(current, 5.0)
        assert payload["path"] == current.path and payload["frame_count"] == index
        assert bool(violations) == (not current.ok or current.duration_s < 5.0 or not current.has_audio)
    _, peak = tracemalloc.get_traced_memory()
    del current, payload, violations, report
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert report_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_fonts_script_helpers_do_not_grow_memory() -> None:
    from vicp.core.fonts import dominant_script, has_rtl, scripts_in

    text = "Hello 你好 مرحبا"
    assert scripts_in(text) and dominant_script(text) == scripts_in(text)[0]  # warm-up

    tracemalloc.start()
    for index in range(5000):
        sample = "abc" * (index % 5) + "你好" * (index % 3) + "مرحبا" * (index % 2) + "かな" * (index % 4)
        found = scripts_in(sample)
        assert found and found[0] == dominant_script(sample)
        assert has_rtl(sample) == ("مرحبا" in sample)
        assert scripts_in("") == ["LATIN"]
    _, peak = tracemalloc.get_traced_memory()
    del found, sample
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_bundle_readers_do_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.bundle import list_entries, read_manifest

    archive = tmp_path / "bundle.zip"
    manifest = {"version": 1, "files": [{"name": "clip.mp4", "bytes": 3}]}
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("manifest.json", json.dumps(manifest))
        handle.writestr("clip.mp4", b"abc")
    assert read_manifest(archive) == manifest  # warm-up
    assert read_manifest(tmp_path / "missing.zip") is None
    assert list_entries(tmp_path / "missing.zip") == []

    tracemalloc.start()
    for _ in range(1000):
        loaded = read_manifest(archive)
        names = list_entries(archive)
        assert loaded == manifest
        assert names == ["manifest.json", "clip.mp4"]
    _, peak = tracemalloc.get_traced_memory()
    del loaded, names
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB
