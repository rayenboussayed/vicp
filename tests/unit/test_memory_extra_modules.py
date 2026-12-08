"""Memory smoke tests for further core modules: bounded state, no retained payloads.

Same style as ``test_memory_more_modules.py`` and ``test_memory_core_extra.py``: a
warm-up call so module imports and shared caches are not counted as growth, then
``tracemalloc`` over a repeated loop, plus a weakref where retention is the risk.
Bounds are deliberately generous (whole mebibytes, never absolute allocation
counts) - these tests catch leaks and unbounded growth, they do not measure
exact allocations.

Modules already exercised by the other memory files are skipped on purpose:
``chapters`` (``test_memory_core_extra.py``), ``loudness`` (``test_memory_more_modules.py``),
``editor_state`` (``test_phase3_memory.py``) and ``profiles`` / ``pipelines.manifest`` /
``film.parser`` (``test_memory_core.py``). ``profile_list`` and ``media_profiles`` are
separate modules from ``profiles`` and are covered here.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

MIB = 1024 * 1024


def test_localize_plan_does_not_grow_memory() -> None:
    from vicp.core.localize import estimate_cost, plan_localization, rtl_locales, validate_locale

    plan = plan_localization("en", ["es", "ja", "ar"])
    estimate_cost(plan, 12.5)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        planned = plan_localization("en", ["es", "ja", f"extra-{i % 7}"], dub=bool(i % 2))
        estimate_cost(planned, 12.5)
        validate_locale("ar")
        rtl_locales()
    _, peak = tracemalloc.get_traced_memory()
    del planned
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_thumbnail_planning_does_not_grow_memory() -> None:
    from vicp.core.thumbnails import candidate_frames, choose, plan_thumbnail

    scenes = [(i * 20.0, i * 20.0 + 18.0) for i in range(30)]
    plan_thumbnail(600.0, scenes)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        planned = plan_thumbnail(600.0 + i % 50, scenes, n=5 + i % 3)
        choose(candidate_frames(600.0), 600.0)
    _, peak = tracemalloc.get_traced_memory()
    del planned
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_watermark_overlay_filter_does_not_grow_memory() -> None:
    from vicp.core.watermark import Watermark, ffmpeg_args, overlay_filter, validate

    watermark = Watermark(image_path="logo.png", position="bottom_right", opacity=0.8, scale=0.15, margin_px=24)
    overlay_filter(watermark, 1920, 1080)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        fragment = overlay_filter(watermark, 1080 + i % 100, 1920 - i % 100)
        ffmpeg_args(watermark, 1920, 1080)
        validate(watermark)
    _, peak = tracemalloc.get_traced_memory()
    del fragment
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_profile_list_lookup_does_not_grow_memory() -> None:
    from vicp.core.profile_list import ffmpeg_output_args, get_profile, list_profiles, validate_profile

    profile = get_profile("tiktok")
    assert profile is not None
    ffmpeg_output_args(profile)  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        found = get_profile("tiktok")
        assert found is not None
        ffmpeg_output_args(found)
        validate_profile(found)
        list_profiles()
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_media_profiles_do_not_grow_memory() -> None:
    from vicp.core.media_profiles import get_profile, list_profiles

    profile = get_profile("youtube_landscape")
    assert profile is not None
    profile.ffmpeg_output_args()  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        found = get_profile("youtube_landscape")
        assert found is not None
        found.ffmpeg_output_args()
        list_profiles()
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_proxy_media_plan_does_not_grow_memory() -> None:
    from vicp.core.proxy_media import ffmpeg_args, plan, to_dict, validate

    spec = plan(3840, 2160, "half")
    assert spec.height == 720
    ffmpeg_args(spec, "source.mp4", "proxy.mp4")  # warm-up

    tracemalloc.start()
    for i in range(2000):
        planned = plan(3840 - i % 100, 2160, "half")
        ffmpeg_args(planned, "source.mp4", "proxy.mp4")
        validate(planned)
        to_dict(planned)
    _, peak = tracemalloc.get_traced_memory()
    del planned
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_multicam_plan_switches_does_not_grow_memory() -> None:
    from vicp.core.multicam import Angle, plan_switches, to_dict, validate

    angles = [Angle(f"cam-{i}", i * 0.5, 60.0) for i in range(4)]
    plan_switches(angles, 120.0)  # warm-up

    tracemalloc.start()
    for i in range(1000):
        planned = plan_switches(angles, 120.0 + i % 30, switch_every_s=4.0 + i % 5)
        validate(planned)
        to_dict(planned)
    _, peak = tracemalloc.get_traced_memory()
    del planned
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_multicam_plans_are_collectable() -> None:
    from vicp.core.multicam import Angle, plan_switches

    angles = [Angle(f"cam-{i}", 0.0, 60.0) for i in range(3)]
    refs = []
    for _ in range(500):
        planned = plan_switches(angles, 120.0)
        refs.append(weakref.ref(planned))
    del planned
    gc.collect()

    # No module-level cache may hold on to a planned switch list.
    assert [ref for ref in refs if ref() is not None] == []


def test_face_tracking_does_not_grow_memory() -> None:
    from vicp.core.face_tracking import Box, primary_track, smooth_track, to_dict, track_faces

    detections = []
    for frame in range(50):
        base = 100.0 + frame * 2.0
        detections.append([Box(base, 80.0, 40.0, 40.0), Box(base + 200.0, 90.0, 30.0, 30.0)])
    track_faces(detections)  # warm-up

    tracemalloc.start()
    for _ in range(500):
        tracks = track_faces(detections)
        primary_track(tracks)
        for tracked in tracks:
            smooth_track(tracked)
        to_dict(tracks)
    _, peak = tracemalloc.get_traced_memory()
    del tracks
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 10 * MIB


def test_plugin_manifest_parse_does_not_grow_memory() -> None:
    from vicp.core.plugin_manifest import parse_manifest, to_dict, validate_manifest

    data: dict[str, object] = {
        "name": "my-plugin",
        "version": "1.2.0",
        "kind": "effect",
        "entry": "index.js",
        "capabilities": ["render", "capture"],
        "description": "does things",
    }
    parse_manifest(data)  # warm-up

    tracemalloc.start()
    for i in range(2000):
        manifest = parse_manifest({**data, "version": f"1.{i % 10}.0"})
        validate_manifest(manifest)
        to_dict(manifest)
    _, peak = tracemalloc.get_traced_memory()
    del manifest
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 5 * MIB
    assert current < 5 * MIB


def test_editor_commands_search_does_not_grow_memory() -> None:
    from vicp.core.editor_commands import by_category, executable, find, search, to_dict, validate_registry

    command = find("split")
    assert command is not None
    search("clip")  # warm-up

    tracemalloc.start()
    for _ in range(2000):
        search("")
        search("clip")
        by_category("edit")
        executable(command, 2)
        validate_registry()
        to_dict(command)
    _, peak = tracemalloc.get_traced_memory()
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert validate_registry() == []
    assert peak < 5 * MIB
    assert current < 5 * MIB
