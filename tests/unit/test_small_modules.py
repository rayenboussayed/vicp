"""Edge-case tests for small core modules (metrics, reframe, gates, registries, ONNX)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vicp.core.image_metrics import analyze_image
from vicp.core.playback import ClipTransform, VolumePoint
from vicp.core.reframe import ReframePlan, plan_reframe
from vicp.core.schemas import AudioTrack, Layer, TextSource, Timeline
from vicp.core.subtitle_sync import Cue, check_sync
from vicp.core.timeline_edit import (
    add_fade,
    append_audio,
    find_layer,
    reorder,
    set_audio_gain,
    set_enabled,
    split,
    summary,
    trim,
)
from vicp.core.transcript import parse_transcript, to_srt, to_words


def _save(tmp_path: Path, name: str, image: Image.Image) -> str:
    path = tmp_path / name
    image.save(path)
    return str(path)


def test_image_metrics_media_head(media: dict[str, Path]) -> None:
    metrics = analyze_image(str(media["head"]))
    assert (metrics.width, metrics.height) == (64, 48)
    assert 0.0 <= metrics.brightness <= 255.0
    assert metrics.contrast > 0.0
    assert metrics.colorfulness > 0.0


def test_image_metrics_black_solid(tmp_path: Path) -> None:
    metrics = analyze_image(_save(tmp_path, "black.png", Image.new("RGB", (32, 32), (0, 0, 0))))
    assert metrics.brightness == 0.0 and metrics.contrast == 0.0
    assert metrics.underexposed_ratio == 1.0 and metrics.overexposed_ratio == 0.0
    assert metrics.issues == ["soft / low sharpness", "underexposed", "low contrast", "crushed shadows"]


def test_image_metrics_white_solid(tmp_path: Path) -> None:
    metrics = analyze_image(_save(tmp_path, "white.png", Image.new("RGB", (32, 32), (255, 255, 255))))
    assert metrics.brightness == 255.0
    assert metrics.overexposed_ratio == 1.0 and metrics.underexposed_ratio == 0.0
    assert metrics.issues == ["soft / low sharpness", "overexposed", "low contrast", "clipped highlights"]


def test_image_metrics_bright_gray_not_clipped(tmp_path: Path) -> None:
    metrics = analyze_image(_save(tmp_path, "bright.png", Image.new("RGB", (32, 32), (240, 240, 240))))
    assert metrics.brightness == 240.0 and metrics.overexposed_ratio == 0.0
    assert "overexposed" in metrics.issues and "clipped highlights" not in metrics.issues


def test_image_metrics_dark_gray_not_crushed(tmp_path: Path) -> None:
    metrics = analyze_image(_save(tmp_path, "dark.png", Image.new("RGB", (32, 32), (10, 10, 10))))
    assert metrics.brightness == 10.0 and metrics.underexposed_ratio == 0.0
    assert "underexposed" in metrics.issues and "crushed shadows" not in metrics.issues


def test_image_metrics_mid_gray_soft_and_low_contrast_only(tmp_path: Path) -> None:
    metrics = analyze_image(_save(tmp_path, "gray.png", Image.new("RGB", (32, 32), (128, 128, 128))))
    assert metrics.issues == ["soft / low sharpness", "low contrast"]


def test_image_metrics_checkerboard_sharp_and_high_contrast(tmp_path: Path) -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    for y in range(32):
        for x in range(32):
            arr[y, x] = 255 if ((x // 8) + (y // 8)) % 2 else 0
    metrics = analyze_image(_save(tmp_path, "checker.png", Image.fromarray(arr)))
    assert metrics.sharpness >= 20.0
    assert metrics.brightness == pytest.approx(127.5)
    assert metrics.contrast == pytest.approx(127.5)
    assert metrics.issues == ["clipped highlights", "crushed shadows"]


def test_image_metrics_gradient(tmp_path: Path) -> None:
    grad = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
    image = Image.fromarray(np.stack([grad] * 3, axis=2))
    metrics = analyze_image(_save(tmp_path, "grad.png", image))
    assert metrics.brightness == pytest.approx(127.0, abs=2.0)
    assert metrics.contrast > 15.0
    assert metrics.issues == ["soft / low sharpness"]


def test_image_metrics_saturated_color(tmp_path: Path) -> None:
    metrics = analyze_image(_save(tmp_path, "red.png", Image.new("RGB", (32, 32), (255, 0, 0))))
    assert metrics.colorfulness > 10.0
    assert metrics.brightness == pytest.approx(54.21, abs=0.5)


def test_reframe_landscape_to_portrait() -> None:
    plan = plan_reframe(1920, 1080, 1080, 1920)
    assert (plan.crop_w, plan.crop_h, plan.crop_x, plan.crop_y) == (607, 1080, 656, 0)
    assert plan.ffmpeg_crop() == "crop=607:1080:656:0,scale=1080:1920"


def test_reframe_portrait_to_landscape() -> None:
    plan = plan_reframe(720, 1280, 1920, 1080)
    assert (plan.crop_w, plan.crop_h, plan.crop_x, plan.crop_y) == (720, 405, 0, 437)
    assert plan.ffmpeg_crop() == "crop=720:405:0:437,scale=1920:1080"


def test_reframe_equal_aspect_uses_else_branch() -> None:
    plan = plan_reframe(1920, 1080, 1280, 720)
    assert (plan.crop_w, plan.crop_h, plan.crop_x, plan.crop_y) == (1920, 1080, 0, 0)


def test_reframe_preset_crop_dimensions_skip_defaults() -> None:
    wide = ReframePlan(1920, 1080, 1080, 1920, crop_w=999)
    assert wide.crop_w == 607  # preset is overwritten by the centre-crop branch
    tall = ReframePlan(720, 1280, 1920, 1080, crop_w=10, crop_h=999)
    assert (tall.crop_w, tall.crop_h) == (720, 405)
    assert tall.crop_x == 0


def test_transcript_malformed_times_are_zero() -> None:
    cues = parse_transcript("garbage --> also garbage\nHello there\n")
    assert len(cues) == 1
    assert cues[0].start_s == 0.0 and cues[0].end_s == 0.0
    assert [(w.w, w.start_s, w.end_s) for w in cues[0].words] == [("Hello", 0.0, 0.0), ("there", 0.0, 0.0)]


def test_transcript_empty_end_token() -> None:
    cues = parse_transcript("00:00:01,000 --> \nHello there\n")
    assert cues[0].start_s == 1.0 and cues[0].end_s == 0.0


def test_transcript_identifier_line_skips_block() -> None:
    text = "cue-1\n00:00:01,000 --> 00:00:02,000\nHello\n\n00:00:03,000 --> 00:00:04,000\nWorld\n"
    cues = parse_transcript(text)
    assert [c.text for c in cues] == ["World"]


def test_transcript_timing_only_block_skipped() -> None:
    text = "00:00:01,000 --> 00:00:02,000\n\n00:00:03,000 --> 00:00:04,000\nWorld\n"
    cues = parse_transcript(text)
    assert [c.text for c in cues] == ["World"]


def test_transcript_note_and_whitespace_blocks_skipped() -> None:
    text = (
        "NOTE comment without timing\n\n"
        "00:00:01,000 --> 00:00:02,000\nHello\n\n"
        "   \n\n"
        "00:00:03,000 --> 00:00:04,000\nWorld\n"
    )
    cues = parse_transcript(text)
    assert [c.text for c in cues] == ["Hello", "World"]


def test_transcript_webvtt_header_variants() -> None:
    assert parse_transcript("") == []
    assert parse_transcript("   \n  ") == []
    assert parse_transcript("WEBVTT") == []
    assert parse_transcript("WEBVTT\n\n") == []
    titled = parse_transcript("WEBVTT - some title\n\n00:00:01.000 --> 00:00:02.000\nHi\n")
    assert [c.text for c in titled] == ["Hi"]
    normal = parse_transcript("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHi\n")
    assert [c.text for c in normal] == ["Hi"]
    lower = parse_transcript("webvtt\n\n00:00:01.000 --> 00:00:02.000\nHi\n")
    assert [c.text for c in lower] == ["Hi"]


def test_transcript_short_times_crlf_and_settings() -> None:
    short = parse_transcript("00:01,000 --> 00:02,500\nShort form\n")
    assert (short[0].start_s, short[0].end_s) == (1.0, 2.5)
    assert [(w.w, w.start_s, w.end_s) for w in short[0].words] == [("Short", 1.0, 1.75), ("form", 1.75, 2.5)]
    crlf = parse_transcript("1\r\n00:00:01,000 --> 00:00:02,000\r\nHello\r\n")
    assert [c.text for c in crlf] == ["Hello"]
    settings = parse_transcript("00:00:01,000 --> 00:00:02,000 align:center\nHello\n")
    assert settings[0].end_s == 2.0


def test_transcript_round_trip_helpers() -> None:
    cues = parse_transcript("1\n00:00:01,000 --> 00:00:02,000\nHello world\n")
    assert [w.w for w in to_words(cues)] == ["Hello", "world"]
    assert to_srt(cues).startswith("1\n00:00:01,000 --> 00:00:02,000\nHello world\n")


def test_subtitle_sync_gap_over_two_seconds() -> None:
    report = check_sync([Cue(0.0, 1.0, "hello"), Cue(5.0, 6.0, "world")])
    assert report.gaps == [(1.0, 5.0)]
    assert report.ok is True  # gaps alone do not fail the report


def test_subtitle_sync_gap_boundary_and_unsorted() -> None:
    exact = check_sync([Cue(0.0, 1.0, "hello"), Cue(3.0, 4.0, "world")])
    assert exact.gaps == []
    unsorted = check_sync([Cue(5.0, 5.2, "late"), Cue(0.0, 1.0, "early"), Cue(0.5, 2.0, "overlap")])
    assert unsorted.cues == 3
    assert unsorted.overlaps == [(0, 1)]
    assert unsorted.too_short == [2]
    assert unsorted.ok is False
    fast = check_sync([Cue(0.0, 1.0, "x" * 30)])
    assert fast.too_fast == [0] and fast.ok is False


def test_playbook_non_dict_yaml(tmp_path: Path) -> None:
    from vicp.core.style_playbooks import load_playbook

    listed = tmp_path / "listy.yaml"
    listed.write_text("- a\n- b\n", encoding="utf-8")
    playbook = load_playbook(listed)
    assert playbook.name == "listy"
    assert playbook.typography == {} and playbook.colors == {} and playbook.motion == {}

    scalar = tmp_path / "scalar.yml"
    scalar.write_text("just text\n", encoding="utf-8")
    assert load_playbook(scalar).name == "scalar"
    assert load_playbook(scalar).colors == {}


def test_playbook_missing_and_listing(tmp_path: Path) -> None:
    from vicp.core.style_playbooks import list_playbooks, load_playbook

    assert load_playbook(tmp_path / "ghost.yaml").name == "ghost"
    assert list_playbooks(tmp_path / "missing-dir") == []
    (tmp_path / "b.yaml").write_text("name: Bee\ncolors:\n  primary: red\n", encoding="utf-8")
    (tmp_path / "c.yaml").write_text("name: Cee\n", encoding="utf-8")
    (tmp_path / "a.yml").write_text("name: Ay\n", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("name: Nope\n", encoding="utf-8")
    assert list_playbooks(tmp_path) == ["b", "c", "a"]
    loaded = load_playbook(tmp_path / "b.yaml")
    assert loaded.name == "Bee" and loaded.colors == {"primary": "red"}


def test_bundled_playbooks_ship_and_load() -> None:
    from vicp.core.style_playbooks import bundled_playbooks, load_bundled

    names = bundled_playbooks()
    assert names == ["clean_professional", "flat_motion_graphics", "minimalist_diagram"]
    for stem in names:
        playbook = load_bundled(stem)
        assert playbook.typography and playbook.colors and playbook.motion
        assert playbook.audio and playbook.quality
    assert load_bundled("clean_professional").name == "Clean Professional"
    assert load_bundled("ghost").name == "ghost"  # missing bundle entry: empty playbook, named by stem
    with pytest.raises(ValueError, match="invalid playbook name"):
        load_bundled("../pipeline_defs/polish")


def test_version_history_missing_files_and_corrupt_index(tmp_path: Path) -> None:
    from vicp.core.version_history import VersionStore

    root = tmp_path / "proj"
    store = VersionStore(root)
    assert (root / "versions.json").read_text(encoding="utf-8") == "[]"
    present = tmp_path / "present.txt"
    present.write_text("data", encoding="utf-8")
    snap = store.snapshot("v1", [tmp_path / "absent.txt", present], summary="first")
    assert snap.files == ["present.txt"]
    assert (root / "v1" / "present.txt").read_text(encoding="utf-8") == "data"
    assert store.list_versions()[0]["summary"] == "first"

    again = VersionStore(root)  # existing index is left alone
    assert again.list_versions()[0]["version"] == "v1"

    (root / "versions.json").write_text("not json", encoding="utf-8")
    assert store.list_versions() == []
    (root / "versions.json").write_text('{"a": 1}', encoding="utf-8")
    assert store.list_versions() == []
    (root / "versions.json").unlink()
    assert store.list_versions() == []


def test_version_history_restore_branches(tmp_path: Path) -> None:
    from vicp.core.version_history import VersionStore

    root = tmp_path / "proj2"
    store = VersionStore(root)
    src = tmp_path / "a.txt"
    src.write_text("hello", encoding="utf-8")
    store.snapshot("v9", [src])
    assert store.restore("nope", tmp_path / "out") is False
    subdir = root / "v9" / "nested"
    subdir.mkdir()
    (subdir / "inner.txt").write_text("inner", encoding="utf-8")
    dest = tmp_path / "restored"
    assert store.restore("v9", dest) is True
    assert (dest / "a.txt").read_text(encoding="utf-8") == "hello"
    assert not (dest / "nested").exists()


def _gate(scene_id: str, **kwargs: object):  # type: ignore[no-untyped-def]
    from vicp.core.storyboard_gate import StoryboardGate

    return StoryboardGate(scene_id=scene_id, **kwargs)  # type: ignore[arg-type]


def test_storyboard_gate_approve_reject(tmp_path: Path) -> None:
    from vicp.core.storyboard_gate import approve, check_approval, reject

    gate = _gate("s1")
    assert check_approval(gate) is False
    approve(gate, by="alice")
    assert check_approval(gate) is True and gate.approved_by == "alice" and gate.rejected_reason is None
    reject(gate, reason="too dark")
    assert check_approval(gate) is False
    assert gate.rejected_reason == "too dark" and gate.approved_by is None
    assert gate.status == "rejected"
    assert tmp_path  # fixture anchor for symmetry with other store tests


def test_storyboard_gate_store_directory_and_aliases(tmp_path: Path) -> None:
    from vicp.core.storyboard_gate import GateStatus, GateStore

    store = GateStore(tmp_path)  # existing directory -> gates.json inside it
    assert store.path == tmp_path / "gates.json"
    store.append(_gate("s1"))
    store.add(_gate("s2"))
    store.put(_gate("s3"))
    store.upsert(_gate("s4"))
    store.store(_gate("s5"))
    store.save(_gate("s6"))
    store.append(_gate("s1", status=GateStatus.APPROVED))  # dedup replaces and moves to the end
    assert [g.scene_id for g in store.list()] == ["s2", "s3", "s4", "s5", "s6", "s1"]
    assert [g.scene_id for g in store.list_gates()] == ["s2", "s3", "s4", "s5", "s6", "s1"]
    assert [g.scene_id for g in store.all()] == ["s2", "s3", "s4", "s5", "s6", "s1"]
    assert store.get("s1") is not None and store.get("s1").status == GateStatus.APPROVED
    assert store.get("missing") is None
    assert store.load("s2").scene_id == "s2"  # type: ignore[union-attr]
    assert isinstance(store.load(), list) and len(store.load()) == 6  # type: ignore[arg-type]
    assert store.load("missing") is None
    raw = store.read()
    assert isinstance(raw, list) and len(raw) == 6 and raw[0]["scene_id"] == "s2"

    again = GateStore(tmp_path / "gates.json")  # existing file is preserved
    assert len(again.list()) == 6

    assert store.delete("missing") is False
    assert store.delete("s6") is True
    assert store.remove("s5") is True
    assert store.get("s5") is None
    store.clear()
    assert store.list() == []
    assert (tmp_path / "gates.json").read_text(encoding="utf-8") == "[]"


def test_storyboard_gate_corrupt_and_bad_status(tmp_path: Path) -> None:
    from vicp.core.storyboard_gate import GateStatus, GateStore

    path = tmp_path / "gates.json"
    store = GateStore(path)
    path.write_text("not json", encoding="utf-8")
    assert store.list() == []
    path.write_text('{"scene_id": "x"}', encoding="utf-8")
    assert store.list() == []
    path.write_text(
        json.dumps([{"scene_id": "sx", "status": "bogus"}, {"scene_id": "sy", "status": "approved"}]),
        encoding="utf-8",
    )
    gates = store.list()
    assert gates[0].status == GateStatus.PENDING and gates[0].scene_id == "sx"
    assert gates[1].status == GateStatus.APPROVED
    assert store.get("sy").scene_id == "sy"  # type: ignore[union-attr]
    path.unlink()
    assert store.list() == []


def test_tool_registry_fallback_paths() -> None:
    from vicp.core.tool_registry import ToolRegistry, ToolSpec

    registry = ToolRegistry()
    assert registry.find_fallback("missing") is None
    registry.register(ToolSpec(name="plain"))
    assert registry.find_fallback("plain") is None
    registry.register(ToolSpec(name="backup", capabilities={"tts"}))
    registry.register(ToolSpec(name="primary", capabilities={"tts", "stt"}, fallback="backup", available=False))
    registry.register(ToolSpec(name="orphan", fallback="ghost"))
    found = registry.find_fallback("primary")
    assert found is not None and found.name == "backup"
    assert registry.find_fallback("orphan") is None
    assert registry.get("primary") is not None
    assert registry.get_by_capability("tts") == [registry.get("backup"), registry.get("primary")] or {
        t.name for t in registry.get_by_capability("tts")
    } == {"backup", "primary"}
    assert {t.name for t in registry.get_available()} == {"plain", "backup", "orphan"}
    assert registry.as_dict()["primary"] == {"capabilities": ["stt", "tts"], "available": False, "fallback": "backup"}


def test_tool_registry_auto_discover_missing_and_plain_module() -> None:
    from vicp.core.tool_registry import ToolRegistry

    registry = ToolRegistry()
    assert registry.auto_discover("vicp_no_such_package_xyz") == 0
    assert registry.auto_discover("keyword") == 0  # plain module has no __path__


def test_tool_registry_auto_discover_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.tool_registry import ToolRegistry

    pkg = tmp_path / "edge_discover_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "good.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg / "bad.py").write_text("raise ImportError('boom')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        assert ToolRegistry().auto_discover("edge_discover_pkg") == 1
    finally:
        for name in [n for n in sys.modules if n == "edge_discover_pkg" or n.startswith("edge_discover_pkg.")]:
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (1.0, "atempo=1.0000"),
        (2.0, "atempo=2.0000"),
        (4.0, "atempo=2.0,atempo=2.0000"),
        (8.0, "atempo=2.0,atempo=2.0,atempo=2.0000"),
        (3.0, "atempo=2.0,atempo=1.5000"),
        (100.0, "atempo=2.0,atempo=2.0,atempo=2.0,atempo=2.0,atempo=2.0,atempo=2.0,atempo=1.5625"),
        (0.5, "atempo=0.5000"),
        (0.25, "atempo=0.5,atempo=0.5000"),
        (0.1, "atempo=0.5,atempo=0.5,atempo=0.5,atempo=0.8000"),
    ],
)
def test_playback_atempo_chain(speed: float, expected: str) -> None:
    assert ClipTransform(speed=speed).ffmpeg_atempo() == expected


def test_playback_atempo_reverse_and_extreme_product() -> None:
    assert ClipTransform(speed=8.0, reverse=True).ffmpeg_atempo() == "areverse,atempo=2.0,atempo=2.0,atempo=2.0000"
    for speed in (0.01, 0.1, 16.0, 100.0):
        chain = ClipTransform(speed=speed).ffmpeg_atempo()
        product = 1.0
        for stage in chain.split(","):
            product *= float(stage.split("=")[1])
        assert product == pytest.approx(speed)


def test_playback_to_dict() -> None:
    transform = ClipTransform(speed=2.0, reverse=True, volume_points=[VolumePoint(0.5, -3.0)], fade_in_s=0.25)
    data = transform.to_dict()
    assert data["speed"] == 2.0 and data["reverse"] is True
    assert data["volume_points"] == [{"t": 0.5, "gain_db": -3.0}]
    assert data["fade_in_s"] == 0.25


def _edit_timeline() -> Timeline:
    return Timeline(
        fps=30,
        width=320,
        height=180,
        duration_f=90,
        layers=[
            Layer(id="a", start_f=0, end_f=30, source=TextSource(text="A")),
            Layer(id="b", start_f=10, end_f=40, source=TextSource(text="B")),
        ],
        audio=[AudioTrack(asset="vo.wav", role="voice")],
    )


def test_timeline_edit_find_layer_second_and_missing() -> None:
    tl = _edit_timeline()
    assert find_layer(tl, "b").id == "b"  # loop continues past the first non-match
    with pytest.raises(KeyError):
        find_layer(tl, "missing")
    with pytest.raises(KeyError):
        trim(tl, "missing", 0, 10)
    with pytest.raises(KeyError):
        set_enabled(tl, "missing", False)


@pytest.mark.parametrize("at_f", [-1, 0, 30, 31])
def test_timeline_edit_split_outside_layer(at_f: int) -> None:
    with pytest.raises(ValueError, match="inside"):
        split(_edit_timeline(), "a", at_f)


def test_timeline_edit_split_and_trim_clamps() -> None:
    tl = _edit_timeline()
    assert [layer.id for layer in split(tl, "a", 15).layers] == ["a", "a_b", "b"]
    trimmed = trim(tl, "a", -50, 9999)
    assert (trimmed.layers[0].start_f, trimmed.layers[0].end_f) == (0, 90)
    disabled = set_enabled(tl, "a", False)
    assert disabled.layers[0].enabled is False and disabled.layers[1].enabled is True
    assert tl.layers[0].enabled is True  # original is untouched


def test_timeline_edit_reorder_unknown_and_duplicates() -> None:
    tl = _edit_timeline()
    assert [layer.id for layer in reorder(tl, ["missing", "b", "b", "a", "missing"]).layers] == ["b", "a"]
    assert [layer.id for layer in reorder(tl, ["b"]).layers] == ["b", "a"]
    assert [layer.id for layer in reorder(tl, []).layers] == ["a", "b"]


def test_timeline_edit_audio_index_errors() -> None:
    tl = _edit_timeline()
    for bad in (-1, 1, 99):
        with pytest.raises(IndexError):
            set_audio_gain(tl, bad, -6.0)
        with pytest.raises(IndexError):
            add_fade(tl, bad, 0.5)
    assert set_audio_gain(tl, 0, 100.0).audio[0].volume_db == 24.0
    assert set_audio_gain(tl, 0, -100.0).audio[0].volume_db == -60.0
    faded = add_fade(tl, 0, -1.0, 2.0)
    assert faded.audio[0].fade_in_s == 0.0 and faded.audio[0].fade_out_s == 2.0
    assert len(append_audio(tl, AudioTrack(asset="music.wav")).audio) == 2
    assert summary(tl)["audio"][0]["asset"] == "vo.wav"


@pytest.mark.parametrize("bad_transform", ["bad", None, 123, ["x"]])
def test_overrides_transform_not_a_dict(tmp_path: Path, bad_transform: object) -> None:
    from vicp.core.overrides import OverrideStore

    store = OverrideStore(tmp_path / "ov.json")
    store.set("a", {"x": 0.25, "scale": 2.0})
    layer: dict[str, object] = {"id": "a", "transform": bad_transform, "source": {"kind": "color", "color": "#fff"}}
    result = store.apply({"layers": [layer]})  # type: ignore[arg-type]
    assert result["layers"][0]["transform"] == {"x": 0.25, "scale": 2.0}  # type: ignore[index]


def test_overrides_missing_transform_key_and_existing_store(tmp_path: Path) -> None:
    from vicp.core.overrides import OverrideStore

    path = tmp_path / "ov.json"
    store = OverrideStore(path)
    store.set("a", {"rotation": 45.0})
    again = OverrideStore(path)  # existing file is not reset to {}
    assert again.get("a") == {"rotation": 45.0}
    result = again.apply({"layers": [{"id": "a", "source": {"kind": "color", "color": "#000"}}]})
    assert result["layers"][0]["transform"] == {"rotation": 45.0}  # type: ignore[index]


def test_overrides_store_remove(tmp_path: Path) -> None:
    from vicp.core.overrides import OverrideStore

    store = OverrideStore(tmp_path / "ov.json")
    store.set("a", {"x": 0.1})
    store.set("b", {"x": 0.2})
    store.remove("a")
    assert store.get("a") == {} and store.get("b") == {"x": 0.2}
    store.remove("missing")  # removing an absent id is a no-op
    assert store.get("b") == {"x": 0.2}


def test_onnx_available_models_and_info() -> None:
    from vicp.core.enhance import onnx_runner

    assert onnx_runner.available_models() == sorted(onnx_runner.ENHANCE_MODELS)
    assert "realesrgan_x4" in onnx_runner.available_models()
    info = onnx_runner.model_info("u2net")
    assert info == {"name": "u2net", "repo_id": "Xenova/u2net", "filename": "onnx/model.onnx", "scale": 1}
    assert onnx_runner.model_info("nope") is None
    assert onnx_runner.onnx_available() == (importlib.util.find_spec("onnxruntime") is not None)
    assert onnx_runner.hf_available() == (importlib.util.find_spec("huggingface_hub") is not None)


def _model_file(root: Path, name: str, content: bytes = b"fake-model") -> Path:
    path = root / name / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_onnx_model_path_missing_without_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.enhance import onnx_runner
    from vicp.core.enhance.onnx_runner import ModelSpec, run_onnx

    monkeypatch.delenv("VICP_ENHANCE_AUTO_DOWNLOAD", raising=False)
    spec = ModelSpec("tiny", "org/repo", "onnx/model.onnx")
    path = onnx_runner.model_path(spec, tmp_path)
    assert path == tmp_path / "tiny" / "model.onnx"
    assert not path.exists()
    assert run_onnx(Image.new("RGB", (4, 4)), spec, tmp_path) is None


def test_onnx_model_path_no_download_when_hf_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.enhance import onnx_runner
    from vicp.core.enhance.onnx_runner import ModelSpec

    monkeypatch.setenv("VICP_ENHANCE_AUTO_DOWNLOAD", "1")
    monkeypatch.setattr(onnx_runner, "hf_available", lambda: False)
    spec = ModelSpec("tiny2", "org/repo", "onnx/model.onnx")
    assert not onnx_runner.model_path(spec, tmp_path).exists()


def test_onnx_model_path_existing_file(tmp_path: Path) -> None:
    from vicp.core.enhance.onnx_runner import ModelSpec, model_path

    spec = ModelSpec("cached", "org/repo", "onnx/model.onnx")
    existing = _model_file(tmp_path, "cached", b"weights")
    assert model_path(spec, tmp_path) == existing
    assert existing.read_bytes() == b"weights"


def test_onnx_model_path_download_via_fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("huggingface_hub") is None:
        pytest.skip("huggingface_hub not installed")
    import huggingface_hub

    from vicp.core.enhance.onnx_runner import ModelSpec, model_path

    monkeypatch.setenv("VICP_ENHANCE_AUTO_DOWNLOAD", "1")
    downloaded = tmp_path / "source.onnx"
    downloaded.write_bytes(b"downloaded-weights")
    calls: list[dict[str, object]] = []

    def fake_download(repo_id: str, filename: str, cache_dir: str) -> str:
        calls.append({"repo_id": repo_id, "filename": filename, "cache_dir": cache_dir})
        return str(downloaded)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    spec = ModelSpec("dlmodel", "org/repo", "onnx/model.onnx")
    local = model_path(spec, tmp_path)
    assert local.read_bytes() == b"downloaded-weights"
    assert calls == [{"repo_id": "org/repo", "filename": "onnx/model.onnx", "cache_dir": str(tmp_path / "dlmodel")}]


def test_onnx_run_unavailable_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.enhance import onnx_runner
    from vicp.core.enhance.onnx_runner import ModelSpec, run_onnx

    _model_file(tmp_path, "tiny")
    monkeypatch.setattr(onnx_runner, "onnx_available", lambda: False)
    assert run_onnx(Image.new("RGB", (4, 4)), ModelSpec("tiny", "r", "m.onnx"), tmp_path) is None


def test_onnx_run_corrupt_model_returns_none(tmp_path: Path) -> None:
    from vicp.core.enhance import onnx_runner
    from vicp.core.enhance.onnx_runner import ModelSpec, run_onnx

    if not onnx_runner.onnx_available():
        pytest.skip("onnxruntime not installed")
    _model_file(tmp_path, "badmodel", b"not a real onnx model")
    assert run_onnx(Image.new("RGB", (4, 4)), ModelSpec("badmodel", "r", "onnx/model.onnx"), tmp_path) is None


def _fake_session_class(mode: str, calls: list[dict[str, object]]):
    class FakeInput:
        name = "input"

    class FakeSession:
        def __init__(self, path: str, providers: list[str] | None = None) -> None:
            calls.append({"path": path, "providers": providers})

        def get_inputs(self) -> list[FakeInput]:
            return [FakeInput()]

        def run(self, _outs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            tensor = feed["input"]
            calls.append({"shape": tensor.shape})
            if mode == "gray":
                return [tensor[:, :1, :, :]]
            return [tensor]

    return FakeSession


@pytest.mark.parametrize(
    ("mode", "scale", "input_size", "expected_size"), [("rgb", 2, None, (16, 12)), ("gray", 1, 4, (4, 4))]
)
def test_onnx_run_with_fake_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    scale: int,
    input_size: int | None,
    expected_size: tuple[int, int],
) -> None:
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("onnxruntime not installed")
    import onnxruntime as ort

    from vicp.core.enhance.onnx_runner import ModelSpec, run_onnx

    _model_file(tmp_path, "fake")
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(ort, "InferenceSession", _fake_session_class(mode, calls))
    spec = ModelSpec("fake", "r", "onnx/model.onnx", scale=scale, input_size=input_size)
    result = run_onnx(Image.new("RGB", (8, 6), (255, 0, 0)), spec, tmp_path)
    assert result is not None
    assert result.size == expected_size
    shapes = [c["shape"] for c in calls if "shape" in c]
    assert shapes == [(1, 3, 6, 8)] if input_size is None else shapes == [(1, 3, 4, 4)]
    if mode == "rgb":
        assert result.getpixel((0, 0)) == (255, 0, 0)
    else:
        assert result.mode == "L"


def test_onnx_run_fake_session_with_mean_std(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("onnxruntime not installed")
    import onnxruntime as ort

    from vicp.core.enhance.onnx_runner import ModelSpec, run_onnx

    _model_file(tmp_path, "fake2")
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(ort, "InferenceSession", _fake_session_class("rgb", calls))
    spec = ModelSpec("fake2", "r", "onnx/model.onnx", mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    result = run_onnx(Image.new("RGB", (4, 4), (255, 255, 255)), spec, tmp_path)
    assert result is not None and result.size == (4, 4)
    assert result.getpixel((0, 0)) == (255, 255, 255)


# -------------------------------------------------------------------------------------- audit trail reload
def test_audit_decision_log_corrupt_and_non_list_reload(tmp_path: Path) -> None:
    from vicp.core.audit import DecisionLog

    path = tmp_path / "decisions.json"
    path.write_text("{not json", encoding="utf-8")
    assert DecisionLog(path).all() == []
    path.write_text('{"not": "a list"}', encoding="utf-8")
    assert DecisionLog(path).all() == []


# -------------------------------------------------------------------------------------- color_scopes curve_lut
def test_curve_lut_edge_branches() -> None:
    from vicp.core.color_scopes import curve_lut

    assert curve_lut([]) == list(range(256))

    # x below the first control point clamps to its y (ys[0] branch).
    lut = curve_lut([(0.5, 0.2), (1.0, 1.0)])
    assert lut[0] == round(0.2 * 255)
    # Duplicate x: the zero-span segment yields t=0 at exactly that x.
    dup_x = 128 / 255
    lut2 = curve_lut([(dup_x, 0.0), (dup_x, 1.0), (1.0, 1.0)])
    assert lut2[128] == 0
    # Ordinary interpolation midpoint.
    lut3 = curve_lut([(0.0, 0.0), (1.0, 1.0)])
    assert lut3[127] == 127 and lut3[255] == 255
