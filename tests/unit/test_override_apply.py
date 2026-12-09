"""Tests for applying OverrideStore edits on top of a Timeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from vicp.core.overrides import (
    OverrideStore,
    apply_overrides,
    load_and_apply,
    read_store,
    store_path,
    unsupported_overrides,
)
from vicp.core.schemas import Motion, TextSource, Timeline, VideoSource


def _timeline() -> Timeline:
    return Timeline.model_validate(
        {
            "fps": 30,
            "duration_f": 90,
            "layers": [
                {"id": "title", "start_f": 0, "end_f": 60, "source": {"kind": "text", "text": "hello"}},
                {
                    "id": "clip",
                    "start_f": 15,
                    "end_f": 45,
                    "source": {"kind": "video", "asset": "a.mp4"},
                    "keyframes": [{"f": 5, "x": 0.1}, {"f": 25, "x": 0.9}],
                },
            ],
        }
    )


def test_text_override_applies_to_text_layers_only() -> None:
    out = apply_overrides(_timeline(), {"title": {"text": "new"}, "clip": {"text": "ignored"}})
    title = out.layers[0].source
    assert isinstance(title, TextSource)
    assert title.text == "new"
    clip = out.layers[1].source
    assert isinstance(clip, VideoSource)
    assert clip.asset == "a.mp4"


def test_transform_override_merges_known_fields() -> None:
    out = apply_overrides(
        _timeline(),
        {
            "title": {
                "transform": {
                    "x": 0.1,
                    "y": 0.2,
                    "width": 0.5,
                    "height": 0.25,
                    "rotation": 15,
                    "opacity": 0.5,
                    "scale": 2,
                }
            }
        },
    )
    transform = out.layers[0].transform
    assert (transform.x, transform.y, transform.width, transform.height) == (0.1, 0.2, 0.5, 0.25)
    assert (transform.rotation, transform.opacity) == (15, 0.5)
    assert transform.scale == 1.0  # not part of the override contract
    assert transform.anchor == (0.5, 0.5)


def test_fade_override_sets_enter_exit_motions() -> None:
    out = apply_overrides(_timeline(), {"clip": {"fade": {"in": 0.5, "out": 1.0}}})
    layer = out.layers[1]
    assert layer.enter == Motion(type="fade", frames=15)
    assert layer.exit == Motion(type="fade", frames=30)
    assert (layer.start_f, layer.end_f) == (15, 45)  # the clip keeps its timing


def test_zero_fade_clears_only_an_existing_fade() -> None:
    tl = _timeline()
    tl.layers[0].enter = Motion(type="fade", frames=10)
    tl.layers[0].exit = Motion(type="pop", frames=10)
    out = apply_overrides(tl, {"title": {"fade": {"in": 0, "out": 0}}})
    assert out.layers[0].enter is None
    assert out.layers[0].exit == Motion(type="pop", frames=10)


def test_partial_fade_leaves_the_other_side_alone() -> None:
    tl = _timeline()
    tl.layers[0].exit = Motion(type="pop", frames=5)
    out = apply_overrides(tl, {"title": {"fade": {"in": 0.25}}})
    assert out.layers[0].enter == Motion(type="fade", frames=8)
    assert out.layers[0].exit == Motion(type="pop", frames=5)
    assert apply_overrides(tl, {"title": {"fade": {}}}) == tl


def test_volume_override_maps_gain_to_db_on_video_layers() -> None:
    out = apply_overrides(_timeline(), {"clip": {"volume": 0.5}, "title": {"volume": 4.0}})
    clip = out.layers[1].source
    assert isinstance(clip, VideoSource)
    assert clip.volume_db == pytest.approx(-6.0206, abs=1e-3)
    title = out.layers[0].source
    assert isinstance(title, TextSource)  # no volume to set on a text layer


def test_volume_is_clamped_to_the_audio_range() -> None:
    out = apply_overrides(_timeline(), {"clip": {"volume": 0}})
    clip = out.layers[1].source
    assert isinstance(clip, VideoSource)
    assert clip.volume_db == -60.0
    loud = apply_overrides(_timeline(), {"clip": {"volume": 500}})
    loud_source = loud.layers[1].source
    assert isinstance(loud_source, VideoSource)
    assert loud_source.volume_db == 24.0


def test_style_locked_and_disabled_are_ignored() -> None:
    tl = _timeline()
    out = apply_overrides(tl, {"title": {"style": {"color": "red"}, "locked": True, "disabled": True}})
    assert out == tl
    assert unsupported_overrides({"title": {"style": {}, "locked": True, "disabled": True}}) == []


def test_split_at_splits_a_layer_and_rebases_keyframes() -> None:
    out = apply_overrides(_timeline(), {"clip": {"split_at": 1.0}})
    left, right = out.layers[1], out.layers[2]
    assert (left.id, left.start_f, left.end_f) == ("clip", 15, 30)
    assert (right.id, right.start_f, right.end_f) == ("clip_b", 30, 45)
    assert [k.f for k in left.keyframes] == [5]
    assert [(k.f, k.x) for k in right.keyframes] == [(10, 0.9)]


def test_split_outside_the_layer_is_ignored() -> None:
    tl = _timeline()
    assert apply_overrides(tl, {"clip": {"split_at": 10.0}}) == tl


def test_split_avoids_an_existing_id() -> None:
    tl = _timeline()
    tl.layers.append(tl.layers[1].model_copy(update={"id": "clip_b", "start_f": 60, "end_f": 70}))
    out = apply_overrides(tl, {"clip": {"split_at": 1.0}})
    assert [layer.id for layer in out.layers] == ["title", "clip", "clip_b_2", "clip_b"]


def test_unknown_clip_ids_and_value_types_are_ignored() -> None:
    tl = _timeline()
    assert apply_overrides(tl, {"nope": {"text": "x"}}) == tl
    assert apply_overrides(tl, {"title": {"text": 7, "transform": "wide", "fade": 1.0, "volume": "loud"}}) == tl
    assert apply_overrides(tl, {"title": {"transform": {"scale": 2}}}) == tl
    assert apply_overrides(tl, {"clip": {"volume": True}}) == tl


def test_unsupported_overrides_reports_unknown_keys() -> None:
    overrides = {"a": {"text": "x", "bogus": 1, "style": {}}, "b": {"nope": True, "bogus": 2}}
    assert unsupported_overrides(overrides) == ["bogus", "nope"]


def test_input_timeline_is_not_mutated() -> None:
    tl = _timeline()
    before = tl.model_dump()
    out = apply_overrides(tl, {"title": {"text": "new", "transform": {"x": 0.9}}, "clip": {"split_at": 1.0}})
    assert tl.model_dump() == before
    out.layers[0].transform.x = 0.0
    assert tl.layers[0].transform.x == 0.5  # deep copy, not a shared layer


def test_load_and_apply_reads_the_store(tmp_path: Path) -> None:
    store = OverrideStore(tmp_path / "ov.json")
    store.set("title", {"text": "stored"})
    out = load_and_apply(_timeline(), store)
    source = out.layers[0].source
    assert isinstance(source, TextSource)
    assert source.text == "stored"


def test_load_and_apply_ignores_non_dict_entries(tmp_path: Path) -> None:
    path = tmp_path / "ov.json"
    path.write_text('{"title": "junk"}', encoding="utf-8")
    assert load_and_apply(_timeline(), OverrideStore(path)) == _timeline()


def test_store_path_is_the_directory_convention(tmp_path: Path) -> None:
    assert store_path(tmp_path / "project") == tmp_path / "project" / "overrides.json"


def test_read_store_never_creates_and_logs_malformed(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = store_path(tmp_path)
    assert read_store(path) == {}
    assert not path.exists()  # reading must not create a store

    path.write_text("not json", encoding="utf-8")
    with caplog.at_level("WARNING", logger="vicp.core.overrides"):
        assert read_store(path) == {}
    assert "override store" in caplog.text

    path.write_text("[1, 2]", encoding="utf-8")  # valid JSON, wrong shape
    assert read_store(path) == {}

    path.write_text('{"title": {"text": "x"}}', encoding="utf-8")
    assert read_store(path) == {"title": {"text": "x"}}
