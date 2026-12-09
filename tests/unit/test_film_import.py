"""film.html -> Timeline import: source mapping, timing, placement, validation and rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import FF, FP
from vicp.core.film_html import (
    film_to_timeline,
    parse_css_keyframes,
    parse_css_rules,
    parse_film_html,
    timeline_to_film_html,
    validate_timeline_import,
)
from vicp.core.media import audio
from vicp.core.media.compositor import Compositor
from vicp.core.schemas import (
    AudioSource,
    AudioTrack,
    ImageSource,
    Layer,
    PageSource,
    TextSource,
    Timeline,
    Transform,
    VideoSource,
)

W, H, FPS = 640, 360, 30


def _timeline() -> Timeline:
    """A Timeline with a video, a placed image and a text layer."""
    return Timeline(
        fps=FPS,
        width=W,
        height=H,
        duration_f=90,
        layers=[
            Layer(id="vid", start_f=0, end_f=45, source=VideoSource(asset="v.mp4", speed=2.0)),
            Layer(
                id="img",
                start_f=15,
                end_f=60,
                source=ImageSource(asset="i.png"),
                transform=Transform(x=0.1, y=0.2, anchor=(0.0, 0.0), width=0.5, height=0.4),
            ),
            Layer(id="txt", start_f=30, end_f=90, source=TextSource(text="Hello & <world>")),
        ],
    )


def test_export_import_roundtrip_keeps_layers_sources_and_placement() -> None:
    original = _timeline()
    imported = film_to_timeline(timeline_to_film_html(original))

    assert (imported.fps, imported.width, imported.height) == (FPS, W, H)
    assert [layer.id for layer in imported.layers] == ["vid", "img", "txt"]
    assert [layer.start_f for layer in imported.layers] == [0, 15, 30]
    assert [layer.end_f for layer in imported.layers] == [45, 60, 90]
    assert isinstance(imported.layers[0].source, VideoSource) and imported.layers[0].source.speed == 2.0
    assert isinstance(imported.layers[1].source, ImageSource)
    assert isinstance(imported.layers[2].source, TextSource)
    assert imported.layers[2].source.text == "Hello & <world>"

    tr, want = imported.layers[1].transform, original.layers[1].transform
    assert abs(tr.x - want.x) * W <= 1 and abs(tr.y - want.y) * H <= 1
    assert abs(tr.width - want.width) * W <= 1 and abs(tr.height - want.height) * H <= 1
    assert tr.anchor == (0.0, 0.0)


def test_parse_summary_keeps_its_contract() -> None:
    summary = parse_film_html(timeline_to_film_html(_timeline()))
    assert set(summary) == {"width", "height", "duration", "tracks", "clips"}


def test_audio_clips_import_as_audio_source_layers() -> None:
    source = Timeline(
        fps=FPS,
        width=W,
        height=H,
        duration_f=60,
        audio=[AudioTrack(asset="voice.wav", duration_s=1.5, role="voice")],
    )
    imported = film_to_timeline(timeline_to_film_html(source))
    assert len(imported.layers) == 1
    layer = imported.layers[0]
    assert isinstance(layer.source, AudioSource) and layer.source.asset == "voice.wav"
    assert (layer.start_f, layer.end_f) == (0, 45)


def test_iframe_imports_as_a_page_source() -> None:
    html = (
        '<meta name="viewport" content="width=640,height=360">'
        '<section><iframe id="page" src="pages/intro.html" data-at="1" data-end="3" '
        'style="left: 64px; top: 36px; width: 320px; height: 180px"></iframe></section>'
    )
    layer = film_to_timeline(html, fps=30).layers[0]
    assert layer.id == "page"
    assert isinstance(layer.source, PageSource) and layer.source.url == "pages/intro.html"
    assert (layer.start_f, layer.end_f) == (30, 90)
    assert (layer.transform.x, layer.transform.y) == (pytest.approx(0.1), pytest.approx(0.1))
    assert (layer.transform.width, layer.transform.height) == (pytest.approx(0.5), pytest.approx(0.5))


def test_data_end_wins_then_the_next_start_then_the_film_duration() -> None:
    html = (
        "<section>"
        '<video id="a" src="a.mp4" data-at="1"></video>'
        '<video id="b" src="b.mp4" data-at="4" data-end="6"></video>'
        "</section>"
    )
    first, second = film_to_timeline(html).layers
    assert (first.start_f, first.end_f) == (30, 120)  # no data-end: ends where b starts
    assert (second.start_f, second.end_f) == (120, 180)  # its own data-end

    single = film_to_timeline('<section><video id="a" src="a.mp4#t=0,2" data-at="1"></video></section>')
    assert (single.layers[0].start_f, single.layers[0].end_f) == (30, 90)  # the film ends at 1 + 2 s


def test_empty_film_imports_to_an_empty_timeline() -> None:
    imported = film_to_timeline("")
    assert imported.layers == []
    assert imported.duration_f == 1
    assert (imported.width, imported.height, imported.fps) == (1920, 1080, 30)
    assert validate_timeline_import(imported) == ["timeline has no layers"]


def test_malformed_document_is_tolerated() -> None:
    html = (
        "<html><body><section>"
        '<video id="v" src="v.mp4" data-at="oops" data-end="-3" style="left: nope; width: -5px">'
        '<div data-at="2" data-end="1">x'
    )
    imported = film_to_timeline(html)
    assert [layer.id for layer in imported.layers] == ["v", "div-1"]
    assert (imported.layers[0].start_f, imported.layers[0].end_f) == (0, 60)
    assert (imported.layers[1].start_f, imported.layers[1].end_f) == (60, 90)
    assert validate_timeline_import(imported) == []


def test_clip_outside_a_section_gets_an_implicit_track() -> None:
    imported = film_to_timeline('<video id="v" src="v.mp4" data-at="0" data-end="1"></video>')
    assert [layer.id for layer in imported.layers] == ["v"]


def test_duplicate_clip_ids_are_disambiguated() -> None:
    html = (
        "<section>"
        '<video id="x" src="a.mp4" data-at="0" data-end="1"></video>'
        '<img id="x" src="b.png" data-at="1" data-end="2">'
        "</section>"
    )
    assert [layer.id for layer in film_to_timeline(html).layers] == ["x", "x-2"]


def test_long_clip_ids_are_capped_to_the_schema() -> None:
    long_id = "c" * 100
    html = (
        f'<section><video id="{long_id}" src="a.mp4" data-at="0" data-end="1"></video>'
        f'<img id="{long_id}" src="b.png" data-at="1" data-end="2"></section>'
    )
    assert [layer.id for layer in film_to_timeline(html).layers] == ["c" * 64, "c" * 60 + "-2"]


def test_viewport_is_made_even_and_bounded() -> None:
    odd = film_to_timeline('<meta name="viewport" content="width=321,height=181">')
    assert (odd.width, odd.height) == (322, 182)
    tiny = film_to_timeline('<meta name="viewport" content="width=10,height=10">')
    assert (tiny.width, tiny.height) == (16, 16)
    huge = film_to_timeline('<meta name="viewport" content="width=9000,height=9000">')
    assert (huge.width, huge.height) == (7680, 7680)


@pytest.mark.parametrize(("fps", "want"), [(0, 1), (999, 120), (24, 24)])
def test_fps_is_clamped_to_the_schema(fps: int, want: int) -> None:
    assert film_to_timeline("", fps=fps).fps == want


@pytest.mark.parametrize(("volume", "want"), [("-2", -60.0), ("0.5", -6.02), ("100", 24.0)])
def test_clip_volume_maps_to_db(volume: str, want: float) -> None:
    html = f'<section><video id="v" src="v.mp4" data-at="0" data-end="1" volume="{volume}"></video></section>'
    source = film_to_timeline(html).layers[0].source
    assert isinstance(source, VideoSource)
    assert source.volume_db == pytest.approx(want)


@pytest.mark.parametrize(("speed", "want"), [("-5", 0.1), ("100", 100.0), ("2", 2.0)])
def test_video_speed_is_clamped_to_the_schema(speed: str, want: float) -> None:
    html = f'<section><video id="v" src="v.mp4" data-at="0" data-end="1" speed="{speed}"></video></section>'
    source = film_to_timeline(html).layers[0].source
    assert isinstance(source, VideoSource)
    assert source.speed == pytest.approx(want)


def test_sources_without_src_fall_back_to_the_clip_id() -> None:
    html = (
        '<section><video id="v" data-at="0" data-end="1"></video>'
        '<iframe id="p" data-at="0" data-end="1"></iframe></section>'
    )
    video, page = film_to_timeline(html).layers
    assert isinstance(video.source, VideoSource) and video.source.asset == "v"
    assert isinstance(page.source, PageSource) and page.source.url == "p"


def test_validate_reports_empty_duplicate_overlap_negative_and_inverted_times() -> None:
    empty = Timeline(fps=30, width=W, height=H, duration_f=1)
    assert validate_timeline_import(empty) == ["timeline has no layers"]

    good = Timeline(
        fps=30,
        width=W,
        height=H,
        duration_f=30,
        layers=[Layer(id="a", start_f=0, end_f=10, source=TextSource(text="hi"))],
    )
    assert validate_timeline_import(good) == []

    bad = Timeline.model_construct(
        fps=30,
        width=W,
        height=H,
        duration_f=0,
        layers=[
            Layer(id="a", start_f=0, end_f=10, source=TextSource(text="hi")),
            Layer(id="a", start_f=5, end_f=15, source=TextSource(text="ho")),  # duplicate and overlapping
            Layer(id="a", start_f=20, end_f=25, source=TextSource(text="hey")),  # duplicate, no overlap
            Layer.model_construct(id="n", start_f=-5, end_f=10, source=TextSource(text="neg")),
            Layer.model_construct(id="i", start_f=10, end_f=10, source=TextSource(text="inv")),
        ],
        audio=[AudioTrack.model_construct(asset="a.wav", start_f=-1)],
    )
    errors = validate_timeline_import(bad)
    assert "timeline duration must be positive, got 0" in errors
    assert sum(error.startswith("duplicate layer id 'a'") for error in errors) == 2
    assert any("overlap" in error and "'a'" in error for error in errors)
    assert any("negative times" in error and "'n'" in error for error in errors)
    assert any("ends at or before its start" in error and "'i'" in error for error in errors)
    assert any("audio track 0" in error for error in errors)


def test_imported_page_and_audio_layers_render_transparently() -> None:
    tl = Timeline(
        fps=30,
        width=W,
        height=H,
        duration_f=30,
        background="#000000",
        layers=[
            Layer(id="page", start_f=0, end_f=30, source=PageSource(url="p.html")),
            Layer(id="sound", start_f=0, end_f=30, source=AudioSource(asset="a.wav")),
        ],
    )
    frame = Compositor(tl, lambda ref: Path("/nonexistent") / ref).frame(0)
    assert frame.shape == (H, W, 3)
    assert not np.asarray(frame).any()  # only the black background: neither source draws


def test_audio_source_layers_are_mixed(media: dict[str, Path]) -> None:
    paths = {"tone.wav": media["tone"]}
    tl = Timeline(
        fps=30,
        width=W,
        height=H,
        duration_f=30,
        layers=[Layer(id="a", start_f=0, end_f=30, source=AudioSource(asset="tone.wav", volume_db=-6))],
    )
    mixed = audio.mix(tl, lambda ref: paths[ref], FF, FP)
    assert mixed.shape[0] == round(tl.duration_s * audio.SR)
    assert np.abs(mixed).max() > 0


VTT = (
    "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nHello <00:00:01.500>there\n\n00:00:03.000 --> 00:00:04.000\nSecond cue\n"
)


def _vtt(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def test_caption_track_imports_one_text_layer_per_cue(tmp_path: Path) -> None:
    vtt = _vtt(tmp_path, "subs.vtt", VTT)
    html = (
        '<meta name="viewport" content="width=640,height=360">'
        f'<section><video id="v" src="v.mp4" data-at="1" data-end="6">'
        f'<track kind="captions" src="{vtt}"></video></section>'
    )
    imported = film_to_timeline(html)
    assert [layer.id for layer in imported.layers] == ["v", "caption-subs-0", "caption-subs-1"]
    first, second = imported.layers[1:]
    source = first.source
    assert isinstance(source, TextSource)
    assert source.text == "Hello there"  # markup stripped, word timings folded into the cue text
    # cue times shifted by the parent clip's 1 s start and snapped to 30 fps
    assert [(first.start_f, first.end_f), (second.start_f, second.end_f)] == [(60, 105), (120, 150)]
    assert [first.z, second.z] == [1, 2]


def test_standalone_caption_track_is_imported(tmp_path: Path) -> None:
    vtt = _vtt(tmp_path, "subs.vtt", VTT)
    imported = film_to_timeline(f'<track kind="captions" src="{vtt}">')
    assert [(layer.start_f, layer.end_f) for layer in imported.layers] == [(30, 75), (90, 120)]


def test_missing_or_invalid_caption_files_are_skipped(tmp_path: Path) -> None:
    bad = _vtt(tmp_path, "bad.vtt", "not a webvtt file")
    html = (
        "<section>"
        f'<video id="v" src="v.mp4" data-at="0" data-end="2">'
        f'<track kind="captions" src="{tmp_path / "nope.vtt"}"></video>'
        f'<track kind="captions" src="{bad}">'
        f'<track kind="metadata" src="{bad}">'
        "</section>"
    )
    imported = film_to_timeline(html)
    assert [layer.id for layer in imported.layers] == ["v"]


def test_caption_edge_cases_are_skipped(tmp_path: Path) -> None:
    vtt = _vtt(tmp_path, "edge.vtt", "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n\n00:00:03.000 --> 00:00:04.000\nkept\n")
    broken = tmp_path / "broken.vtt"
    broken.write_bytes(b"\xff\xfe not utf-8")
    html = (
        f'<track kind="captions" src="{vtt}">'
        f'<track kind="captions" src="{broken}">'
        '<track kind="captions">'
        f'<track src="{vtt}">'
    )
    imported = film_to_timeline(html)
    # the empty cue is dropped; the undecodable file and the src-less track are skipped;
    # a track with no kind defaults to subtitles and still imports
    assert [layer.source.text for layer in imported.layers] == ["kept", "kept"]


def test_overrides_block_is_applied_to_imported_layers() -> None:
    html = (
        '<meta name="viewport" content="width=640,height=360">'
        '<section><div id="t" data-at="0" data-end="2">old</div></section>'
        '<script id="overrides" type="application/json">'
        '{"version": 1, "edits": {"t": {"text": "new", "transform": {"x": 0.25, "y": 0.75}}, "ghost": {"text": "x"}}}'
        "</script>"
    )
    layer = film_to_timeline(html).layers[0]
    source = layer.source
    assert isinstance(source, TextSource) and source.text == "new"
    assert (layer.transform.x, layer.transform.y) == (pytest.approx(0.25), pytest.approx(0.75))


def test_documents_without_overrides_import_unchanged() -> None:
    base = '<section><video id="v" src="v.mp4" data-at="0" data-end="1"></video></section>'
    plain = film_to_timeline(base)
    empty_overrides = '<script id="overrides" type="application/json">{"version": 1, "edits": {}}</script>'
    unknown_overrides = (
        '<script id="overrides" type="application/json">{"version": 1, "edits": {"nope": {"text": "x"}}}</script>'
    )
    empty = film_to_timeline(base + empty_overrides)
    unknown = film_to_timeline(base + unknown_overrides)
    malformed = film_to_timeline(base + '<script id="overrides" type="application/json">{"edits": []}</script>')
    assert empty == plain
    assert unknown == plain
    assert malformed == plain


# --- CSS interpretation (OpenFilm audit #1) -------------------------------------------------


def _styled(css: str, body: str) -> str:
    """A film document with a viewport, one style block and the given clip markup."""
    return f'<meta name="viewport" content="width={W},height={H}"><style>{css}</style><section>{body}</section>'


def test_parse_css_rules_reads_selector_lists_and_specificity() -> None:
    rules = parse_css_rules("div, .a.b#c { left: 1px; color: red }")
    assert [(rule.selector, rule.specificity, rule.properties) for rule in rules] == [
        ("div", (0, 0, 1), {"left": "1px"}),
        (".a.b#c", (1, 2, 0), {"left": "1px"}),
    ]


def test_class_rule_applies_placement() -> None:
    html = _styled(
        ".hero{left:64px;top:36px;width:320px;height:180px}",
        '<img id="i" class="hero" src="i.png" data-at="0" data-end="2">',
    )
    tr = film_to_timeline(html).layers[0].transform
    assert (tr.x, tr.y) == (pytest.approx(64 / W), pytest.approx(36 / H))
    assert (tr.width, tr.height) == (pytest.approx(320 / W), pytest.approx(180 / H))


def test_inline_style_wins_over_class_rules() -> None:
    html = _styled(
        ".hero{left:64px;width:320px}",
        '<img id="i" class="hero" src="i.png" data-at="0" data-end="2" style="left: 128px; width: 160px">',
    )
    tr = film_to_timeline(html).layers[0].transform
    assert tr.x == pytest.approx(128 / W)
    assert tr.width == pytest.approx(160 / W)


def test_specificity_orders_tag_then_class_then_id() -> None:
    html = _styled(
        "img{left:0px} .hero{left:160px} #i{left:320px}",
        '<img id="i" class="hero" src="i.png" data-at="0" data-end="2">',
    )
    assert film_to_timeline(html).layers[0].transform.x == pytest.approx(320 / W)


def test_compound_class_selector_needs_every_class() -> None:
    html = _styled(
        ".a.b{left:64px}",
        '<img id="x" class="a b" src="x.png" data-at="0" data-end="1">'
        '<img id="y" class="a" src="y.png" data-at="1" data-end="2">',
    )
    both, one = film_to_timeline(html).layers
    assert both.transform.x == pytest.approx(64 / W)
    assert one.transform.x == 0.0


def test_later_rule_wins_at_equal_specificity() -> None:
    html = _styled(
        ".a{left:10px} .b{left:20px} .a{left:30px}",
        '<img id="i" class="a b" src="i.png" data-at="0" data-end="2">',
    )
    assert film_to_timeline(html).layers[0].transform.x == pytest.approx(30 / W)


def test_display_none_clips_are_skipped() -> None:
    html = _styled(
        ".gone{display:none}",
        '<img id="a" src="a.png" data-at="0">'
        '<img id="b" class="gone" src="b.png" data-at="1">'
        '<img id="c" src="c.png" data-at="2" data-end="3" style="display: none">'
        '<img id="d" src="d.png" data-at="3" data-end="4">',
    )
    imported = film_to_timeline(html)
    assert [layer.id for layer in imported.layers] == ["a", "d"]
    # a has no data-end: it ends where the next visible clip starts, not at hidden b
    assert (imported.layers[0].start_f, imported.layers[0].end_f) == (0, 90)


def test_opacity_and_transform_map_into_the_layer() -> None:
    html = _styled(
        ".fx{transform: translate(64px, 36px) rotate(45deg) scale(2); opacity: 0.5}",
        '<img id="i" class="fx" src="i.png" data-at="0" data-end="2" style="left: 64px; top: 36px">',
    )
    tr = film_to_timeline(html).layers[0].transform
    assert (tr.x, tr.y) == (pytest.approx(128 / W), pytest.approx(72 / H))
    assert (tr.rotation, tr.scale, tr.opacity) == (pytest.approx(-45), pytest.approx(2), pytest.approx(0.5))


def test_malformed_css_is_skipped() -> None:
    html = _styled(
        "not css at all .a{left:} .b{left:10px; bogus} "
        "@media (max-width: 10px){.c{left:99px}} .d:hover{left:88px} .e{left:20px",
        '<img id="i" class="a b c d" src="i.png" data-at="0" data-end="2">',
    )
    assert film_to_timeline(html).layers[0].transform.x == pytest.approx(10 / W)


def test_document_without_style_rules_imports_unchanged() -> None:
    body = '<section><video id="v" src="v.mp4" data-at="0" data-end="1" style="left: 32px"></video></section>'
    plain = film_to_timeline(body)
    assert film_to_timeline(f"<style></style>{body}") == plain
    assert film_to_timeline(f"<style>not css at all</style>{body}") == plain
    assert film_to_timeline(f"<style>}}</style>{body}") == plain
    assert plain.layers[0].transform.x == pytest.approx(32 / 1920)


# --- CSS keyframes and animation on clip time (OpenFilm #6) ---------------------------------


def test_parse_css_keyframes_reads_offsets_and_animatable_declarations() -> None:
    frames = parse_css_keyframes(
        "@keyframes slide { from { left: 0px } 50% { left: 320px; opacity: 0.5 } to { left: 640px; color: red } }"
    )
    assert frames == {
        "slide": [
            (0.0, {"left": "0px"}),
            (50.0, {"left": "320px", "opacity": "0.5"}),
            (100.0, {"left": "640px"}),
        ]
    }


def test_parse_css_keyframes_shares_selector_lists_and_clamps_offsets() -> None:
    frames = parse_css_keyframes("@keyframes a { 0%, 100% { opacity: 1 } 25.5% { opacity: 0 } 120% { left: 1px } }")
    assert frames == {
        "a": [(0.0, {"opacity": "1"}), (25.5, {"opacity": "0"}), (100.0, {"opacity": "1", "left": "1px"})]
    }


def test_parse_css_keyframes_later_block_with_the_same_name_wins() -> None:
    frames = parse_css_keyframes("@keyframes a { 0% { left: 1px } } @keyframes a { 0% { left: 2px } }")
    assert frames == {"a": [(0.0, {"left": "2px"})]}


def test_parse_css_keyframes_skips_malformed_css() -> None:
    css = (
        "@keyframes ok { 0% { left: 3px } 100% { left: 4px } }"
        "@keyframes bare { 50 { left: 1px } nope { left: 2px } }"
        "@keyframes unsupported { 0% { color: red } }"
        "@keyframes empty { }"
        "@keyframes dangling { 0% { left: 1px }"
    )
    assert parse_css_keyframes(css) == {"ok": [(0.0, {"left": "3px"}), (100.0, {"left": "4px"})]}


def test_parse_css_rules_keeps_animation_declarations_and_ignores_keyframes() -> None:
    rules = parse_css_rules("@keyframes slide { 0% { left: 0px } } .a { animation: slide 1s linear infinite }")
    assert [(rule.selector, rule.properties) for rule in rules] == [(".a", {"animation": "slide 1s linear infinite"})]


def test_animation_is_sampled_and_the_layer_split_into_segments() -> None:
    html = _styled(
        ".anim{animation: slide 1s linear infinite} @keyframes slide { 0% { left: 0px } 100% { left: 640px } }",
        '<img id="i" class="anim" src="i.png" data-at="0" data-end="1.5">',
    )
    imported = film_to_timeline(html)
    assert [layer.id for layer in imported.layers] == ["i_k0", "i_k1", "i_k2"]
    assert [(layer.start_f, layer.end_f) for layer in imported.layers] == [(0, 15), (15, 30), (30, 45)]
    # 1.5 s layer -> 3 segments; the 1 s animation loops, so segment starts sample 0%, 50%, 0%
    assert [round(layer.transform.x * W) for layer in imported.layers] == [0, 320, 0]


def test_finite_animation_returns_to_base_values_after_it_ends() -> None:
    html = _styled(
        ".anim{animation: fade 1s linear} @keyframes fade { from { opacity: 0 } to { opacity: 1 } }",
        '<img id="i" class="anim" src="i.png" data-at="0" data-end="2">',
    )
    imported = film_to_timeline(html)
    # 0 s and 0.5 s animate; 1 s and 1.5 s are past the end, and with no fill mode the base comes back
    assert [round(layer.transform.opacity, 2) for layer in imported.layers] == [0.0, 0.5, 1.0, 1.0]


def test_animation_that_samples_equal_at_start_and_midpoint_is_not_split() -> None:
    html = _styled(
        ".anim{animation: blink 0.5s linear infinite} @keyframes blink { 0% { left: 0px } 100% { left: 100px } }",
        '<img id="i" class="anim" src="i.png" data-at="0" data-end="2">',
    )
    imported = film_to_timeline(html)
    # the 0.5 s loop is back at 0% after 1 s, so the midpoint sample equals the start sample
    assert [layer.id for layer in imported.layers] == ["i"]
    assert imported.layers[0].transform.x == 0.0


def test_keyframe_tracks_fill_the_missing_ends_from_the_base_value() -> None:
    html = _styled(
        ".a{animation: grow 2s linear infinite; left: 10px} @keyframes grow { 50% { left: 90px; width: nope } }",
        '<img id="i" class="a" src="i.png" data-at="0" data-end="2">',
    )
    imported = film_to_timeline(html)
    # 4 segments sample 0%, 25%, 50%, 75%: the ends come from the base left (10px), so the
    # samples are 10, halfway to 90, 90, and halfway back to 10
    assert [round(layer.transform.x * W) for layer in imported.layers] == [10, 50, 90, 50]


def test_animation_longhands_win_over_the_shorthand() -> None:
    html = _styled(
        ".a{animation: other 1s linear infinite; animation-name: grow; animation-duration: 2s} "
        "@keyframes grow { from { left: 0px } to { left: 600px } } "
        "@keyframes other { from { left: 60px } to { left: 600px } }",
        '<img id="i" class="a" src="i.png" data-at="0" data-end="2">',
    )
    imported = film_to_timeline(html)
    # grow, 2 s, still infinite: 4 segments sampling 0%, 25%, 50%, 75%
    assert [layer.id for layer in imported.layers] == ["i_k0", "i_k1", "i_k2", "i_k3"]
    assert [round(layer.transform.x * W) for layer in imported.layers] == [0, 150, 300, 450]


def test_animation_transform_keyframes_interpolate_into_the_transform() -> None:
    html = _styled(
        ".a{animation: move 2s linear infinite} "
        "@keyframes move { 0% { transform: translate(0px, 0px) } "
        "100% { transform: translate(100px, 50px) rotate(90deg) } }",
        '<img id="i" class="a" src="i.png" data-at="0" data-end="2">',
    )
    imported = film_to_timeline(html)
    assert [layer.transform.x * W for layer in imported.layers] == pytest.approx([0, 25, 50, 75])
    assert [layer.transform.y * H for layer in imported.layers] == pytest.approx([0, 12.5, 25, 37.5])
    assert [layer.transform.rotation for layer in imported.layers] == pytest.approx([0, -22.5, -45, -67.5])


def test_clip_length_custom_property_sets_the_layer_duration() -> None:
    html = _styled(
        "#a{--clip-length: 1.5s} #b{--clip-length: 500ms} #c{--clip-length: 2} #d{--clip-length: nope}",
        '<img id="a" src="a.png" data-at="1">'
        '<img id="b" src="b.png" data-at="2" data-end="9">'
        '<img id="c" src="c.png" data-at="3">'
        '<img id="d" src="d.png" data-at="4" data-end="5">',
    )
    spans = {(layer.id, layer.start_f, layer.end_f) for layer in film_to_timeline(html).layers}
    assert spans == {("a", 30, 75), ("b", 60, 75), ("c", 90, 150), ("d", 120, 150)}


def test_fx_custom_properties_map_into_the_3d_transform() -> None:
    html = _styled(
        "#i{--fx-z: 250; --fx-rx: 15deg; --fx-ry: 0.5turn}",
        '<img id="i" src="i.png" data-at="0" data-end="1" style="--fx-z: 100px">',
    )
    tr = film_to_timeline(html).layers[0].transform
    assert (tr.z, tr.rotation_x, tr.rotation_y) == (pytest.approx(100.0), pytest.approx(15.0), pytest.approx(180.0))


def test_malformed_fx_properties_are_ignored() -> None:
    html = _styled(
        "#i{--fx-z: wide; --fx-rx: 15px; --fx-ry: nope}", '<img id="i" src="i.png" data-at="0" data-end="1">'
    )
    tr = film_to_timeline(html).layers[0].transform
    assert (tr.z, tr.rotation_x, tr.rotation_y) == (0.0, 0.0, 0.0)


def test_unknown_or_malformed_animation_is_ignored() -> None:
    html = _styled(
        "@keyframes slide { 0% { left: 0px } 100% { left: 100px } }"
        ".a{animation: ghost 1s linear} .b{animation: slide 0s linear} "
        ".c{animation: 1s linear} .d{animation: slide nope linear}",
        '<img id="a" class="a" src="a.png" data-at="0" data-end="1">'
        '<img id="b" class="b" src="b.png" data-at="0" data-end="1">'
        '<img id="c" class="c" src="c.png" data-at="0" data-end="1">'
        '<img id="d" class="d" src="d.png" data-at="0" data-end="1">',
    )
    assert [layer.id for layer in film_to_timeline(html).layers] == ["a", "b", "c", "d"]


def test_keyframes_without_an_animation_leave_the_import_unchanged() -> None:
    body = '<section><img id="i" src="i.png" data-at="0" data-end="2" style="left: 32px"></section>'
    plain = film_to_timeline(body)
    with_keyframes = film_to_timeline("<style>@keyframes slide { 0% { left: 0px } 100% { left: 10px } }</style>" + body)
    assert with_keyframes == plain


def test_overrides_follow_a_split_animated_clip() -> None:
    html = (
        f'<meta name="viewport" content="width={W},height={H}">'
        "<style>.a{animation: slide 2s linear infinite} "
        "@keyframes slide { 0% { left: 0px } 100% { left: 640px } }</style>"
        '<section><img id="i" class="a" src="i.png" data-at="0" data-end="2"></section>'
        '<script id="overrides" type="application/json">'
        '{"version": 1, "edits": {"i": {"transform": {"y": 0.75}}}}'
        "</script>"
    )
    imported = film_to_timeline(html)
    assert [layer.id for layer in imported.layers] == ["i_k0", "i_k1", "i_k2", "i_k3"]
    assert all(layer.transform.y == pytest.approx(0.75) for layer in imported.layers)
