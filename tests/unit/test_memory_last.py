"""Memory/leak tests for the last modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_final3.py``: a warm-up call so module imports and shared
caches are not counted as growth, then ``tracemalloc`` over a repeated loop, plus a
weakref where retention is the risk. Bounds are deliberately generous (whole
mebibytes, never absolute allocation counts) - these tests catch leaks and
unbounded growth, they do not measure exact allocations.

Each API was grepped across every ``test_memory*.py`` first. The suggested
``page_render.validate_page``, ``interchange.from_edl``, ``stock_fetch.search_all``,
``frame_inspect.inspect_frame_gaps``, ``svg_scene.SubtreeCache``,
``media_dir.register_fonts`` and ``determinism.digest_image`` APIs are already
covered by another memory test, so they are left out. What remains here:
``media.easing`` (every curve), ``media.colors`` (rgba parsing),
``media.captions`` (word loading, grouping, SRT/VTT/ASS sidecars and the active-word
track), ``film.vtt`` (WebVTT parsing with word timings),
``color_scopes.curve_lut``, ``palette_match.distance``, ``media.lut`` (format
sniffing and the HDR transfer functions) and the ``scene_components`` builders
``test_memory_parity.py`` does not touch (it only checks ``text_card``).
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref

MIB = 1024 * 1024


def test_media_easing_all_curves_do_not_grow_memory() -> None:
    from vicp.core.media.easing import EASES, ease

    names = sorted(EASES)
    assert ease("linear", 0.25) == 0.25  # warm-up
    for name in names:
        assert abs(ease(name, 0.0)) < 1e-6  # outBack(0) is 2.2e-16, not exact
        assert abs(ease(name, 1.0) - 1.0) < 1e-6  # float maths, not exact for inBack
    assert ease("linear", -1.0) == 0.0 and ease("linear", 2.0) == 1.0  # clamped

    tracemalloc.start()
    for index in range(5000):
        name = names[index % len(names)]
        value = ease(name, (index % 101) / 100)
        # back/elastic overshoot past the unit interval; nothing may return NaN or explode
        assert -1.0 <= value <= 2.0
    _, peak = tracemalloc.get_traced_memory()
    del value
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_media_colors_rgba_does_not_grow_memory() -> None:
    from vicp.core.media.colors import rgba

    assert rgba("#ff0000") == (255, 0, 0, 255)  # warm-up

    tracemalloc.start()
    for index in range(5000):
        red = index % 256
        color = f"#{red:02x}{(index * 3) % 256:02x}{(index * 7) % 256:02x}"
        parsed = rgba(color)
        assert parsed == (red, (index * 3) % 256, (index * 7) % 256, 255)
        with_alpha = rgba(color + f"{index % 256:02x}")
        assert with_alpha[:3] == parsed[:3] and with_alpha[3] == index % 256
    _, peak = tracemalloc.get_traced_memory()
    del parsed, with_alpha
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_media_captions_sidecars_do_not_grow_memory() -> None:
    from vicp.core.media.captions import CaptionTrack, load_words, to_ass, to_srt, to_vtt

    words = load_words([{"w": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(20)])
    assert to_srt(words).startswith("1\n")  # warm-up: grouping and clock formatting

    # Nothing at module level may keep a track alive once the caller drops it.
    probe = CaptionTrack(words, 4, 0.35)
    track_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        parsed = load_words([{"w": f"w{j}", "start": j * 0.5, "end": j * 0.5 + 0.4} for j in range(12)])
        max_words = 1 + index % 8
        max_gap = (index % 5) / 10
        srt = to_srt(parsed, max_words=max_words, max_gap=max_gap)
        vtt = to_vtt(parsed, max_words=max_words, max_gap=max_gap)
        ass = to_ass(parsed, 1080, 1920, max_words=1 + index % 5, max_gap=max_gap)
        assert srt and vtt.startswith("WEBVTT") and "[Events]" in ass
        track = CaptionTrack(parsed, 4, 0.35)
        assert track.active(0.0) is not None
    _, peak = tracemalloc.get_traced_memory()
    del parsed, srt, vtt, ass, track
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert track_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_film_vtt_parse_does_not_grow_memory() -> None:
    from vicp.core.film.vtt import parse_vtt

    sample = (
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\n"
        "<00:00:01.000>Hello <00:00:02.000>brave <00:00:03.000>world\n\n"
        "00:00:05.500 --> 00:00:07.250\n"
        "second cue\n\n"
    )
    document = parse_vtt(sample)
    assert len(document.cues) == 2 and len(document.cues[0].words) == 3  # warm-up

    # Nothing at module level may keep a parsed cue alive once the document is dropped.
    probe = parse_vtt(sample)
    cue_ref = weakref.ref(probe.cues[0])
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        document = parse_vtt(sample + f"\n00:00:0{index % 10}.000 --> 00:00:0{index % 10}.500\ncue {index}\n")
        assert len(document.cues) == 3
        assert document.cues[0].words[0][2] == "Hello"
        assert document.cues[-1].text == f"cue {index}"
    _, peak = tracemalloc.get_traced_memory()
    del document
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert cue_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_color_scopes_curve_lut_does_not_grow_memory() -> None:
    from vicp.core.color_scopes import curve_lut

    assert curve_lut([]) == list(range(256))  # warm-up: identity curve
    identity = curve_lut([(0.0, 0.0), (1.0, 1.0)])
    assert identity[0] == 0 and identity[-1] == 255

    tracemalloc.start()
    for index in range(5000):
        points = [(i / (1 + index % 7), ((i + index) % 5) / 4) for i in range(index % 6)]
        lut = curve_lut(points)
        assert len(lut) == 256
        assert all(0 <= value <= 255 for value in lut)
    _, peak = tracemalloc.get_traced_memory()
    del lut
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_palette_match_distance_does_not_grow_memory() -> None:
    from vicp.core.palette_match import distance

    assert distance([(0, 0, 0)], [(3, 4, 0)]) == 5.0  # warm-up
    assert distance([], [(1, 2, 3)]) == 0.0

    tracemalloc.start()
    for index in range(5000):
        first = [(index % 256, (index * 3) % 256, (index * 7) % 256) for _ in range(1 + index % 6)]
        second = [((index + step) % 256, step, 255 - step) for step in range(1 + index % 5)]
        value = distance(first, second)
        assert value >= 0.0
        assert distance(first, first) == 0.0
    _, peak = tracemalloc.get_traced_memory()
    del first, second, value
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_media_lut_transfers_do_not_grow_memory() -> None:
    import numpy as np

    from vicp.core.media.lut import detect_format, to_sdr, transfer_from_hlg, transfer_from_pq

    assert detect_format("LUT_3D_SIZE 2") == "cube"  # warm-up: content sniffing
    assert detect_format("<ProcessList><ColorCorrection/></ProcessList>") == "ctf"
    assert detect_format("<ProcessList/>") == "clf"
    values = np.linspace(0.0, 1.0, 64)
    hlg = transfer_from_hlg(values)
    assert hlg[0] == 0.0 and hlg[-1] == 1.0
    assert transfer_from_pq(values)[-1] == 1.0 and to_sdr(values)[-1] == 1.0

    tracemalloc.start()
    for index in range(2000):
        kind = ("cube", "ctf", "clf")[index % 3]
        text = {
            "cube": "LUT_3D_SIZE 2",
            "ctf": "<ProcessList><ColorCorrection/></ProcessList>",
            "clf": "<ProcessList/>",
        }[kind]
        assert detect_format(text) == kind
        encoded = np.linspace(0.0, 1.0, 16 + index % 48)
        hlg = transfer_from_hlg(encoded)
        pq = transfer_from_pq(encoded)
        sdr = to_sdr(hlg)
        assert hlg.shape == pq.shape == sdr.shape == encoded.shape
        assert float(hlg.min()) >= 0.0 and float(hlg.max()) <= 1.0
    _, peak = tracemalloc.get_traced_memory()
    del text, encoded, hlg, pq, sdr
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_scene_components_builders_do_not_grow_memory() -> None:
    from vicp.core.scene_components import (
        bar_chart,
        caption_line,
        cinematic_bars,
        fade,
        stat_card,
        talking_head,
    )

    assert stat_card("users", "1.2M").tag == "svg"  # warm-up

    # Nothing at module level may keep a built scene node alive once the caller drops it.
    probe = talking_head()
    node_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        values = [float((index + step) % 11) for step in range(1 + index % 9)]
        labels = [f"label-{step}" for step in range(len(values))]
        width = 320 + 4 * (index % 40)
        height = 240 + 4 * (index % 30)
        nodes = (
            stat_card("views", f"{index}"),
            bar_chart(values, labels, width=width, height=height),
            caption_line(f"caption {index}", width=width, height=120),
            talking_head(width, height, name=f"Speaker {index % 3}"),
            cinematic_bars(width, height, bar_ratio=(index % 5) / 10),
            fade(stat_card("faded", str(index)), (index % 11) / 10),
        )
        assert all(node.children for node in nodes)
    _, peak = tracemalloc.get_traced_memory()
    del nodes
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert node_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
