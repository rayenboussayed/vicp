"""Caption presets and word-highlight captions: SVG frames plus SRT/VTT/ASS exports.

Builds a :class:`~vicp.core.schemas.Word` list for one spoken line, then for two
:class:`~vicp.core.caption_styles.CaptionStyle` presets draws the caption line at
several times with :class:`~vicp.core.media.captions.CaptionTrack`, highlighting
whichever word is active, and writes one SVG per sampled frame. The same words
are exported to SRT, WebVTT and ASS with
:func:`~vicp.core.media.captions.to_srt`, :func:`~vicp.core.media.captions.to_vtt` and
:func:`~vicp.core.media.captions.to_ass`, and every preset's ASS style line is saved with
:func:`~vicp.core.caption_styles.to_ass_header`.

Run from the repository root::

    python examples/captions.py
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.caption_styles import STYLES, CaptionStyle, get_style, list_styles, resolve_size, to_ass_header
from vicp.core.media.captions import CaptionTrack, to_ass, to_srt, to_vtt
from vicp.core.schemas import Word
from vicp.core.svg_scene import SvgNode, rect, render, svg, text
from vicp.core.text_layout import FontQuery, measure

OUT_DIR = Path(__file__).resolve().parent / "out"
WIDTH, HEIGHT = 1080, 1920
STYLE_NAMES = ("clean", "karaoke")
SPOKEN = "captions turn speech into words on screen"
FRAME_TIMES = [round(0.3 + 0.4 * index, 3) for index in range(6)]
# Baseline of the caption line as a fraction of frame height, per style position.
POSITION_Y = {"bottom": 0.86, "center": 0.5, "top": 0.14}


def _words() -> list[Word]:
    """One word per 0.38 s of speech, each held for 0.3 s."""
    step = 0.38
    return [
        Word(w=word, start=round(0.2 + index * step, 3), end=round(0.2 + index * step + 0.3, 3))
        for index, word in enumerate(SPOKEN.split())
    ]


def _advance(content: str, style: CaptionStyle, size: int) -> float:
    """Width of ``content`` at ``size`` px, measured with the style's font family."""
    return measure(content, FontQuery(family=style.font, size=size)).width


def _caption_frame(style: CaptionStyle, words: list[Word], t: float) -> SvgNode | None:
    """Draw the caption line active at ``t`` with its current word highlighted."""
    track = CaptionTrack(words, style.max_words, max_gap=0.6)
    active = track.active(t)
    if active is None:
        return None
    group_index, word_index = active
    line = track.groups[group_index]
    contents = [word.w.upper() if style.uppercase else word.w for word in line]
    # Shrink the preset size until the whole cue fits one line inside the frame margin.
    base = resolve_size(style, HEIGHT)
    natural = measure(" ".join(contents), FontQuery(style.font, base)).width
    size = max(1, int(base * min(1.0, WIDTH * 0.88 / natural))) if natural > 0 else base
    baseline = HEIGHT * POSITION_Y[style.position]
    gap = size * 0.25
    widths = [_advance(content, style, size) for content in contents]
    total = sum(widths) + gap * (len(line) - 1)
    left = (WIDTH - total) / 2

    children: list[SvgNode] = [rect(0, 0, WIDTH, HEIGHT, fill="#101418")]
    if style.background is not None:
        children.append(
            rect(
                round(left - size * 0.3, 1),
                round(baseline - size, 1),
                round(total + size * 0.6, 1),
                round(size * 1.3, 1),
                fill=style.background,
                rx=round(size * 0.15, 1),
            )
        )
    x = left
    for index, content in enumerate(contents):
        fill = style.highlight if index == word_index else style.color
        children.append(text(round(x, 1), round(baseline, 1), content, size=size, fill=fill))
        x += widths[index] + gap
    return svg(WIDTH, HEIGHT, children)


def main(out_dir: Path | None = None) -> None:
    """Write caption SVG frames and the SRT/VTT/ASS exports into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    words = _words()
    print(f"styles: {', '.join(list_styles())}")

    for name in STYLE_NAMES:
        style = get_style(name)
        if style is None:
            raise KeyError(f"unknown caption style {name!r}")
        written = 0
        for index, t in enumerate(FRAME_TIMES):
            node = _caption_frame(style, words, t)
            if node is None:
                continue
            (target / f"caption_{name}_{index:02d}.svg").write_text(render(node), encoding="utf-8")
            written += 1
        print(f"{name}: {written} frames ({style.max_words} words per cue, {style.position})")

    (target / "captions.srt").write_text(to_srt(words), encoding="utf-8")
    (target / "captions.vtt").write_text(to_vtt(words), encoding="utf-8")
    (target / "captions.ass").write_text(to_ass(words, WIDTH, HEIGHT), encoding="utf-8")
    headers = [f"# {name}\n{to_ass_header(style, WIDTH, HEIGHT)}" for name, style in sorted(STYLES.items())]
    (target / "caption_style_headers.txt").write_text("\n".join(headers) + "\n", encoding="utf-8")
    print(f"wrote captions.srt/.vtt/.ass and {len(headers)} ASS style headers")


if __name__ == "__main__":
    main()
