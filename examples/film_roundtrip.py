"""Round-trip a Timeline through film.html: export, re-import and print the summary.

Builds a small :class:`~vicp.core.schemas.Timeline` (a text layer, a placed
image layer and an audio track), renders it to film.html with
:func:`vicp.core.film_html.timeline_to_film_html`, summarises the document with
:func:`vicp.core.film_html.parse_film_html`, imports it back into a Timeline with
:func:`vicp.core.film_html.film_to_timeline` and validates the result.

Run from the repository root::

    python examples/film_roundtrip.py
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.film_html import film_to_timeline, parse_film_html, timeline_to_film_html, validate_timeline_import
from vicp.core.schemas import AudioTrack, ImageSource, Layer, TextSource, Timeline, Transform

OUT_DIR = Path(__file__).resolve().parent / "out"


def _timeline() -> Timeline:
    """A Timeline with a title, a placed image and one audio track."""
    return Timeline(
        fps=30,
        width=640,
        height=360,
        duration_f=90,
        layers=[
            Layer(id="title", start_f=0, end_f=90, source=TextSource(text="Hello film.html")),
            Layer(
                id="logo",
                start_f=15,
                end_f=60,
                source=ImageSource(asset="logo.png"),
                transform=Transform(x=0.8, y=0.2, anchor=(0.0, 0.0), width=0.2, height=0.2),
            ),
        ],
        audio=[AudioTrack(asset="voice.wav", role="voice", duration_s=2.0)],
    )


def main(out_dir: Path | None = None) -> None:
    """Write ``film.html`` into ``out_dir`` and print the summary of both directions."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    html = timeline_to_film_html(_timeline(), "roundtrip")
    film_path = target / "film.html"
    film_path.write_text(html, encoding="utf-8")
    print(f"wrote {film_path}")
    print(f"film summary: {parse_film_html(html)}")
    imported = film_to_timeline(html)
    print(f"re-imported: {imported.width}x{imported.height} @ {imported.fps} fps, {imported.duration_f} frames")
    for layer in imported.layers:
        print(f"  {layer.id}: [{layer.start_f}, {layer.end_f}) {type(layer.source).__name__}")
    errors = validate_timeline_import(imported)
    print(f"validation: {errors if errors else 'ok'}")


if __name__ == "__main__":
    main()
