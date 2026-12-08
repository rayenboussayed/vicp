"""Render a title card with the scene components and save it as SVG and PNG.

Builds the Remotion-style ``text_card`` component from
:mod:`vicp.core.scene_components`, serialises the scene tree with
:mod:`vicp.core.svg_scene` and rasterises the same markup with the Pillow
fallback in :mod:`vicp.core.media.svg_raster`.

Run from the repository root::

    python examples/text_card.py
"""

from __future__ import annotations

from pathlib import Path

from vicp.core.media.svg_raster import rasterize_svg
from vicp.core.scene_components import text_card
from vicp.core.svg_scene import render

OUT_DIR = Path(__file__).resolve().parent / "out"


def main(out_dir: Path | None = None) -> None:
    """Render the card into ``out_dir`` (default: ``examples/out``)."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    card = text_card(
        "vicp examples",
        "a text card from scene_components",
        width=1080,
        height=1920,
        accent="#ff5a36",
    )
    markup = render(card)
    svg_path = target / "text_card.svg"
    svg_path.write_text(markup, encoding="utf-8")
    png_path = target / "text_card.png"
    rasterize_svg(markup, (540, 960)).save(png_path)
    print(f"wrote {svg_path} and {png_path}")


if __name__ == "__main__":
    main()
