"""Plan overlapping scenes, describe them at several times and cross-fade a contact sheet.

Lays three two-second scenes on a ten-fps timeline with a one-second overlap
using :func:`vicp.core.scene_graph.plan_scenes`, prints the scene under several
times with :func:`vicp.core.scene_graph.get_scene_info`, then draws every frame
through a fake compositor with :func:`vicp.core.scene_graph.render_scenes` -
one solid colour per scene, so the overlap frames come out as blends - and
tiles the frames into a contact sheet (grid from
:func:`vicp.core.frame_sampler.contact_sheet_grid`).

Run from the repository root::

    python examples/scene_plan.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from vicp.core.frame_sampler import contact_sheet_grid
from vicp.core.scene_graph import auto_duration, get_scene_info, plan_scenes, render_scenes, to_dict, validate
from vicp.core.schemas import Timeline

OUT_DIR = Path(__file__).resolve().parent / "out"
FPS = 10
LENGTHS_S = [2.0, 2.0, 2.0]
OVERLAP_S = 1.0
NAMES = ["intro", "demo", "outro"]
TIMES = [0.0, 0.5, 2.0, 3.0, 4.0]
TILE = (96, 54)
COLORS = ["#ff3b30", "#34c759", "#0a84ff"]  # one per scene, so overlaps blend


class FakeCompositor:
    """Duck-typed compositor: a real timeline and one solid colour per drawn frame."""

    def __init__(self, tl: Timeline, colors: list[str]) -> None:
        self.tl = tl
        self.colors = colors
        self.calls = 0

    def frame(self, f: int) -> Image.Image:
        # render_scenes draws the plan scene by scene, so consecutive calls walk COLORS in order.
        image = Image.new("RGB", TILE, self.colors[self.calls])
        self.calls += 1
        ImageDraw.Draw(image).text((4, 4), f"{f:02d}", fill="#ffffff")
        return image


def _contact_sheet(frames: list[Image.Image]) -> Image.Image:
    """Tile ``frames`` left to right into a grid sized by contact_sheet_grid."""
    cols, rows = contact_sheet_grid(len(frames))
    tile_w, tile_h = frames[0].size
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), "#000000")
    for index, frame in enumerate(frames):
        sheet.paste(frame, ((index % cols) * tile_w, (index // cols) * tile_h))
    return sheet


def main(out_dir: Path | None = None) -> None:
    """Write ``scene_plan.json`` and ``scene_contact_sheet.png`` into ``out_dir``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    plan = plan_scenes(LENGTHS_S, names=NAMES, overlap_s=OVERLAP_S)
    print(f"{len(plan.scenes)} scenes, total {plan.total_s:.2f}s, auto {auto_duration(plan):.2f}s")
    print(f"crossfades: {plan.crossfades}")
    print(f"validation: {validate(plan) or 'ok'}")
    for t in TIMES:
        print(f"t={t:4.1f}s  {get_scene_info(plan, t)}")

    json_path = target / "scene_plan.json"
    json_path.write_text(json.dumps(to_dict(plan), indent=2), encoding="utf-8")

    tl = Timeline(fps=FPS, width=TILE[0], height=TILE[1], duration_f=round(plan.total_s * FPS))
    frames_per_scene = round(LENGTHS_S[0] * FPS)
    frames = render_scenes(FakeCompositor(tl, [color for color in COLORS for _ in range(frames_per_scene)]), plan)
    sheet_path = target / "scene_contact_sheet.png"
    sheet = _contact_sheet(frames)
    sheet.save(sheet_path)
    print(f"wrote {json_path} and {sheet_path} ({len(frames)} frames, {sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
