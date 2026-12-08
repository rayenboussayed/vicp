"""Frame inspection options: crop clamping, centre zoom, layer id labels and old defaults."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from tests.conftest import b64
from vicp.core.media.compositor import Compositor
from vicp.schemas import Timeline
from vicp.service import Service, png_bytes

pytestmark = pytest.mark.anyio


def main_timeline() -> Timeline:
    return Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [
                {"id": "title", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "Hi"}},
                {
                    "id": "box",
                    "start_f": 0,
                    "end_f": 15,
                    "transform": {"x": 0.75, "y": 0.5},
                    "source": {"kind": "shape", "shape": "rect", "width": 0.2, "height": 0.2, "color": "#ff8800"},
                },
            ],
        }
    )


def png(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGBA")


def changed(a: bytes, b: bytes) -> bool:
    return ImageChops.difference(png(a), png(b)).getbbox() is not None


async def test_crop_is_clamped_to_the_frame(svc: Service, media: dict[str, Path]) -> None:
    s = svc.create_session("inspect")
    svc.import_asset(s.id, "head.png", data_base64=b64(media["head"]))
    base = svc.inspect_frame(s.id, "head.png", 0, None)
    assert png(base).size == (64, 48)
    # A crop wider than the frame clamps to it and keeps every pixel.
    assert svc.inspect_frame(s.id, "head.png", 0, None, crop=(-10, -20, 500, 500)) == base
    assert png(svc.inspect_frame(s.id, "head.png", 0, None, crop=(16, 8, 32, 16))).size == (32, 16)
    # Partly and fully outside: still at least one pixel, never an error.
    assert png(svc.inspect_frame(s.id, "head.png", 0, None, crop=(60, 40, 100, 100))).size == (4, 8)
    assert png(svc.inspect_frame(s.id, "head.png", 0, None, crop=(100, 100, 10, 10))).size == (1, 1)
    with pytest.raises(ValueError, match="crop"):
        svc.inspect_frame(s.id, "head.png", 0, None, crop=(0, 0, 0, 10))


async def test_zoom_centres_after_crop_and_is_validated(svc: Service, media: dict[str, Path]) -> None:
    s = svc.create_session("zoom")
    svc.import_asset(s.id, "head.png", data_base64=b64(media["head"]))
    base = svc.inspect_frame(s.id, "head.png", 0, None)
    assert svc.inspect_frame(s.id, "head.png", 0, None, zoom=1.0) == base
    assert png(svc.inspect_frame(s.id, "head.png", 0, None, zoom=2.0)).size == (32, 24)
    assert png(svc.inspect_frame(s.id, "head.png", 0, None, crop=(0, 0, 32, 24), zoom=2.0)).size == (16, 12)
    for bad in (0.5, 0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="zoom"):
            svc.inspect_frame(s.id, "head.png", 0, None, zoom=bad)


async def test_ids_labels_the_timeline_layers(svc: Service, media: dict[str, Path]) -> None:
    s = svc.create_session("ids")
    svc.import_asset(s.id, "head.png", data_base64=b64(media["head"]))
    svc.save_timeline(s.id, "main", main_timeline())
    base = svc.inspect_frame(s.id, "head.png", 0, None)
    labelled = svc.inspect_frame(s.id, "head.png", 0, None, ids=True)
    assert png(labelled).size == png(base).size and changed(base, labelled)
    # The labels follow the crop: a right-half crop still contains the 'box' layer's label.
    right = svc.inspect_frame(s.id, "head.png", 0, None, crop=(32, 0, 32, 48))
    right_ids = svc.inspect_frame(s.id, "head.png", 0, None, crop=(32, 0, 32, 48), ids=True)
    assert changed(right, right_ids)
    # An empty session has no layers to label.
    empty = svc.create_session("no timeline")
    svc.import_asset(empty.id, "head.png", data_base64=b64(media["head"]))
    with pytest.raises(ValueError, match="timeline"):
        svc.inspect_frame(empty.id, "head.png", 0, None, ids=True)


async def test_save_still_options_and_defaults(svc: Service) -> None:
    s = svc.create_session("stills")
    svc.save_timeline(s.id, "main", main_timeline())
    plain = svc.save_still(s.id, "main", 3, "plain")
    assert plain.name == "plain.png"
    # Defaults are exactly the old behaviour: the rendered frame, untouched.
    assert svc.resolve(s.id, "plain.png").read_bytes() == png_bytes(svc.render_frame(s.id, "main", 3))
    assert png(svc.resolve(s.id, "plain.png").read_bytes()).size == (64, 36)
    small = svc.save_still(s.id, "main", 3, "small", crop=(8, 4, 40, 20), zoom=2.0)
    assert png(svc.resolve(s.id, small.name).read_bytes()).size == (20, 10)
    marked = svc.save_still(s.id, "main", 3, "marked", ids=True)
    assert changed(svc.resolve(s.id, "plain.png").read_bytes(), svc.resolve(s.id, marked.name).read_bytes())
    # Crop to where the box layer sits: the shifted label still lands inside the view.
    region = svc.save_still(s.id, "main", 3, "region", crop=(36, 8, 24, 20))
    region_ids = svc.save_still(s.id, "main", 3, "region_ids", crop=(36, 8, 24, 20), ids=True)
    assert changed(svc.resolve(s.id, region.name).read_bytes(), svc.resolve(s.id, region_ids.name).read_bytes())
    # A layer left outside the crop is dropped; the title's label still marks the view.
    left = svc.save_still(s.id, "main", 3, "left", crop=(0, 0, 32, 36))
    left_ids = svc.save_still(s.id, "main", 3, "left_ids", crop=(0, 0, 32, 36), ids=True)
    assert changed(svc.resolve(s.id, left.name).read_bytes(), svc.resolve(s.id, left_ids.name).read_bytes())


def test_frame_collects_the_boxes_it_drew() -> None:
    tl = Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 2,
            "layers": [
                {"id": "on", "start_f": 0, "end_f": 2, "source": {"kind": "shape", "shape": "rect"}},
                {
                    "id": "off",
                    "start_f": 0,
                    "end_f": 2,
                    "transform": {"x": 5.0},
                    "source": {"kind": "shape", "shape": "rect"},
                },
            ],
        }
    )
    boxes: dict[str, tuple[int, int, int, int]] = {}
    arr = Compositor(tl, lambda ref: Path(ref)).frame(0, boxes)
    assert arr.shape == (36, 64, 3) and set(boxes) == {"on"}
    x0, y0, x1, y1 = boxes["on"]
    assert 0 <= x0 < x1 <= 64 and 0 <= y0 < y1 <= 36
