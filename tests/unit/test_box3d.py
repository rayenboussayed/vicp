"""3D box primitive: flat front face, shaded sides under rotation, viewer crossing."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.media.box3d import render_box3d
from vicp.core.media.compositor import Compositor
from vicp.core.schemas import Box3dSource, Timeline


def test_box3d_flat_front_face_and_transparent_corner() -> None:
    img = np.asarray(render_box3d(Box3dSource(color="#7aa2ff"), 320, 180))
    assert tuple(img[90, 160]) == (122, 162, 255, 255)  # front face at full shade
    assert img[0, 0, 3] == 0  # outside the box stays transparent


def test_box3d_yaw_shows_multiple_shades() -> None:
    turned = np.asarray(render_box3d(Box3dSource(color="#7aa2ff", rotate_y=45), 320, 180))
    colors = {tuple(int(c) for c in px) for row in turned[::7, ::7] for px in row if px[3] > 0}
    assert len(colors) >= 2  # front + side face shades (plus edges)


def test_box3d_custom_edge_color_changes_edges_only() -> None:
    plain = np.asarray(render_box3d(Box3dSource(color="#7aa2ff"), 320, 180))
    edged = np.asarray(render_box3d(Box3dSource(color="#7aa2ff", edge_color="#000000"), 320, 180))
    assert tuple(plain[90, 160]) == tuple(edged[90, 160])  # face fill unchanged
    assert not np.array_equal(plain, edged)  # edges differ


def test_box3d_past_viewer_raises() -> None:
    with pytest.raises(ValueError, match="crosses the viewer"):
        render_box3d(Box3dSource(depth=2.0, rotate_y=80, focal=0.3), 320, 180)


def test_box3d_schema_validation() -> None:
    with pytest.raises(ValidationError):
        Box3dSource(width=0)
    assert Box3dSource().focal == 6.0


def test_box3d_degenerate_guards() -> None:
    from vicp.core.media.box3d import render_box3d, render_cylinder3d, render_sphere3d
    from vicp.core.schemas import Box3dSource, Cylinder3dSource, Sphere3dSource

    with pytest.raises(ValueError, match="size must be positive"):
        render_box3d(Box3dSource(), 0, 180)
    with pytest.raises(ValueError, match="radius must be positive"):
        render_sphere3d(Sphere3dSource(), 0, 180)
    with pytest.raises(ValueError, match="radius/height must be positive"):
        render_cylinder3d(Cylinder3dSource(), 0, 180)
    # Zero-depth box (via model_construct, bypassing schema gt=0): side faces
    # degenerate to zero normals and are skipped; the front face still draws.
    flat = Box3dSource.model_construct(
        kind="box3d",
        width=0.4,
        height=0.4,
        depth=0.0,
        color="#ff0000",
        edge_color=None,
        line_width=2,
        rotate_x=0.0,
        rotate_y=0.0,
        focal=6.0,
    )
    assert render_box3d(flat, 320, 180).getpixel((160, 90))[0] > 200
    # Single-segment cylinder (via model_construct): side quads degenerate to
    # zero-area and are skipped; the caps still render without raising.
    rod = Cylinder3dSource.model_construct(
        kind="cylinder3d",
        radius=0.25,
        height=0.4,
        color="#ff0000",
        edge_color=None,
        line_width=2,
        segments=1,
        rotate_x=0.0,
        rotate_y=0.0,
        focal=6.0,
    )
    assert render_cylinder3d(rod, 320, 180).size == (320, 180)


def test_sphere3d_centre_and_shading() -> None:
    from vicp.core.media.box3d import render_sphere3d
    from vicp.core.schemas import Sphere3dSource

    img = np.asarray(render_sphere3d(Sphere3dSource(color="#7aa2ff"), 320, 180))
    assert img[90, 160][3] == 255 and img[90, 160][2] > 200  # centre painted near full shade
    assert img[0, 0, 3] == 0
    turned = np.asarray(render_sphere3d(Sphere3dSource(color="#7aa2ff", rotate_y=40, rotate_x=20), 320, 180))
    colors = {tuple(int(v) for v in px) for row in turned[::5, ::5] for px in row if px[3] > 0}
    assert len(colors) >= 3  # band shading varies across the sphere
    with pytest.raises(ValueError, match="crosses the viewer"):
        render_sphere3d(Sphere3dSource(radius=2.0, focal=0.3), 320, 180)


def test_cylinder3d_shading_and_caps() -> None:
    from vicp.core.media.box3d import render_cylinder3d
    from vicp.core.schemas import Cylinder3dSource

    img = np.asarray(render_cylinder3d(Cylinder3dSource(color="#7aa2ff", rotate_y=30, rotate_x=25), 320, 180))
    assert img[90, 160][3] == 255 and img[0, 0, 3] == 0
    colors = {tuple(int(v) for v in px) for row in img[::5, ::5] for px in row if px[3] > 0}
    assert len(colors) >= 3  # side facets + caps shade differently
    with pytest.raises(ValueError, match="crosses the viewer"):
        render_cylinder3d(Cylinder3dSource(radius=2.0, focal=0.3), 320, 180)


def test_box3d_layer_paints_in_compositor() -> None:
    timeline = Timeline.model_validate(
        {
            "width": 320,
            "height": 180,
            "duration_f": 30,
            "layers": [
                {
                    "id": "box",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "box3d", "color": "#ff0000", "rotate_y": 30},
                }
            ],
        }
    )
    frame = Compositor(timeline, lambda ref: (_ for _ in ()).throw(KeyError(ref))).frame(0)
    assert frame[90, 160][0] > 200 and frame[90, 160][1] < 80

    sphere_timeline = Timeline.model_validate(
        {
            "width": 320,
            "height": 180,
            "duration_f": 30,
            "layers": [
                {
                    "id": "ball",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "sphere3d", "color": "#00ff00"},
                }
            ],
        }
    )
    sphere_frame = Compositor(sphere_timeline, lambda ref: (_ for _ in ()).throw(KeyError(ref))).frame(0)
    assert sphere_frame[90, 160][1] > 200

    cylinder_timeline = Timeline.model_validate(
        {
            "width": 320,
            "height": 180,
            "duration_f": 30,
            "layers": [
                {
                    "id": "can",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "cylinder3d", "color": "#0000ff", "rotate_y": 30},
                }
            ],
        }
    )
    cylinder_frame = Compositor(cylinder_timeline, lambda ref: (_ for _ in ()).throw(KeyError(ref))).frame(0)
    assert cylinder_frame[90, 160][2] > 100  # cylinder dispatch paints (shaded side)
