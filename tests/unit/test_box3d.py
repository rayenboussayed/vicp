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


def _box_shape(color: str, **extra: object) -> dict[str, object]:
    return {"kind": "box3d", "color": color, "width": 0.1, "height": 0.1, "depth": 0.1, **extra}


def _alpha_centroid(frame: np.ndarray) -> tuple[float, float]:
    alpha = frame[..., 3].astype(float)
    ys, xs = np.nonzero(alpha)
    return float(xs.mean()), float(ys.mean())


def test_scene3d_schema_validation() -> None:
    from pydantic import ValidationError

    from vicp.core.schemas import Scene3dSource

    with pytest.raises(ValidationError):
        Scene3dSource(objects=[])
    with pytest.raises(ValidationError, match="parent must be an earlier object index"):
        Scene3dSource.model_validate({"objects": [{"shape": _box_shape("#ff0000"), "parent": 0}]})
    with pytest.raises(ValidationError):
        Scene3dSource.model_validate({"objects": [{"shape": _box_shape("#ff0000"), "parent": -1}]})
    scene = Scene3dSource.model_validate(
        {"objects": [{"shape": _box_shape("#ff0000")}, {"shape": _box_shape("#00ff00"), "parent": 0}]}
    )
    assert scene.objects[1].parent == 0 and scene.rotate_x == 0.0 and scene.focal == 6.0


def test_scene3d_nearer_object_occludes_farther() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    def centre(red_z: float, blue_z: float) -> tuple[int, int, int, int]:
        scene = Scene3dSource.model_validate(
            {
                "objects": [
                    {"shape": _box_shape("#ff0000", edge_color="#000000"), "z": red_z},
                    {"shape": _box_shape("#0000ff"), "z": blue_z},
                ]
            }
        )
        return tuple(int(v) for v in np.asarray(render_scene3d(scene, 320, 180))[90, 160])

    assert centre(red_z=-1.0, blue_z=1.0)[:3] == (255, 0, 0)  # z is depth: negative is nearer
    assert centre(red_z=1.0, blue_z=-1.0)[2] > 200  # swap: blue box now in front


def test_scene3d_hierarchy_composes_parent_transform() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    parent = {"shape": _box_shape("#ff0000"), "rotate_z": 90, "scale": 2}
    child = {"shape": _box_shape("#00ff00"), "x": 0.25, "parent": 0}
    frame = np.asarray(render_scene3d(Scene3dSource.model_validate({"objects": [parent, child]}), 320, 180))
    # Parent roll turns the child's +x offset into +y and the 2x scale doubles it:
    # 0.25 * 2 = 0.5 scene units = 45 px below centre.
    assert frame[135, 160][1] > 150  # child painted below the parent
    assert frame[90, 205][1] < 60  # ...not at the unrotated +x offset
    assert frame[90, 160][0] > 150  # the parent itself stays centred


def test_scene3d_camera_orbit_moves_object_toward_centre() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    def centroid(**camera: object) -> tuple[float, float]:
        scene = Scene3dSource.model_validate({"objects": [{"shape": _box_shape("#ff0000"), "x": 0.5}], **camera})
        return _alpha_centroid(np.asarray(render_scene3d(scene, 320, 180)))

    assert centroid()[0] > 190  # offset box sits right of centre
    assert abs(centroid(rotate_y=70)[0] - 160) < 20  # camera yaw swings it back toward the axis
    assert abs(centroid(rotate_x=70)[1] - 90) < 8  # pitch keeps the centred y


def test_scene3d_culls_objects_past_the_viewer() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    behind = Scene3dSource.model_validate({"objects": [{"shape": _box_shape("#ff0000"), "z": -8}]})
    assert not np.asarray(render_scene3d(behind, 320, 180))[..., 3].any()
    mixed = Scene3dSource.model_validate(
        {"objects": [{"shape": _box_shape("#ff0000"), "z": -8}, {"shape": _box_shape("#00ff00")}]}
    )
    frame = np.asarray(render_scene3d(mixed, 320, 180))
    assert frame[90, 160][3] == 255 and frame[90, 160][1] > 100  # only the visible object paints


def test_scene3d_renders_sphere_and_cylinder_shapes() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    scene = Scene3dSource.model_validate(
        {
            "objects": [
                {"shape": {"kind": "sphere3d", "color": "#00ff00"}, "x": -0.5},
                {"shape": {"kind": "cylinder3d", "color": "#0000ff"}, "x": 0.5},
            ]
        }
    )
    frame = np.asarray(render_scene3d(scene, 320, 180))
    assert frame[90, 115][1] > 100  # sphere on the left
    assert frame[90, 205][2] > 100  # cylinder on the right


def test_scene3d_layer_paints_in_compositor() -> None:
    timeline = Timeline.model_validate(
        {
            "width": 320,
            "height": 180,
            "duration_f": 30,
            "layers": [
                {
                    "id": "scene",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "scene3d", "objects": [{"shape": _box_shape("#ff0000")}]},
                }
            ],
        }
    )
    frame = Compositor(timeline, lambda ref: (_ for _ in ()).throw(KeyError(ref))).frame(0)
    assert frame[90, 160][0] > 150


def test_scene_single_box_matches_standalone() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    shape = {"kind": "box3d", "color": "#7aa2ff", "width": 0.4, "height": 0.4, "depth": 0.25}
    standalone = np.asarray(render_box3d(Box3dSource.model_validate(shape), 320, 180))
    scene = np.asarray(render_scene3d(Scene3dSource.model_validate({"objects": [{"shape": shape}]}), 320, 180))
    # One node at the origin through a default camera is the standalone render,
    # including the default darkened edges.
    assert np.array_equal(scene, standalone)


def test_scene_shape_rotation_orients_the_object() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    def frame(**shape: object) -> np.ndarray:
        base = {"kind": "box3d", "color": "#ff0000", "width": 0.4, "height": 0.4}
        return np.asarray(
            render_scene3d(Scene3dSource.model_validate({"objects": [{"shape": base | shape}]}), 320, 180)
        )

    flat, turned = frame(), frame(rotate_y=45)
    assert not np.array_equal(flat, turned)  # the shape's own rotation is applied
    colors = {tuple(int(v) for v in px) for row in turned[::7, ::7] for px in row if px[3] > 0}
    assert len(colors) >= 2  # front and side shades visible


def test_scene3d_physics_falls_over_time() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    scene = Scene3dSource.model_validate(
        {"objects": [{"shape": _box_shape("#ff0000"), "physics": {"height": 2.0, "floor_y": 1.0}}]}
    )

    def centroid_y(t: float) -> float:
        return _alpha_centroid(np.asarray(render_scene3d(scene, 320, 180, t)))[1]

    # y grows downward: the falling box moves lower on screen over time.
    assert centroid_y(0.0) < centroid_y(0.3) < centroid_y(0.6)


def test_scene3d_collision_solver_moves_spheres() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    scene = Scene3dSource.model_validate(
        {
            "objects": [
                {
                    "shape": {"kind": "sphere3d", "color": "#ff0000"},
                    "x": -0.3,
                    "physics": {"height": 0.0, "floor_y": 0.0, "collide": True, "velocity_x": 1.0, "gravity": 0},
                },
                {
                    "shape": {"kind": "sphere3d", "color": "#0000ff"},
                    "x": 0.3,
                    "physics": {"height": 0.0, "floor_y": 0.0, "collide": True, "velocity_x": -1.0, "gravity": 0},
                },
            ]
        }
    )
    early = np.asarray(render_scene3d(scene, 320, 180, 0.0))
    late = np.asarray(render_scene3d(scene, 320, 180, 1.0))
    assert not np.array_equal(early, late)
    # Deterministic: the same time renders identically.
    assert np.array_equal(late, np.asarray(render_scene3d(scene, 320, 180, 1.0)))


def test_scene3d_collision_radius_for_every_shape() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    shapes = [{"kind": "box3d"}, {"kind": "sphere3d"}, {"kind": "cylinder3d"}]
    scene = Scene3dSource.model_validate(
        {
            "objects": [
                {"shape": shape, "x": -0.4 + 0.4 * i, "physics": {"height": 1.0, "floor_y": 0.0, "collide": True}}
                for i, shape in enumerate(shapes)
            ]
        }
    )
    frame = np.asarray(render_scene3d(scene, 320, 180, 0.25))
    assert frame[..., 3].max() > 0  # every shape still renders through the solver


def test_scene3d_spring_joint() -> None:
    import pytest

    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    scene = Scene3dSource.model_validate(
        {
            "objects": [
                {"shape": {"kind": "sphere3d"}, "physics": {"height": 1.0, "collide": True}},
                {
                    "shape": {"kind": "sphere3d"},
                    "x": 1.0,
                    "physics": {"height": 1.0, "collide": True, "spring_to": 0, "spring_k": 5.0},
                },
            ]
        }
    )
    frame = np.asarray(render_scene3d(scene, 320, 180, 0.5))
    assert frame[..., 3].max() > 0
    dangling = Scene3dSource.model_validate(
        {"objects": [{"shape": {"kind": "sphere3d"}, "physics": {"collide": True, "spring_to": 5}}]}
    )
    with pytest.raises(ValueError, match="spring_to"):
        render_scene3d(dangling, 320, 180, 0.5)


def test_simulate_scene3d_report() -> None:
    from vicp.core.media.box3d import simulate_scene3d
    from vicp.core.schemas import Scene3dSource

    scene = Scene3dSource.model_validate(
        {
            "objects": [
                {"shape": {"kind": "sphere3d"}, "physics": {"height": 0.0, "collide": True}},
                {
                    "shape": {"kind": "sphere3d"},
                    "x": 0.3,
                    "physics": {"height": 0.0, "collide": True, "velocity_x": -1.0},
                },
            ]
        }
    )
    report = simulate_scene3d(scene, 320, 180, 0.1)
    assert report["nodes"] == [0, 1]
    assert len(report["bodies"]) == 2 and isinstance(report["impacts"], list)


def test_scene3d_friction_rotates_a_box() -> None:
    from vicp.core.media.box3d import render_scene3d
    from vicp.core.schemas import Scene3dSource

    scene = Scene3dSource.model_validate(
        {
            "objects": [
                {
                    "shape": {"kind": "box3d", "color": "#ff0000"},
                    "physics": {"height": 0.0, "floor_y": 0.0, "collide": True, "velocity_x": 2.0, "friction": 0.2},
                }
            ]
        }
    )
    early = np.asarray(render_scene3d(scene, 320, 180, 0.0))
    late = np.asarray(render_scene3d(scene, 320, 180, 0.5))
    assert not np.array_equal(early, late)
