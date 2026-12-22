"""3D primitives (box, sphere, cylinder) and scene graphs: flat-shaded projected faces.

Corners rotate pitch-then-yaw (the same axis order as the perspective effect),
project about the primitive centre with the pinhole model from
``fx._project_quad``, and faces draw far-to-near with back faces culled. Face
shade follows the view-facing component of the rotated normal: front faces
full brightness, grazing faces dark. Orientation is static per source
instance - animating a turn is done with a perspective effect on the layer
(which warps the raster) or by keyframing between source instances.

A :class:`Scene3dSource` puts several primitives in one scene graph: each node
has its own position/rotation/scale and may inherit an earlier node's
transform, and every face from every object is depth-sorted together against a
single perspective camera, so objects occlude each other correctly.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..physics3d import SphereBody, bounce_height, simulate, simulate_spheres
from ..schemas import Box3dSource, Cylinder3dSource, Scene3dNode, Scene3dSource, Sphere3dSource
from .colors import rgba

# Corner signs: 0..3 front (z=-1), 4..7 back (z=+1), each (-x,-y),(x,-y),(x,y),(-x,y) order per z layer.
_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
)
# Outward-wound faces (verified by their unrotated normals pointing away from centre).
_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 2, 1),
    (5, 6, 7, 4),
    (0, 1, 5, 4),
    (3, 7, 6, 2),
    (0, 4, 7, 3),
    (1, 2, 6, 5),
)

# A face is its vertex indices plus the normal in local space (unit for flat faces,
# the raw point sum for spheres - matching how shading was computed before scenes).
Face = tuple[list[int], np.ndarray]
# Painted face: depth, fill, polygon, edge (None = fill only), edge width.
FaceItem = tuple[float, tuple[int, int, int, int], list[tuple[float, float]], tuple[int, int, int, int] | None, int]


def _rotation(rotate_x: float, rotate_y: float) -> np.ndarray:
    pitch, yaw = math.radians(rotate_x), math.radians(rotate_y)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    combined: np.ndarray = ry @ rx
    return combined


def _rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _box_local(spec: Box3dSource, width: int, height: int) -> tuple[np.ndarray, list[Face]]:
    """Box vertices (frame-half units, centred) and its outward faces."""
    half = min(width, height) / 2
    if half <= 0:
        raise ValueError("box3d size must be positive")
    box_w, box_h, box_d = spec.width * width, spec.height * height, spec.depth * width
    points = _SIGNS * np.array([box_w / 2 / half, box_h / 2 / half, box_d / 2 / half])
    faces: list[Face] = []
    for indices in _FACES:
        face = list(indices)
        pts = points[face]
        normal = np.cross(pts[1] - pts[0], pts[3] - pts[0])
        norm = float(np.linalg.norm(normal))
        if norm <= 0:
            continue  # a zero-depth box has degenerate side faces
        faces.append((face, normal / norm))
    return points, faces


def _sphere_local(spec: Sphere3dSource, width: int, height: int) -> tuple[np.ndarray, list[Face]]:
    """Sphere vertices (frame-half units) and its lat/long quads with shading normals."""
    radius_px = spec.radius * height
    half = min(width, height) / 2
    if half <= 0 or radius_px <= 0:
        raise ValueError("sphere3d radius must be positive")
    points: list[tuple[float, float, float]] = []
    for i in range(spec.rings + 1):
        phi = -math.pi / 2 + math.pi * i / spec.rings
        for j in range(spec.segments):
            theta = 2 * math.pi * j / spec.segments
            points.append(
                (
                    radius_px * math.cos(phi) * math.sin(theta),
                    radius_px * math.sin(phi),
                    radius_px * math.cos(phi) * math.cos(theta),
                )
            )
    pts = np.array(points, dtype=float) / half
    normals = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
    faces: list[Face] = []
    cols = spec.segments
    for i in range(spec.rings):
        for j in range(cols):
            nxt = (j + 1) % cols
            quad = [i * cols + j, i * cols + nxt, (i + 1) * cols + nxt, (i + 1) * cols + j]
            faces.append((quad, normals[quad].mean(axis=0)))
    return pts, faces


def _cylinder_local(spec: Cylinder3dSource, width: int, height: int) -> tuple[np.ndarray, list[Face]]:
    """Cylinder vertices (frame-half units) and its side quads plus caps."""
    radius_px = spec.radius * height
    height_px = spec.height * height
    half = min(width, height) / 2
    if half <= 0 or radius_px <= 0 or height_px <= 0:
        raise ValueError("cylinder3d radius/height must be positive")
    points: list[tuple[float, float, float]] = []
    for j in range(spec.segments):
        theta = 2 * math.pi * j / spec.segments
        points.append((radius_px * math.sin(theta), -height_px / 2, radius_px * math.cos(theta)))  # top ring
    for j in range(spec.segments):
        theta = 2 * math.pi * j / spec.segments
        points.append((radius_px * math.sin(theta), height_px / 2, radius_px * math.cos(theta)))  # bottom ring
    points.append((0.0, -height_px / 2, 0.0))  # top centre
    points.append((0.0, height_px / 2, 0.0))  # bottom centre
    top_centre, bottom_centre = 2 * spec.segments, 2 * spec.segments + 1
    pts = np.array(points, dtype=float) / half
    faces: list[Face] = []
    cols = spec.segments
    for j in range(cols):
        nxt = (j + 1) % cols
        quad = [j, nxt, cols + nxt, cols + j]  # top_j -> top_next -> bottom_next -> bottom_j
        pts_quad = pts[quad]
        normal = np.cross(pts_quad[1] - pts_quad[0], pts_quad[3] - pts_quad[0])
        norm = float(np.linalg.norm(normal))
        if norm > 0:
            faces.append((quad, normal / norm))
    # Caps: fans through the rim points plus the centre (star-convex polygons).
    faces.append(([*range(cols), top_centre], np.array([0.0, -1.0, 0.0])))
    faces.append(([*range(cols, 2 * cols), bottom_centre], np.array([0.0, 1.0, 0.0])))
    return pts, faces


def _shape_local(
    shape: Box3dSource | Sphere3dSource | Cylinder3dSource, width: int, height: int
) -> tuple[np.ndarray, list[Face]]:
    if isinstance(shape, Box3dSource):
        return _box_local(shape, width, height)
    if isinstance(shape, Sphere3dSource):
        return _sphere_local(shape, width, height)
    return _cylinder_local(shape, width, height)


def _project(
    points: np.ndarray, centre: np.ndarray, half: float, rotation: np.ndarray, focal: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate/project centred points (frame-half units); raises past the viewer."""
    rotated = points @ rotation.T
    depths = focal + rotated[:, 2]
    if float(depths.min()) <= 0.05:
        raise ValueError("3D primitive crosses the viewer (focal too small for this orientation)")
    screen = centre + rotated[:, :2] * half * (focal / depths)[:, None]
    return screen, depths, rotated


def _shaded(base: tuple[int, int, int, int], nz: float) -> tuple[int, int, int, int]:
    shade = 0.45 + 0.55 * float(-nz)
    return (round(base[0] * shade), round(base[1] * shade), round(base[2] * shade), base[3])


def _edge_of(
    fill: tuple[int, int, int, int], edge_base: tuple[int, int, int, int] | None
) -> tuple[int, int, int, int] | None:
    if edge_base is not None:
        return edge_base
    return (round(fill[0] * 0.45), round(fill[1] * 0.45), round(fill[2] * 0.45), fill[3])


def _paint_faces(draw: ImageDraw.ImageDraw, items: list[FaceItem]) -> None:
    """Draw (depth, fill, polygon, edge, width) faces far-to-near; edge None means fill only."""
    for _depth, fill, polygon, edge, width in sorted(items, key=lambda item: item[0], reverse=True):
        draw.polygon(polygon, fill=fill)
        if edge is not None:
            draw.line([*polygon, polygon[0]], fill=edge, width=width, joint="curve")


def render_box3d(spec: Box3dSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` centred in a ``width`` x ``height`` RGBA image."""
    half = min(width, height) / 2
    points, faces = _box_local(spec, width, height)
    rotation = _rotation(spec.rotate_x, spec.rotate_y)
    screen, depths, _rotated = _project(points, np.array([width / 2, height / 2]), half, rotation, spec.focal)
    base = rgba(spec.color)
    edge_base = rgba(spec.edge_color) if spec.edge_color is not None else None
    items: list[FaceItem] = []
    for indices, normal in faces:
        n = rotation @ normal
        nz = float(n[2] / max(np.linalg.norm(n), 1e-12))
        if nz >= 0:
            continue  # back-facing (viewer sits at -z)
        fill = _shaded(base, nz)
        items.append(
            (
                float(depths[indices].mean()),
                fill,
                [tuple(screen[i]) for i in indices],
                _edge_of(fill, edge_base),
                spec.line_width,
            )
        )
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _paint_faces(ImageDraw.Draw(img), items)
    return img


def render_sphere3d(spec: Sphere3dSource, width: int, height: int) -> Image.Image:
    """Render a lat/long sphere: shaded quads, back hemisphere culled, painter-sorted."""
    half = min(width, height) / 2
    points, faces = _sphere_local(spec, width, height)
    rotation = _rotation(spec.rotate_x, spec.rotate_y)
    screen, depths, _rotated = _project(points, np.array([width / 2, height / 2]), half, rotation, spec.focal)
    base = rgba(spec.color)
    items: list[FaceItem] = []
    for indices, normal in faces:
        n = rotation @ normal
        nz = float(n[2] / np.linalg.norm(n))
        if nz >= 0:
            continue
        items.append((float(depths[indices].mean()), _shaded(base, nz), [tuple(screen[k]) for k in indices], None, 1))
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _paint_faces(ImageDraw.Draw(img), items)
    return img


def render_cylinder3d(spec: Cylinder3dSource, width: int, height: int) -> Image.Image:
    """Render a cylinder: shaded side quads plus top/bottom caps, painter-sorted."""
    half = min(width, height) / 2
    points, faces = _cylinder_local(spec, width, height)
    rotation = _rotation(spec.rotate_x, spec.rotate_y)
    screen, depths, _rotated = _project(points, np.array([width / 2, height / 2]), half, rotation, spec.focal)
    base = rgba(spec.color)
    edge_base = rgba(spec.edge_color) if spec.edge_color is not None else None
    items: list[FaceItem] = []
    for indices, normal in faces:
        n = rotation @ normal
        nz = float(n[2] / np.linalg.norm(n))
        if nz >= 0:
            continue
        fill = _shaded(base, nz)
        items.append(
            (
                float(depths[indices].mean()),
                fill,
                [tuple(screen[k]) for k in indices],
                _edge_of(fill, edge_base),
                spec.line_width,
            )
        )
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _paint_faces(ImageDraw.Draw(img), items)
    return img


def _node_matrix(node: Scene3dNode, t: float = 0.0) -> np.ndarray:
    """4x4 local matrix: uniform scale, then X, Y, Z rotation, then translation.

    A node with ``physics`` has its y replaced by the bouncing height above
    ``floor_y`` at time ``t`` (y grows downward, so the height is subtracted).
    """
    matrix = np.eye(4)
    matrix[:3, :3] = (_rotation_z(node.rotate_z) @ _rotation(node.rotate_x, node.rotate_y)) * node.scale
    y = node.y
    if node.physics is not None:
        motion = node.physics
        height, _velocity = bounce_height(
            motion.height, motion.velocity, motion.gravity, motion.restitution, t - motion.start_s
        )
        y = motion.floor_y - height
    matrix[:3, 3] = (node.x, y, node.z)
    return matrix


def _collision_radius(node: Scene3dNode, width: int, height: int) -> float:
    """Bounding-sphere radius in scene units (1 unit = half the shorter frame side)."""
    half = min(width, height) / 2
    shape = node.shape
    if isinstance(shape, Sphere3dSource):
        radius_px = shape.radius * height
    elif isinstance(shape, Cylinder3dSource):
        radius_px = max(shape.radius * height, shape.height * height / 2)
    else:
        radius_px = max(shape.width * width, shape.height * height, shape.depth * width) / 2
    return radius_px / half * node.scale


def _collision_half(node: Scene3dNode, width: int, height: int) -> tuple[float, float, float]:
    """AABB half extents for non-sphere shapes (zero for spheres: they keep the exact path)."""
    half = min(width, height) / 2
    shape = node.shape
    if isinstance(shape, Sphere3dSource):
        return (0.0, 0.0, 0.0)
    if isinstance(shape, Cylinder3dSource):
        extents = (shape.radius * height, shape.height * height / 2, shape.radius * height)
    else:
        extents = (shape.width * width / 2, shape.height * height / 2, shape.depth * width / 2)
    hx, hy, hz = extents
    return hx / half * node.scale, hy / half * node.scale, hz / half * node.scale


def _collision_bodies(spec: Scene3dSource, width: int, height: int) -> tuple[list[int], list[SphereBody]]:
    """Indices and initial bodies of the collide nodes (empty when none opt in)."""
    indices: list[int] = []
    bodies: list[SphereBody] = []
    node_to_body: dict[int, int] = {}
    for index, node in enumerate(spec.objects):
        motion = node.physics
        if motion is None or not motion.collide:
            continue
        node_to_body[index] = len(bodies)
        indices.append(index)
        bodies.append(
            SphereBody(
                x=node.x,
                y=motion.floor_y - motion.height,
                z=node.z,
                vx=motion.velocity_x,
                vy=-motion.velocity,  # upward positive in the schema, -y in the renderer
                vz=motion.velocity_z,
                radius=_collision_radius(node, width, height),
                half=_collision_half(node, width, height),
                mass=motion.mass,
                restitution=motion.restitution,
                floor_y=motion.floor_y,
                damping=motion.damping,
                sensor=motion.sensor,
                friction=motion.friction,
            )
        )
    # Resolve spring joints only between colliding nodes (a joint to a static
    # node would silently do nothing, so it is an error instead).
    for node_index, body_index in node_to_body.items():
        motion = spec.objects[node_index].physics
        assert motion is not None
        if motion.spring_to is None:
            continue
        target = node_to_body.get(motion.spring_to)
        if target is None:
            raise ValueError(f"spring_to must reference an earlier colliding node: {motion.spring_to!r}")
        bodies[body_index].spring_to = target
        bodies[body_index].spring_k = motion.spring_k
        bodies[body_index].spring_rest = motion.spring_rest
    return indices, bodies


def simulate_scene3d(spec: Scene3dSource, width: int, height: int, t: float) -> dict[str, Any]:
    """Collision report for a scene at time ``t``: solved bodies and impact events."""
    indices, bodies = _collision_bodies(spec, width, height)
    result = simulate(bodies, t, max_steps=None)  # no silent freeze on long scenes
    return {
        "nodes": indices,
        "bodies": [dataclasses.asdict(body) for body in result.bodies],
        "impacts": [dataclasses.asdict(impact) for impact in result.impacts],
    }


def render_scene3d(spec: Scene3dSource, width: int, height: int, t: float = 0.0) -> Image.Image:
    """Render a scene graph: every object through one camera, all faces depth-sorted together.

    Nodes compose parent-first (``world = parent @ local``), so a child follows
    its parent's rotation, scale and position. Faces from different objects are
    painted far-to-near in one pass, which is what lets a nearer object cover a
    farther one. An object crossing the viewer plane is culled (a scene is not
    a single primitive, so it has no fatal orientation). Nodes that opt into
    collisions run in the multi-body solver together.
    """
    half = min(width, height) / 2
    centre = np.array([width / 2, height / 2])
    camera = _rotation(spec.rotate_x, spec.rotate_y)
    colliding, bodies = _collision_bodies(spec, width, height)
    placements = dict(zip(colliding, simulate_spheres(bodies, t, max_steps=None), strict=True)) if bodies else {}
    matrices: list[np.ndarray] = []
    items: list[FaceItem] = []
    for index, node in enumerate(spec.objects):
        local = _node_matrix(node, t)
        body = placements.get(index)
        if body is not None:
            local[:3, 3] = (body.x, body.y, body.z)
            if body.angle or body.rot_x or body.rot_y:
                orientation = _rotation_z(math.degrees(body.angle)) @ _rotation(
                    math.degrees(body.rot_x), math.degrees(body.rot_y)
                )
                local[:3, :3] = orientation @ local[:3, :3]
        world = local if node.parent is None else matrices[node.parent] @ local
        matrices.append(world)
        points, faces = _shape_local(node.shape, width, height)
        shape_rotation = _rotation(node.shape.rotate_x, node.shape.rotate_y)
        points = points @ shape_rotation.T
        world_points = points @ world[:3, :3].T + world[:3, 3]
        cam = world_points @ camera.T
        depths = spec.focal + cam[:, 2]
        if float(depths.min()) <= 0.05:
            continue  # behind (or crossing) the viewer
        screen = centre + cam[:, :2] * half * (spec.focal / depths)[:, None]
        base = rgba(node.shape.color)
        if isinstance(node.shape, Sphere3dSource):
            edge_base, line_width, has_edges = None, 1, False
        else:
            edge_base = rgba(node.shape.edge_color) if node.shape.edge_color is not None else None
            line_width = node.shape.line_width
            has_edges = True
        for indices, normal in faces:
            n = camera @ (world[:3, :3] @ (shape_rotation @ normal))
            nz = float(n[2] / np.linalg.norm(n))
            if nz >= 0:
                continue  # back-facing
            fill = _shaded(base, nz)
            edge = _edge_of(fill, edge_base) if has_edges else None
            items.append((float(depths[indices].mean()), fill, [tuple(screen[k]) for k in indices], edge, line_width))
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _paint_faces(ImageDraw.Draw(img), items)
    return img
