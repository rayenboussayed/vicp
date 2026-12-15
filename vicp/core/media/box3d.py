"""3D primitives (box, sphere, cylinder): flat-shaded projected faces, painter-sorted.

Corners rotate pitch-then-yaw (the same axis order as the perspective effect),
project about the primitive centre with the pinhole model from
``fx._project_quad``, and faces draw far-to-near with back faces culled. Face
shade follows the view-facing component of the rotated normal: front faces
full brightness, grazing faces dark. Orientation is static per source
instance - animating a turn is done with a perspective effect on the layer
(which warps the raster) or by keyframing between source instances.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..schemas import Box3dSource, Cylinder3dSource, Sphere3dSource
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


def _rotation(rotate_x: float, rotate_y: float) -> np.ndarray:
    pitch, yaw = math.radians(rotate_x), math.radians(rotate_y)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    combined: np.ndarray = ry @ rx
    return combined


def render_box3d(spec: Box3dSource, width: int, height: int) -> Image.Image:
    """Render ``spec`` centred in a ``width`` x ``height`` RGBA image."""
    box_w, box_h, box_d = spec.width * width, spec.height * height, spec.depth * width
    half = min(box_w, box_h) / 2
    if half <= 0:
        raise ValueError("box3d size must be positive")
    rotation = _rotation(spec.rotate_x, spec.rotate_y)
    local = _SIGNS * np.array([box_w / 2 / half, box_h / 2 / half, box_d / 2 / half])
    rotated = local @ rotation.T
    depths = spec.focal + rotated[:, 2]
    if float(depths.min()) <= 0.05:
        raise ValueError("box3d crosses the viewer (focal too small for this orientation)")
    centre = np.array([width / 2, height / 2])
    screen = centre + rotated[:, :2] * half * (spec.focal / depths)[:, None]
    base = rgba(spec.color)
    edge_base = rgba(spec.edge_color) if spec.edge_color is not None else None
    faces: list[tuple[float, tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for face in _FACES:
        pts = rotated[list(face)]
        normal = np.cross(pts[1] - pts[0], pts[3] - pts[0])
        norm = float(np.linalg.norm(normal))
        if norm <= 0:
            continue
        normal = normal / norm
        if normal[2] >= 0:
            continue  # back-facing (viewer sits at -z)
        shade = 0.45 + 0.55 * float(-normal[2])
        fill: tuple[int, int, int, int] = (
            round(base[0] * shade),
            round(base[1] * shade),
            round(base[2] * shade),
            base[3],
        )
        edge: tuple[int, int, int, int] = (
            edge_base
            if edge_base is not None
            else (round(fill[0] * 0.45), round(fill[1] * 0.45), round(fill[2] * 0.45), fill[3])
        )
        faces.append((float(depths[list(face)].mean()), fill, face, edge))
    faces.sort(key=lambda item: item[0], reverse=True)  # far faces first (painter's algorithm)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for _depth, face_fill, face, face_edge in faces:
        polygon = [tuple(screen[i]) for i in face]
        draw.polygon(polygon, fill=face_fill)
        draw.line([*polygon, polygon[0]], fill=face_edge, width=spec.line_width, joint="curve")
    return img


def _project_points(
    points_px: np.ndarray, centre: np.ndarray, half: float, rotation: np.ndarray, focal: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate/project local points (px, centred) about ``centre``; raises past the viewer."""
    rotated = (points_px / half) @ rotation.T
    depths = focal + rotated[:, 2]
    if float(depths.min()) <= 0.05:
        raise ValueError("3D primitive crosses the viewer (focal too small for this orientation)")
    screen = centre + rotated[:, :2] * half * (focal / depths)[:, None]
    return screen, depths, rotated


def _shaded(base: tuple[int, int, int, int], nz: float) -> tuple[int, int, int, int]:
    shade = 0.45 + 0.55 * float(-nz)
    return (round(base[0] * shade), round(base[1] * shade), round(base[2] * shade), base[3])


def _paint_faces(
    draw: ImageDraw.ImageDraw,
    items: list[tuple[float, tuple[int, int, int, int], list[tuple[float, float]], tuple[int, int, int, int] | None]],
    line_width: int = 1,
) -> None:
    """Draw (depth, fill, polygon, edge) faces far-to-near; edge None means fill only."""
    for _depth, fill, polygon, edge in sorted(items, key=lambda item: item[0], reverse=True):
        draw.polygon(polygon, fill=fill)
        if edge is not None:
            draw.line([*polygon, polygon[0]], fill=edge, width=line_width, joint="curve")


def render_sphere3d(spec: Sphere3dSource, width: int, height: int) -> Image.Image:
    """Render a lat/long sphere: shaded quads, back hemisphere culled, painter-sorted."""
    radius_px = spec.radius * height
    half = min(width, height) / 2
    if half <= 0 or radius_px <= 0:
        raise ValueError("sphere3d radius must be positive")
    rotation = _rotation(spec.rotate_x, spec.rotate_y)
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
    screen, depths, rotated = _project_points(
        np.array(points, dtype=float), np.array([width / 2, height / 2]), half, rotation, spec.focal
    )
    normals = rotated / np.maximum(np.linalg.norm(rotated, axis=1, keepdims=True), 1e-12)
    base = rgba(spec.color)
    items: list[
        tuple[float, tuple[int, int, int, int], list[tuple[float, float]], tuple[int, int, int, int] | None]
    ] = []
    cols = spec.segments
    for i in range(spec.rings):
        for j in range(cols):
            nxt = (j + 1) % cols
            quad = [i * cols + j, i * cols + nxt, (i + 1) * cols + nxt, (i + 1) * cols + j]
            centre_normal = normals[quad].mean(axis=0)
            if centre_normal[2] >= 0:
                continue
            items.append(
                (
                    float(depths[quad].mean()),
                    _shaded(base, float(centre_normal[2])),
                    [tuple(screen[k]) for k in quad],
                    None,
                )
            )
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _paint_faces(ImageDraw.Draw(img), items)
    return img


def render_cylinder3d(spec: Cylinder3dSource, width: int, height: int) -> Image.Image:
    """Render a cylinder: shaded side quads plus top/bottom caps, painter-sorted."""
    radius_px = spec.radius * height
    height_px = spec.height * height
    half = min(width, height) / 2
    if half <= 0 or radius_px <= 0 or height_px <= 0:
        raise ValueError("cylinder3d radius/height must be positive")
    rotation = _rotation(spec.rotate_x, spec.rotate_y)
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
    screen, depths, rotated = _project_points(
        np.array(points, dtype=float), np.array([width / 2, height / 2]), half, rotation, spec.focal
    )
    base = rgba(spec.color)
    edge_base = rgba(spec.edge_color) if spec.edge_color is not None else None
    items: list[
        tuple[float, tuple[int, int, int, int], list[tuple[float, float]], tuple[int, int, int, int] | None]
    ] = []

    def face_items(indices: list[int], normal: np.ndarray) -> None:
        if normal[2] >= 0:
            return
        fill = _shaded(base, float(normal[2]))
        edge = (
            edge_base
            if edge_base is not None
            else (round(fill[0] * 0.45), round(fill[1] * 0.45), round(fill[2] * 0.45), fill[3])
        )
        items.append((float(depths[indices].mean()), fill, [tuple(screen[k]) for k in indices], edge))

    cols = spec.segments
    for j in range(cols):
        nxt = (j + 1) % cols
        quad = [j, nxt, cols + nxt, cols + j]  # top_j -> top_next -> bottom_next -> bottom_j
        pts = rotated[quad]
        normal = np.cross(pts[1] - pts[0], pts[3] - pts[0])
        norm = float(np.linalg.norm(normal))
        if norm > 0:
            face_items(quad, normal / norm)
    # Caps: fans through the rim points plus the centre (star-convex polygons).
    top_normal = rotation @ np.array([0.0, -1.0, 0.0])
    face_items([*range(cols), top_centre], top_normal)
    bottom_normal = rotation @ np.array([0.0, 1.0, 0.0])
    face_items([*range(cols, 2 * cols), bottom_centre], bottom_normal)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    _paint_faces(ImageDraw.Draw(img), items, line_width=spec.line_width)
    return img
