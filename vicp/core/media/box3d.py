"""3D box primitive: flat-shaded projected faces (painter-sorted, back-face culled).

Corners rotate pitch-then-yaw (the same axis order as the perspective effect),
project about the box centre with the pinhole model from ``fx._project_quad``
(normalized by the box's shorter side), and faces draw far-to-near. Face shade
follows the view-facing component of the rotated normal: front faces full
brightness, grazing faces dark. Orientation is static per source instance -
animating a box's turn is done with a perspective effect on the layer (which
warps the raster) or by keyframing between source instances.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..schemas import Box3dSource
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
