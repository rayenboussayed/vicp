"""Closed-form bouncing-body motion for 3D scene nodes (the Python physics slice).

A body falls under gravity toward a floor, rebounds with an energy loss and
comes to rest; its height and velocity at any time are computed analytically
per bounce segment, so the result is pure and deterministic (no time-stepping
state to carry between frames).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

# After this many rebounds the remaining motion is below any visible scale.
MAX_BOUNCES = 32


def bounce_height(
    height: float,
    velocity: float,
    gravity: float,
    restitution: float,
    t: float,
) -> tuple[float, float]:
    """Height above the floor and vertical velocity (upward positive) at time ``t``.

    ``height`` is the initial height, ``velocity`` the initial upward speed,
    ``gravity`` the downward acceleration and ``restitution`` the fraction of
    the impact speed kept after a rebound (0 stops dead, 1 never settles).
    Negative time returns the initial state; with no gravity the body keeps
    its straight-line motion.
    """
    if t <= 0.0:
        return height, velocity
    if gravity <= 0.0:
        return max(0.0, height + velocity * t), velocity
    remaining = t
    for _ in range(MAX_BOUNCES):
        # Time to reach the floor from (height, velocity): the positive root of
        # height + velocity*dt - gravity*dt^2/2 = 0.
        impact_speed = math.sqrt(max(0.0, velocity * velocity + 2.0 * gravity * height))
        fall_s = (velocity + impact_speed) / gravity
        if remaining <= fall_s:
            return (
                max(0.0, height + velocity * remaining - 0.5 * gravity * remaining * remaining),
                velocity - gravity * remaining,
            )
        remaining -= fall_s
        velocity = impact_speed * restitution  # rebound upward, losing energy
        height = 0.0
        if velocity <= 0.0:
            break
    return 0.0, 0.0


@dataclass
class SphereBody:
    """One sphere in the multi-body solver (scene units; y grows downward)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    radius: float = 0.2
    mass: float = 1.0
    restitution: float = 0.5
    floor_y: float | None = None
    spring_to: int | None = None
    spring_k: float = 0.0
    spring_rest: float = 0.0
    damping: float = 0.0
    sensor: bool = False
    half: tuple[float, float, float] = (0.0, 0.0, 0.0)
    friction: float = 0.0
    angle: float = 0.0
    spin: float = 0.0
    rot_x: float = 0.0
    rot_y: float = 0.0
    wx: float = 0.0
    wy: float = 0.0


@dataclass
class SphereImpact:
    """One collision between two bodies in the solver (index pair + closing speed)."""

    a: int
    b: int
    speed: float


@dataclass
class SimulationResult:
    """Final body states and every impact that happened along the way."""

    bodies: list[SphereBody]
    impacts: list[SphereImpact]


def _inertia(body: SphereBody) -> tuple[float, float, float]:
    """Diagonal moments of inertia: solid sphere or solid cuboid, per axis."""
    if body.half == (0.0, 0.0, 0.0):
        moment = 0.4 * body.mass * body.radius * body.radius
        return moment, moment, moment
    hx, hy, hz = body.half
    return (
        body.mass * (hy * hy + hz * hz) / 3.0,
        body.mass * (hx * hx + hz * hz) / 3.0,
        body.mass * (hx * hx + hy * hy) / 3.0,
    )


@dataclass
class Contact:
    """One overlapping pair in a step: the normal from a to b and the contact point.

    ``approach`` is the closing speed measured at detection; the accumulated
    ``normal_impulse``/``tangent_impulse`` make the solver passes converge
    (a clamped, non-negative impulse) instead of re-applying raw impulses.
    """

    a: int
    b: int
    nx: float
    ny: float
    nz: float
    overlap: float
    point: tuple[float, float, float] | None = None
    approach: float = 0.0
    normal_impulse: float = 0.0
    tangent_impulse: float = 0.0


def _apply_torque(body: SphereBody, r: tuple[float, float, float], j: tuple[float, float, float]) -> None:
    """Add the angular velocity an impulse ``j`` at offset ``r`` gives (diagonal inertia)."""
    ix, iy, iz = _inertia(body)
    body.wx += (r[1] * j[2] - r[2] * j[1]) / ix
    body.wy += (r[2] * j[0] - r[0] * j[2]) / iy
    body.spin += (r[0] * j[1] - r[1] * j[0]) / iz


def _rotation_matrix(rot_x: float, rot_y: float, rot_z: float) -> list[list[float]]:
    """3x3 rotation Rz @ Ry @ Rx for the body's orientation angles (radians)."""
    cx, sx = math.cos(rot_x), math.sin(rot_x)
    cy, sy = math.cos(rot_y), math.sin(rot_y)
    cz, sz = math.cos(rot_z), math.sin(rot_z)
    rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
    ry_rx = [[sum(ry[i][k] * rx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return [[sum(rz[i][k] * ry_rx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _dot(u: tuple[float, float, float], v: tuple[float, float, float]) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _box_axes(body: SphereBody) -> list[tuple[float, float, float]]:
    """The box's local axes in world space (columns of its rotation)."""
    r = _rotation_matrix(body.rot_x, body.rot_y, body.angle)
    return [(r[0][k], r[1][k], r[2][k]) for k in range(3)]


def _extents(body: SphereBody) -> tuple[float, float, float]:
    """Collision half extents: the box's own, or the sphere radius in every axis."""
    return body.half if body.half != (0.0, 0.0, 0.0) else (body.radius, body.radius, body.radius)


def _face_contact_point(
    ref: SphereBody,
    ref_axes: list[tuple[float, float, float]],
    ref_half: tuple[float, float, float],
    normal: tuple[float, float, float],
    other: SphereBody,
) -> tuple[float, float, float]:
    """The other body's centre clamped onto the reference face (a stable contact point).

    A midpoint between centres drifts off the real overlap when one box is small
    and sits at an edge, which injects torque; clamping keeps the point under
    the overlap.
    """
    reach = sum(abs(_dot(normal, ref_axes[k])) * ref_half[k] for k in range(3))
    point = (ref.x + normal[0] * reach, ref.y + normal[1] * reach, ref.z + normal[2] * reach)
    for k, axis in enumerate(ref_axes):
        if abs(_dot(normal, axis)) > 1e-9:
            continue  # the face's own axis is not tangential
        offset = _dot((other.x - point[0], other.y - point[1], other.z - point[2]), axis)
        clamped = max(-ref_half[k], min(ref_half[k], offset))
        point = (point[0] + axis[0] * clamped, point[1] + axis[1] * clamped, point[2] + axis[2] * clamped)
    return point


def _obb_contact(i: int, a: SphereBody, j: int, b: SphereBody) -> Contact | None:
    """Separating-axis test for two oriented boxes, with the least-overlap contact.

    The axes are both boxes' face normals plus the nine edge cross products;
    the contact point is halfway between the two support points along the
    chosen normal (an approximation of the true manifold).
    """
    axes_a, axes_b = _box_axes(a), _box_axes(b)
    half_a, half_b = _extents(a), _extents(b)
    delta = (b.x - a.x, b.y - a.y, b.z - a.z)
    candidates = [*axes_a, *axes_b]
    candidates += [
        (
            ea[1] * eb[2] - ea[2] * eb[1],
            ea[2] * eb[0] - ea[0] * eb[2],
            ea[0] * eb[1] - ea[1] * eb[0],
        )
        for ea in axes_a
        for eb in axes_b
    ]
    best_overlap = math.inf
    best_axis = (1.0, 0.0, 0.0)
    for axis in candidates:
        length = math.sqrt(_dot(axis, axis))
        if length < 1e-9:
            continue  # parallel edges: the cross product carries no axis
        normal = (axis[0] / length, axis[1] / length, axis[2] / length)
        reach_a = sum(abs(_dot(normal, axes_a[k])) * half_a[k] for k in range(3))
        reach_b = sum(abs(_dot(normal, axes_b[k])) * half_b[k] for k in range(3))
        overlap = reach_a + reach_b - abs(_dot(normal, delta))
        if overlap <= 0.0:
            return None  # separating axis found
        if overlap < best_overlap:
            best_overlap, best_axis = overlap, normal
    if _dot(best_axis, delta) < 0.0:
        best_axis = (-best_axis[0], -best_axis[1], -best_axis[2])
    opposite = (-best_axis[0], -best_axis[1], -best_axis[2])
    if max(abs(_dot(best_axis, axis)) for axis in axes_a) > 0.999:
        point = _face_contact_point(a, axes_a, half_a, best_axis, b)
    else:
        # A face of b - or, for an edge-edge axis, b's face rectangle, whose
        # boundary lies next to the true closest points.
        point = _face_contact_point(b, axes_b, half_b, opposite, a)
    return Contact(i, j, best_axis[0], best_axis[1], best_axis[2], best_overlap, point)


def _detect(i: int, a: SphereBody, j: int, b: SphereBody) -> Contact | None:
    """Overlap of one pair: exact spheres when both are spheres, else AABBs."""
    if a.half == (0.0, 0.0, 0.0) and b.half == (0.0, 0.0, 0.0):
        dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
        dist_sq = dx * dx + dy * dy + dz * dz
        min_dist = a.radius + b.radius
        if dist_sq == 0.0 or dist_sq >= min_dist * min_dist:
            return None
        dist = math.sqrt(dist_sq)
        return Contact(i, j, dx / dist, dy / dist, dz / dist, min_dist - dist)
    return _obb_contact(i, a, j, b)


def _solve_position(a: SphereBody, b: SphereBody, contact: Contact) -> None:
    """Push a pair apart along its normal, mass-weighted (sensors are not moved)."""
    if a.sensor or b.sensor:
        return
    total_mass = a.mass + b.mass
    a.x -= contact.nx * contact.overlap * (b.mass / total_mass)
    a.y -= contact.ny * contact.overlap * (b.mass / total_mass)
    a.z -= contact.nz * contact.overlap * (b.mass / total_mass)
    b.x += contact.nx * contact.overlap * (a.mass / total_mass)
    b.y += contact.ny * contact.overlap * (a.mass / total_mass)
    b.z += contact.nz * contact.overlap * (a.mass / total_mass)


def _apply_normal(a: SphereBody, b: SphereBody, contact: Contact, impulse: float) -> None:
    """Apply a normal impulse to both bodies' velocities (and spin at the contact)."""
    nx, ny, nz = contact.nx, contact.ny, contact.nz
    a.vx -= impulse * nx / a.mass
    a.vy -= impulse * ny / a.mass
    a.vz -= impulse * nz / a.mass
    b.vx += impulse * nx / b.mass
    b.vy += impulse * ny / b.mass
    b.vz += impulse * nz / b.mass
    if contact.point is not None:
        cx, cy, cz = contact.point
        _apply_torque(a, (cx - a.x, cy - a.y, cz - a.z), (-impulse * nx, -impulse * ny, -impulse * nz))
        _apply_torque(b, (cx - b.x, cy - b.y, cz - b.z), (impulse * nx, impulse * ny, impulse * nz))


def _solve_velocity(a: SphereBody, b: SphereBody, contact: Contact) -> None:
    """One constraint pass: accumulated normal impulse (clamped >= 0) plus friction.

    The restitution target is the approach speed captured at detection, so
    repeated passes converge instead of bouncing harder. The full linear
    impulse is applied (energy is not exactly conserved) and friction uses the
    lower of the two bodies' coefficients.
    """
    if a.sensor or b.sensor:
        return  # sensors only report; nothing is moved or exchanged
    nx, ny, nz = contact.nx, contact.ny, contact.nz
    inv_mass = 1.0 / a.mass + 1.0 / b.mass
    normal_speed = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny + (b.vz - a.vz) * nz
    # Drive the normal speed to the restitution target, never pulling bodies together.
    target = min(a.restitution, b.restitution) * contact.approach
    updated = max(0.0, contact.normal_impulse - (normal_speed - target) / inv_mass)
    impulse = updated - contact.normal_impulse
    contact.normal_impulse = updated
    if impulse != 0.0:
        _apply_normal(a, b, contact, impulse)
    friction = min(a.friction, b.friction)
    if friction > 0.0 and contact.normal_impulse > 0.0:
        rvx, rvy, rvz = b.vx - a.vx, b.vy - a.vy, b.vz - a.vz
        vn = rvx * nx + rvy * ny + rvz * nz
        tx, ty, tz = rvx - vn * nx, rvy - vn * ny, rvz - vn * nz
        tangent_speed = math.sqrt(tx * tx + ty * ty + tz * tz)
        if tangent_speed > 1e-9:
            tx, ty, tz = tx / tangent_speed, ty / tangent_speed, tz / tangent_speed
            # Coulomb cap: the accumulated tangential impulse stays within mu * normal.
            cap = friction * contact.normal_impulse
            updated_t = max(-cap, min(cap, contact.tangent_impulse - tangent_speed / inv_mass))
            jt = updated_t - contact.tangent_impulse
            contact.tangent_impulse = updated_t
            a.vx -= jt * tx / a.mass
            a.vy -= jt * ty / a.mass
            a.vz -= jt * tz / a.mass
            b.vx += jt * tx / b.mass
            b.vy += jt * ty / b.mass
            b.vz += jt * tz / b.mass


def simulate(
    bodies: list[SphereBody],
    t: float,
    *,
    dt: float = 1 / 120,
    gravity: float = 9.8,
    max_steps: int | None = 1200,
    solver_iterations: int = 4,
    warm_start: bool = True,
) -> SimulationResult:
    """Advance spheres to time ``t`` with fixed steps: gravity, floor and pairwise impulses.

    Deterministic for a given ``dt`` and step cap, so a frame renders
    identically every time; ``max_steps=None`` removes the cap (cost grows
    with ``t``). Each body's ``floor_y`` is the plane its
    centre rests on (y grows downward). A body with ``spring_to`` is pulled
    toward that body (a one-way joint: the anchor is not affected). Contacts
    are solved with ``solver_iterations`` sequential-impulse passes (more
    passes settle stacks better) and, with ``warm_start``, the previous
    step's normal impulses seed the next one. Impacts are reported as
    :class:`SphereImpact` events.
    """
    impacts: list[SphereImpact] = []
    cached_impulses: dict[tuple[int, int], tuple[tuple[float, float, float], float]] = {}
    current = [replace(body) for body in bodies]
    steps = max(0, round(t / dt)) if max_steps is None else min(max_steps, max(0, round(t / dt)))
    for _ in range(steps):
        for body in current:
            if body.spring_to is not None:
                anchor = current[body.spring_to]
                dx, dy, dz = anchor.x - body.x, anchor.y - body.y, anchor.z - body.z
                dist = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-9
                pull = body.spring_k * (dist - body.spring_rest)
                body.vx += pull * dx / dist * dt
                body.vy += pull * dy / dist * dt
                body.vz += pull * dz / dist * dt
            if body.damping > 0.0:
                keep = max(0.0, 1.0 - body.damping * dt)
                body.vx *= keep
                body.vy *= keep
                body.vz *= keep
            body.vy += gravity * dt
            body.x += body.vx * dt
            body.y += body.vy * dt
            body.z += body.vz * dt
            if body.floor_y is not None and body.y > body.floor_y:
                body.y = body.floor_y
                if body.vy > 0:
                    body.vy = -body.vy * body.restitution
                # Floor friction turns horizontal motion into spin (rolling):
                # a Coulomb-capped impulse per step on the horizontal speed.
                speed = math.hypot(body.vx, body.vz)
                if body.friction > 0.0 and speed > 0.0:
                    grip = min(speed, body.friction * gravity * dt)
                    body.vx -= body.vx / speed * grip
                    body.vz -= body.vz / speed * grip
                    body.spin += grip / max(body.radius, 1e-6)
            body.angle += body.spin * dt
            body.rot_x += body.wx * dt
            body.rot_y += body.wy * dt
        contacts = [
            contact
            for i, a in enumerate(current)
            for j, b in enumerate(current[i + 1 :], start=i + 1)
            if (contact := _detect(i, a, j, b)) is not None
        ]
        for contact in contacts:
            a, b = current[contact.a], current[contact.b]
            closing = (b.vx - a.vx) * contact.nx + (b.vy - a.vy) * contact.ny + (b.vz - a.vz) * contact.nz
            contact.approach = max(0.0, -closing)
            _solve_position(a, b, contact)
            cached = cached_impulses.get((contact.a, contact.b))
            if warm_start and cached is not None:
                (pnx, pny, pnz), cached_impulse = cached
                # Reuse the impulse only while the normal keeps its direction:
                # a pair that swapped sides must not receive a stale push.
                if pnx * contact.nx + pny * contact.ny + pnz * contact.nz > 0.5:
                    contact.normal_impulse = cached_impulse
                    _apply_normal(a, b, contact, cached_impulse)
        for _ in range(max(1, solver_iterations)):
            for contact in contacts:
                _solve_velocity(current[contact.a], current[contact.b], contact)
        for contact in contacts:
            normal = (contact.nx, contact.ny, contact.nz)
            cached_impulses[(contact.a, contact.b)] = (normal, contact.normal_impulse)
        # Report one impact per pair per step, after the passes have settled.
        for contact in contacts:
            a, b = current[contact.a], current[contact.b]
            if contact.approach > 0.0 and (contact.normal_impulse > 0.0 or a.sensor or b.sensor):
                impacts.append(SphereImpact(a=contact.a, b=contact.b, speed=round(contact.approach, 6)))
    return SimulationResult(bodies=current, impacts=impacts)


def simulate_spheres(
    bodies: list[SphereBody],
    t: float,
    *,
    dt: float = 1 / 120,
    gravity: float = 9.8,
    max_steps: int | None = 1200,
    solver_iterations: int = 4,
    warm_start: bool = True,
) -> list[SphereBody]:
    """The final body states of :func:`simulate` (impacts discarded)."""
    return simulate(
        bodies,
        t,
        dt=dt,
        gravity=gravity,
        max_steps=max_steps,
        solver_iterations=solver_iterations,
        warm_start=warm_start,
    ).bodies
