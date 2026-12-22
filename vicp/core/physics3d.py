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


def _separate_and_impulse(
    a: SphereBody,
    b: SphereBody,
    nx: float,
    ny: float,
    nz: float,
    overlap: float,
    contact: tuple[float, float, float] | None = None,
) -> float | None:
    """Push overlapping bodies apart along the normal and exchange an impulse.

    Returns the closing speed when an impulse was applied, else None. A sensor
    detects the overlap without being moved or exchanging an impulse. With a
    contact point the impulse also spins the bodies (a simplified angular
    response: the full linear impulse is applied, so energy is not exactly
    conserved).
    """
    normal_speed = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny + (b.vz - a.vz) * nz
    if a.sensor or b.sensor:
        return max(0.0, -normal_speed)
    total_mass = a.mass + b.mass
    a.x -= nx * overlap * (b.mass / total_mass)
    a.y -= ny * overlap * (b.mass / total_mass)
    a.z -= nz * overlap * (b.mass / total_mass)
    b.x += nx * overlap * (a.mass / total_mass)
    b.y += ny * overlap * (a.mass / total_mass)
    b.z += nz * overlap * (a.mass / total_mass)
    if normal_speed >= 0.0:
        return None  # already separating
    impulse = -(1.0 + min(a.restitution, b.restitution)) * normal_speed / (1.0 / a.mass + 1.0 / b.mass)
    a.vx -= impulse * nx / a.mass
    a.vy -= impulse * ny / a.mass
    a.vz -= impulse * nz / a.mass
    b.vx += impulse * nx / b.mass
    b.vy += impulse * ny / b.mass
    b.vz += impulse * nz / b.mass
    if contact is not None:
        cx, cy, cz = contact
        _apply_torque(a, (cx - a.x, cy - a.y, cz - a.z), (-impulse * nx, -impulse * ny, -impulse * nz))
        _apply_torque(b, (cx - b.x, cy - b.y, cz - b.z), (impulse * nx, impulse * ny, impulse * nz))
    return -normal_speed


def _apply_torque(body: SphereBody, r: tuple[float, float, float], j: tuple[float, float, float]) -> None:
    """Add the angular velocity an impulse ``j`` at offset ``r`` gives (diagonal inertia)."""
    ix, iy, iz = _inertia(body)
    body.wx += (r[1] * j[2] - r[2] * j[1]) / ix
    body.wy += (r[2] * j[0] - r[0] * j[2]) / iy
    body.spin += (r[0] * j[1] - r[1] * j[0]) / iz


def _half_extents(body: SphereBody) -> tuple[float, float, float]:
    """Axis-aligned half extents: the box's own, or the sphere radius in every axis."""
    return body.half if body.half != (0.0, 0.0, 0.0) else (body.radius, body.radius, body.radius)


def _resolve_pair(a: SphereBody, b: SphereBody) -> float | None:
    """Resolve one overlapping pair: exact spheres when both are spheres, else AABBs."""
    if a.half == (0.0, 0.0, 0.0) and b.half == (0.0, 0.0, 0.0):
        dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
        dist_sq = dx * dx + dy * dy + dz * dz
        min_dist = a.radius + b.radius
        if dist_sq == 0.0 or dist_sq >= min_dist * min_dist:
            return None
        dist = math.sqrt(dist_sq)
        return _separate_and_impulse(a, b, dx / dist, dy / dist, dz / dist, min_dist - dist)
    ax, ay, az = _half_extents(a)
    bx, by, bz = _half_extents(b)
    dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
    ox, oy, oz = ax + bx - abs(dx), ay + by - abs(dy), az + bz - abs(dz)
    if ox <= 0.0 or oy <= 0.0 or oz <= 0.0:
        return None  # no overlap on some axis: separated AABBs
    if ox <= oy and ox <= oz:
        contact = (a.x + (ax if dx >= 0 else -ax), max(a.y - ay, min(b.y, a.y + ay)), max(a.z - az, min(b.z, a.z + az)))
        return _separate_and_impulse(a, b, math.copysign(1.0, dx) or 1.0, 0.0, 0.0, ox, contact)
    if oy <= oz:
        contact = (max(a.x - ax, min(b.x, a.x + ax)), a.y + (ay if dy >= 0 else -ay), max(a.z - az, min(b.z, a.z + az)))
        return _separate_and_impulse(a, b, 0.0, math.copysign(1.0, dy) or 1.0, 0.0, oy, contact)
    contact = (max(a.x - ax, min(b.x, a.x + ax)), max(a.y - ay, min(b.y, a.y + ay)), a.z + (az if dz >= 0 else -az))
    return _separate_and_impulse(a, b, 0.0, 0.0, math.copysign(1.0, dz) or 1.0, oz, contact)


def simulate(
    bodies: list[SphereBody],
    t: float,
    *,
    dt: float = 1 / 120,
    gravity: float = 9.8,
    max_steps: int = 1200,
) -> SimulationResult:
    """Advance spheres to time ``t`` with fixed steps: gravity, floor and pairwise impulses.

    Deterministic for a given ``dt`` (the step count is capped), so a frame
    renders identically every time. Each body's ``floor_y`` is the plane its
    centre rests on (y grows downward). A body with ``spring_to`` is pulled
    toward that body (a one-way joint: the anchor is not affected). Impacts are
    reported as :class:`SphereImpact` events.
    """
    impacts: list[SphereImpact] = []
    current = [replace(body) for body in bodies]
    steps = min(max_steps, max(0, round(t / dt)))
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
        for i, a in enumerate(current):
            for j, b in enumerate(current[i + 1 :], start=i + 1):
                impact_speed = _resolve_pair(a, b)
                if impact_speed is not None:
                    impacts.append(SphereImpact(a=i, b=j, speed=round(impact_speed, 6)))
    return SimulationResult(bodies=current, impacts=impacts)


def simulate_spheres(
    bodies: list[SphereBody],
    t: float,
    *,
    dt: float = 1 / 120,
    gravity: float = 9.8,
    max_steps: int = 1200,
) -> list[SphereBody]:
    """The final body states of :func:`simulate` (impacts discarded)."""
    return simulate(bodies, t, dt=dt, gravity=gravity, max_steps=max_steps).bodies
