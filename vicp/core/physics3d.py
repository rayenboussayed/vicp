"""Closed-form bouncing-body motion for 3D scene nodes (the Python physics slice).

A body falls under gravity toward a floor, rebounds with an energy loss and
comes to rest; its height and velocity at any time are computed analytically
per bounce segment, so the result is pure and deterministic (no time-stepping
state to carry between frames).
"""

from __future__ import annotations

import math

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
