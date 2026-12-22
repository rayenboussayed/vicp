"""Unit tests for the closed-form bouncing-body motion."""

from __future__ import annotations

import pytest

from vicp.core.physics3d import bounce_height


def test_free_fall_reaches_the_floor_at_the_impact_time() -> None:
    gravity = 9.8
    height, velocity = bounce_height(1.0, 0.0, gravity, 0.5, (2.0 / gravity) ** 0.5)
    assert height == pytest.approx(0.0, abs=1e-6)
    assert velocity < 0.0


def test_rebound_reaches_a_quarter_of_the_height() -> None:
    gravity = 10.0
    impact_s = (2.0 / gravity) ** 0.5  # fall from height 1
    rebound_speed = gravity * impact_s * 0.5  # half the impact speed
    apex = bounce_height(1.0, 0.0, gravity, 0.5, impact_s + rebound_speed / gravity)
    assert apex[0] == pytest.approx(0.25, abs=1e-6)  # energy loss: a quarter of the height
    assert apex[1] == pytest.approx(0.0, abs=1e-6)


def test_launched_from_the_floor() -> None:
    height, velocity = bounce_height(0.0, 3.0, 10.0, 0.5, 0.1)
    assert height == pytest.approx(0.25)
    assert velocity == pytest.approx(2.0)


def test_edge_cases() -> None:
    assert bounce_height(1.0, 2.0, 9.8, 0.5, -1.0) == (1.0, 2.0)  # before the start: initial state
    assert bounce_height(1.0, 2.0, 0.0, 0.5, 0.5) == (2.0, 2.0)  # no gravity: straight line
    assert bounce_height(0.0, 0.0, 9.8, 0.5, 5.0) == (0.0, 0.0)  # already at rest
    assert bounce_height(1.0, 0.0, 9.8, 0.0, 10.0) == (0.0, 0.0)  # no restitution: rests after impact


def test_long_horizon_settles_at_the_floor() -> None:
    height, velocity = bounce_height(2.0, 1.0, 9.8, 0.6, 100.0)
    assert height == 0.0 and velocity == 0.0


def test_simulate_spheres_head_on_exchange() -> None:
    from vicp.core.physics3d import SphereBody, simulate_spheres

    a = SphereBody(x=-0.3, vx=1.0, radius=0.2, restitution=1.0)
    b = SphereBody(x=0.3, vx=-1.0, radius=0.2, restitution=1.0)
    out = simulate_spheres([a, b], 0.8, gravity=0.0)
    # Equal masses, elastic: the velocities swap.
    assert out[0].vx == pytest.approx(-1.0)
    assert out[1].vx == pytest.approx(1.0)
    assert out[0].x < out[1].x


def test_simulate_spheres_floor_and_step_cap() -> None:
    from vicp.core.physics3d import SphereBody, simulate_spheres

    body = SphereBody(y=-2.0, radius=0.2, floor_y=0.0)
    assert simulate_spheres([body], 10.0)[0].y == 0.0
    # The step cap keeps very long times deterministic.
    assert simulate_spheres([body], 1e9) == simulate_spheres([body], 1e9)


def test_simulate_spheres_pair_edge_cases() -> None:
    from vicp.core.physics3d import SphereBody, simulate_spheres

    coincident = simulate_spheres([SphereBody(), SphereBody()], 0.1)
    assert coincident[0].x == 0.0 and coincident[1].x == 0.0
    # Overlapping but already separating: positions separate, velocities do not swap.
    apart = simulate_spheres([SphereBody(x=0.0, vx=-1.0), SphereBody(x=0.1, vx=1.0)], 1 / 120)
    assert apart[0].vx == pytest.approx(-1.0) and apart[1].vx == pytest.approx(1.0)


def test_simulate_spheres_floor_clamp_without_downward_speed() -> None:
    from vicp.core.physics3d import SphereBody, simulate_spheres

    # Starts below the floor moving up: clamped to the floor, no bounce applied.
    body = SphereBody(y=1.0, vy=-1.0, floor_y=0.0, restitution=0.5)
    out = simulate_spheres([body], 1 / 120)[0]
    assert out.y == 0.0
    assert out.vy == pytest.approx(-1.0 + 9.8 / 120)


def test_simulate_spheres_spring_pulls_toward_anchor() -> None:
    from vicp.core.physics3d import SphereBody, simulate_spheres

    anchor = SphereBody(x=0.0)
    pulled = SphereBody(x=1.0, spring_to=0, spring_k=10.0, spring_rest=0.5)
    out = simulate_spheres([anchor, pulled], 0.5, gravity=0.0)
    assert out[1].x < 1.0  # pulled toward the rest length
    assert out[0].x == 0.0  # a one-way joint: the anchor is not affected


def test_simulate_spheres_damping_slows_motion() -> None:
    from vicp.core.physics3d import SphereBody, simulate_spheres

    free = simulate_spheres([SphereBody(vx=2.0)], 0.5, gravity=0.0)[0]
    damped = simulate_spheres([SphereBody(vx=2.0, damping=3.0)], 0.5, gravity=0.0)[0]
    assert free.x == pytest.approx(1.0)
    assert 0.0 < damped.x < free.x


def test_simulate_reports_impacts() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [
            SphereBody(x=-0.3, vx=1.0, radius=0.2, restitution=1.0),
            SphereBody(x=0.3, vx=-1.0, radius=0.2, restitution=1.0),
        ],
        0.8,
        gravity=0.0,
    )
    assert result.impacts
    assert (result.impacts[0].a, result.impacts[0].b) == (0, 1)
    assert result.impacts[0].speed > 0
    assert simulate([SphereBody()], 0.1).impacts == []


def test_simulate_spheres_sensor_detects_without_response() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [SphereBody(x=0.0, radius=0.2, sensor=True), SphereBody(x=0.3, vx=-1.0, radius=0.2)],
        0.2,
        gravity=0.0,
    )
    assert result.impacts  # the overlap was reported
    assert result.bodies[1].vx == -1.0  # no impulse was applied


def test_resolve_pair_boxes_and_mixed_shapes() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    # Two overlapping boxes resolve along the least-penetration axis (x here).
    boxes = simulate(
        [
            SphereBody(x=0.0, half=(0.3, 0.2, 0.2)),
            SphereBody(x=0.5, vx=-1.0, half=(0.3, 0.2, 0.2)),
        ],
        1 / 120,
    )
    assert boxes.impacts and boxes.bodies[0].x < 0.0
    # A box and a sphere overlap through the mixed AABB path.
    mixed = simulate([SphereBody(radius=0.2), SphereBody(x=0.3, vx=-1.0, half=(0.2, 0.2, 0.2))], 1 / 120)
    assert mixed.impacts
    # Separated boxes on one axis never collide.
    apart = simulate([SphereBody(half=(0.2, 0.2, 0.2)), SphereBody(x=1.0, half=(0.2, 0.2, 0.2))], 0.1)
    assert apart.impacts == []


def test_resolve_pair_boxes_along_depth() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    out = simulate(
        [SphereBody(half=(0.3, 0.3, 0.2)), SphereBody(z=0.3, vz=-1.0, half=(0.3, 0.3, 0.2))],
        1 / 120,
    )
    assert out.impacts and out.bodies[0].z < 0.0


def test_simulate_spheres_floor_friction_spins() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    body = SphereBody(y=0.0, vx=2.0, floor_y=0.0, friction=0.1)
    out = simulate([body], 0.5).bodies[0]
    assert 0.0 < out.vx < 2.0  # friction slowed the slide
    assert out.spin > 0.0 and out.angle > 0.0  # ...and spun it
    free = simulate([SphereBody(y=0.0, vx=2.0, floor_y=0.0)], 0.5).bodies[0]
    assert free.vx == 2.0 and free.spin == 0.0  # frictionless keeps sliding


def test_box_impact_spins_off_centre() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [SphereBody(half=(0.3, 0.2, 0.2)), SphereBody(x=0.45, y=0.15, vx=-1.0, half=(0.3, 0.2, 0.2))],
        2 / 120,
    )
    # The contact sits above the box centre, so the impulse spins it.
    assert result.bodies[0].spin != 0.0
    assert result.bodies[0].angle != 0.0


def test_boxes_resolve_along_y() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [SphereBody(half=(0.2, 0.2, 0.2)), SphereBody(x=0.1, y=0.35, vy=-1.0, half=(0.2, 0.2, 0.2))],
        1 / 120,
    )
    assert result.impacts


def test_inertia_per_shape_and_axis() -> None:
    from vicp.core.physics3d import SphereBody, _inertia

    assert _inertia(SphereBody(radius=0.2, mass=2.0)) == pytest.approx((0.4 * 2.0 * 0.04,) * 3)
    ix, iy, iz = _inertia(SphereBody(half=(0.3, 0.2, 0.1), mass=3.0))
    assert ix == pytest.approx(3.0 * (0.04 + 0.01) / 3.0)
    assert iy == pytest.approx(3.0 * (0.09 + 0.01) / 3.0)
    assert iz == pytest.approx(3.0 * (0.09 + 0.04) / 3.0)


def test_box_impact_spins_around_y() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [SphereBody(half=(0.3, 0.2, 0.2)), SphereBody(x=0.45, z=0.15, vx=-1.0, half=(0.3, 0.2, 0.2))],
        2 / 120,
    )
    # A contact offset in depth turns the impulse into angular velocity about y.
    assert result.bodies[0].wy != 0.0 and result.bodies[0].rot_y != 0.0


def test_solver_iterations_settle_a_chain() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    bodies = [SphereBody(y=0.0, floor_y=0.0), SphereBody(y=0.25), SphereBody(y=0.5, vy=-1.0)]
    one = [body.y for body in simulate(bodies, 0.05, solver_iterations=1).bodies]
    many = [body.y for body in simulate(bodies, 0.05, solver_iterations=8).bodies]
    assert one != many  # iterative passes propagate the impulse through the chain
    assert many == [body.y for body in simulate(bodies, 0.05, solver_iterations=8).bodies]


def test_contact_friction_reduces_tangential_speed() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    def tangential(friction: float) -> float:
        result = simulate(
            [
                SphereBody(half=(0.3, 0.2, 0.2), friction=friction),
                SphereBody(x=0.5, vx=-1.0, vy=1.0, half=(0.3, 0.2, 0.2), friction=friction),
            ],
            1 / 120,
        )
        return float(result.bodies[1].vy)

    assert tangential(0.0) == pytest.approx(1.0 + 9.8 / 120)  # no friction: unchanged tangent
    assert 0.0 < tangential(0.5) < tangential(0.0)  # friction eats part of the tangent


def test_contact_friction_skips_pure_normal_approach() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [
            SphereBody(half=(0.3, 0.2, 0.2), friction=1.0),
            SphereBody(x=0.5, vx=-1.0, half=(0.3, 0.2, 0.2), friction=1.0),
        ],
        1 / 120,
    )
    # No tangential motion: the friction pass is skipped, the head-on impulse still lands.
    assert result.impacts and result.bodies[1].vy == pytest.approx(9.8 / 120)


def test_accumulated_impulse_respects_the_restitution_target() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [SphereBody(half=(0.3, 0.2, 0.2)), SphereBody(x=0.55, vx=-1.0, half=(0.3, 0.2, 0.2))],
        1 / 120,
        solver_iterations=16,
    )
    separation = result.bodies[1].vx - result.bodies[0].vx
    # min(restitution) = 0.5 and the approach was 1.0: the solver converges to exactly e * approach.
    assert separation == pytest.approx(0.5)


def test_warm_start_is_opt_in_and_deterministic() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    bodies = [
        SphereBody(y=0.8, floor_y=0.8, half=(0.3, 0.2, 0.2)),
        SphereBody(y=0.4, half=(0.3, 0.2, 0.2)),
        SphereBody(y=0.0, half=(0.3, 0.2, 0.2)),
    ]
    # The default is the plain solver (warm starting was not a measured win).
    assert simulate(bodies, 0.8, solver_iterations=1) == simulate(bodies, 0.8, solver_iterations=1, warm_start=False)
    warm = simulate(bodies, 0.8, solver_iterations=1, warm_start=True)
    assert warm == simulate(bodies, 0.8, solver_iterations=1, warm_start=True)


def test_step_cap_is_optional() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    body = SphereBody(vx=1.0)
    # Past the default cap (1200 steps = 10 s) motion would freeze silently...
    assert simulate([body], 15.0, gravity=0.0).bodies[0].x == pytest.approx(10.0)
    # ...so the render path asks for the uncapped run.
    assert simulate([body], 15.0, gravity=0.0, max_steps=None).bodies[0].x == pytest.approx(15.0)


def test_elastic_collision_preserves_the_approach_speed() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    result = simulate(
        [
            SphereBody(half=(0.3, 0.2, 0.2), restitution=1.0),
            SphereBody(x=0.55, vx=-1.0, half=(0.3, 0.2, 0.2), restitution=1.0),
        ],
        1 / 120,
        solver_iterations=16,
    )
    separation = result.bodies[1].vx - result.bodies[0].vx
    assert separation == pytest.approx(1.0)  # elastic: the relative speed is conserved


def test_warm_start_ignores_a_flipped_normal() -> None:
    from vicp.core.physics3d import SphereBody, simulate

    # A fast body crosses a sensor (no impulses), so the pair's normal flips
    # while overlapping: the cached direction check must see both signs.
    bodies = [SphereBody(radius=0.5, sensor=True), SphereBody(x=0.2, vx=-20.0, radius=0.5)]
    out = simulate(bodies, 0.05, gravity=0.0, warm_start=True).bodies
    assert out[1].vx == pytest.approx(-20.0) and out[1].x < 0.0  # crossed, never pushed


def test_obb_reach_follows_rotation() -> None:
    import math

    from vicp.core.physics3d import SphereBody, _obb_contacts

    tiny = SphereBody(y=0.30, half=(0.01, 0.01, 0.01))
    # A quarter-turned long box reaches 0.3 in y (its local x half)...
    assert _obb_contacts(0, SphereBody(half=(0.3, 0.1, 0.2), angle=math.pi / 2), 1, tiny)
    # ...while flat it only reaches 0.1.
    assert _obb_contacts(0, SphereBody(half=(0.3, 0.1, 0.2)), 1, tiny) == []


def test_rotated_box_collides_where_it_would_not_unrotated() -> None:
    import math

    from vicp.core.physics3d import SphereBody, simulate

    def impacts(angle: float) -> int:
        result = simulate(
            [
                SphereBody(half=(0.3, 0.1, 0.2), angle=angle),
                SphereBody(y=0.35, vy=-1.0, half=(0.3, 0.1, 0.2)),
            ],
            1 / 120,
        )
        return len(result.impacts)

    assert impacts(0.0) == 0  # y gap 0.35 > 0.1 + 0.1: no contact
    assert impacts(math.pi / 2) > 0  # turned upright, the box reaches 0.3 in y


def test_rotated_box_uses_true_obb_not_the_inflated_aabb() -> None:
    import math

    from vicp.core.physics3d import SphereBody, simulate

    def impacts(bx: float, by: float) -> int:
        result = simulate(
            [
                SphereBody(half=(0.4, 0.05, 0.2), angle=math.pi / 4),
                SphereBody(
                    x=bx,
                    y=by,
                    vx=-1.0 if bx > 0 else 1.0,
                    vy=-1.0 if by > 0 else 1.0,
                    half=(0.05, 0.05, 0.05),
                ),
            ],
            1 / 120,
        )
        return len(result.impacts)

    # Inside the quarter-turned slab's axis-aligned bound but off its body: no contact.
    assert impacts(0.30, -0.30) == 0
    # Along the slab's long diagonal it really touches...
    assert impacts(0.30, 0.30) == 1
    # ...but not beyond its reach.
    assert impacts(0.50, 0.50) == 0


def test_face_manifold_sits_under_the_overlap() -> None:
    from vicp.core.physics3d import SphereBody, _obb_contacts

    contacts = _obb_contacts(
        0,
        SphereBody(half=(0.5, 0.5, 0.5)),
        1,
        SphereBody(x=0.4, y=0.5, half=(0.05, 0.05, 0.05)),
    )
    # A four-point manifold over the small box's footprint (its incident face),
    # not halfway between the centres.
    assert len(contacts) == 4
    points = [contact.point for contact in contacts if contact.point is not None]
    assert all(abs(point[0] - 0.4) <= 0.05 for point in points)
    assert all(point[1] == pytest.approx(0.45) for point in points)  # the small box's facing side


def test_face_manifold_prefers_b_when_its_face_is_the_minimum() -> None:
    import math

    from vicp.core.physics3d import SphereBody, _obb_contacts

    contacts = _obb_contacts(
        0,
        SphereBody(half=(0.4, 0.15, 0.2), angle=math.pi / 6),
        1,
        SphereBody(x=-0.4, y=-0.1, half=(0.05, 0.05, 0.05)),
    )
    # b's face is the reference: every clipped point lies within its y span,
    # pushed behind the x face by the penetration.
    assert contacts
    points = [contact.point for contact in contacts if contact.point is not None]
    assert all(-0.15 - 1e-6 <= point[1] <= -0.05 + 1e-6 for point in points)
    assert all(point[0] <= -0.35 + 1e-6 for point in points)
