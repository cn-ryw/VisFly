"""Unilateral contact for four virtual feet on the archived garage surfaces."""
import numpy as np
from numba import njit


FEET = np.array([(x, y, -0.10) for x in (-0.07, 0.07) for y in (-0.06, 0.06)])
FRICTION = 0.6
CONTACT_EPSILON = 0.001
IMPACT_LIMIT = 0.3
SETTLE_SPEED = 0.1
SETTLE_RATE = 0.2
SETTLE_COSINE = np.cos(np.deg2rad(10))
SETTLE_SECONDS = 0.5
OUTSIDE_PAD, HARD_IMPACT, BODY_STRIKE = 1, 2, 3
OBSTACLE, OUT_OF_BOUNDS = 4, 5
FAILURES = {
    OUTSIDE_PAD: "outside_pad", HARD_IMPACT: "hard_impact", BODY_STRIKE: "body_strike",
    OBSTACLE: "obstacle", OUT_OF_BOUNDS: "out_of_bounds",
}


@njit
def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


@njit
def inside_pad(point, bounds):
    return bounds[0] <= point[0] <= bounds[1] and bounds[2] <= point[1] <= bounds[3]


@njit
def solve_contact(position, rotation, velocity, omega, inverse_mass, inverse_inertia,
                  bounds, heights, previous_support):
    """Return contact flags, pre-impulse impact speed, and total normal impulse.

    Position, world velocity, and world angular velocity are updated in place.
    The response uses zero restitution and Coulomb friction. Support is also
    recognized within the tolerance while a previously touching foot unloads.
    """
    arms = FEET @ rotation.T
    footprint = position + arms
    on_pad = np.zeros(4, np.bool_)
    support = np.zeros(4, np.bool_)
    depth = np.empty(4)
    impact_speed = 0.0
    failure = 0
    for i in range(4):
        on_pad[i] = inside_pad(footprint[i], bounds)
        height = heights[1] if on_pad[i] else heights[0]
        depth[i] = height - footprint[i, 2]
        foot_velocity = velocity + cross(omega, arms[i])
        support[i] = depth[i] >= 0 or (
            previous_support[i] and depth[i] >= -CONTACT_EPSILON and foot_velocity[2] <= 0.02
        )
        if support[i] and not on_pad[i]:
            failure = OUTSIDE_PAD
        if support[i] and not previous_support[i]:
            impact_speed = max(impact_speed, np.linalg.norm(foot_velocity))
    if failure == 0 and impact_speed > IMPACT_LIMIT:
        failure = HARD_IMPACT
    if position[2] < heights[0] + 0.05 or (support.any() and rotation[2, 2] <= 0.5):
        failure = BODY_STRIKE

    if not support.any():
        return support, on_pad, impact_speed, failure, 0.

    # Impulse-to-contact-velocity Jacobian for each supported point.
    basis = np.eye(3)
    inverse_effective_mass = np.empty((4, 3, 3))
    for i in range(4):
        for axis in range(3):
            direction = basis[axis]
            inverse_effective_mass[i, :, axis] = (
                direction * inverse_mass + cross(inverse_inertia @ cross(arms[i], direction), arms[i])
            )

    accumulated = np.zeros((4, 3))
    for _ in range(8):
        for i in range(4):
            if not support[i]:
                continue
            matrix = inverse_effective_mass[i]
            foot_velocity = velocity + cross(omega, arms[i])
            normal = max(0., accumulated[i, 2] - foot_velocity[2] / matrix[2, 2])
            impulse = np.array([0., 0., normal - accumulated[i, 2]])
            velocity += inverse_mass * impulse
            omega += inverse_inertia @ cross(arms[i], impulse)
            accumulated[i, 2] = normal

            # The two tangential components share the same friction cone.
            foot_velocity = velocity + cross(omega, arms[i])
            determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
            tangent_x = accumulated[i, 0] - (matrix[1, 1] * foot_velocity[0] - matrix[0, 1] * foot_velocity[1]) / determinant
            tangent_y = accumulated[i, 1] - (matrix[0, 0] * foot_velocity[1] - matrix[1, 0] * foot_velocity[0]) / determinant
            magnitude = np.sqrt(tangent_x ** 2 + tangent_y ** 2)
            if magnitude > FRICTION * normal:
                scale = FRICTION * normal / magnitude
                tangent_x *= scale
                tangent_y *= scale
            impulse = np.array([tangent_x - accumulated[i, 0], tangent_y - accumulated[i, 1], 0.])
            velocity += inverse_mass * impulse
            omega += inverse_inertia @ cross(arms[i], impulse)
            accumulated[i, 0] = tangent_x
            accumulated[i, 1] = tangent_y

    lift = max(0., depth.max())
    position[2] += lift
    # Feet lifted clear by the position projection no longer count as support.
    support &= (depth - lift >= -CONTACT_EPSILON)
    return support, on_pad, impact_speed, failure, accumulated[:, 2].sum()
