"""Fixed-size encoding of a scene as the input of the learned models.

Layout of the vector, for a robot with ``dof`` joints::

    q_start (dof) | q_goal (dof) | slot 0 | slot 1 | slot 2

Every slot holds one obstacle: position relative to the robot base (3), size
(3), sin and cos of the yaw (2) and a presence flag (1). Obstacles are sorted
by their horizontal distance from the base; unused slots are all zeros.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from movefree.config import MAX_OBSTACLES
from movefree.scenes.scene import Obstacle, Scene

SLOT_SIZE = 9
"""Values per obstacle slot: position (3), size (3), sin and cos of yaw (2), flag (1)."""


def wrap_angle(angle: float) -> float:
    """Wraps an angle into ``(-pi, pi]``."""
    wrapped = math.fmod(angle, 2.0 * math.pi)
    if wrapped > math.pi:
        return wrapped - 2.0 * math.pi
    if wrapped <= -math.pi:
        return wrapped + 2.0 * math.pi
    return wrapped


def horizontal_distance(obstacle: Obstacle, base_position: Sequence[float]) -> float:
    """Horizontal distance of an obstacle center from the robot base [m]."""
    return math.hypot(
        obstacle.position[0] - base_position[0], obstacle.position[1] - base_position[1]
    )


def canonical_yaw(obstacle: Obstacle, base_position: Sequence[float]) -> float:
    """Picks one of the two equivalent yaw angles of a box.

    A box turned by pi about the vertical axis occupies the same space. The
    canonical yaw is the one whose thickness axis points away from the robot
    base, so equal scenes always get equal encodings.

    Args:
        obstacle: The obstacle.
        base_position: Origin of the robot base in the world frame [m].

    Returns:
        The canonical yaw in ``(-pi, pi]`` [rad]. If the obstacle is centered
        on the base axis, the yaw is taken from ``(-pi/2, pi/2]``.
    """
    offset_x = obstacle.position[0] - base_position[0]
    offset_y = obstacle.position[1] - base_position[1]
    azimuth = math.atan2(offset_y, offset_x) if (offset_x or offset_y) else 0.0
    relative = wrap_angle(obstacle.yaw - azimuth)
    if relative > math.pi / 2.0 or relative <= -math.pi / 2.0:
        return wrap_angle(obstacle.yaw + math.pi)
    return wrap_angle(obstacle.yaw)


def sort_obstacles(
    obstacles: Sequence[Obstacle], base_position: Sequence[float]
) -> tuple[Obstacle, ...]:
    """Sorts obstacles by horizontal distance from the robot base.

    Ties are broken by position, size and yaw, so the order never depends on
    the order of the input.

    Args:
        obstacles: Obstacles in any order.
        base_position: Origin of the robot base in the world frame [m].

    Returns:
        The obstacles, nearest first.
    """
    return tuple(
        sorted(
            obstacles,
            key=lambda obstacle: (
                horizontal_distance(obstacle, base_position),
                obstacle.position,
                obstacle.size,
                obstacle.yaw,
            ),
        )
    )


def encoding_size(dof: int) -> int:
    """Length of the encoding of a scene for a robot with ``dof`` joints."""
    return 2 * dof + MAX_OBSTACLES * SLOT_SIZE


def encode_scene(scene: Scene, base_position: Sequence[float]) -> np.ndarray:
    """Encodes a scene as a fixed-size vector.

    Args:
        scene: The scene.
        base_position: Origin of the robot base in the world frame [m].

    Returns:
        A float array of shape ``(encoding_size(dof),)``.
    """
    dof = len(scene.q_start)
    encoding = np.zeros(encoding_size(dof))
    encoding[:dof] = scene.q_start
    encoding[dof : 2 * dof] = scene.q_goal
    for index, obstacle in enumerate(sort_obstacles(scene.obstacles, base_position)):
        yaw = canonical_yaw(obstacle, base_position)
        start = 2 * dof + index * SLOT_SIZE
        encoding[start : start + SLOT_SIZE] = (
            obstacle.position[0] - base_position[0],
            obstacle.position[1] - base_position[1],
            obstacle.position[2] - base_position[2],
            *obstacle.size,
            math.sin(yaw),
            math.cos(yaw),
            1.0,
        )
    return encoding
