"""Homotopy labels of a path: how the tool passes every obstacle.

Operational definition (docs/PROJECT.md): seen from above, the path of the tool
center point passes an obstacle on the **left** or on the **right**, relative
to the direction of the motion, or it goes **over** the obstacle. The homotopy
class of a path is the tuple of these labels over all obstacles of the scene.

* **over**: the horizontal projection of the tool path crosses the footprint
  of the obstacle. Obstacles stand on the floor, so the tool is above the
  obstacle there.
* **left** and **right**: otherwise the tool path winds around the vertical
  axis through the obstacle center. Walking along the path, an obstacle that
  stays on the right is passed on the left, and the direction from the
  obstacle to the tool turns clockwise; the sign of the total turn decides.

The total turn of two paths with the same ends differs by full turns, so the
sign separates paths that pass on different sides also for an obstacle that
does not lie between start and goal.

Units: lengths in meters.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence

import mujoco
import numpy as np

from movefree.collision import segments_cross_boxes
from movefree.robots import RobotModel
from movefree.scenes import Obstacle

# Tool positions are an array of at least two points with at least x and y.
_POSITIONS_NDIM = 2
_MIN_POSITIONS = 2
_HORIZONTAL = 2


class Passage(enum.Enum):
    """How a tool path passes one obstacle."""

    LEFT = "left"
    RIGHT = "right"
    OVER = "over"


def tool_path(model: mujoco.MjModel, robot: RobotModel, configurations: np.ndarray) -> np.ndarray:
    """Computes the tool center point of every configuration of a path.

    Args:
        model: Model of the scene.
        robot: Binding of the robot to this model.
        configurations: Configurations of shape ``(n, dof)`` [rad]. For
            homotopy labels they must be dense, as the collision checker
            samples a path.

    Returns:
        Tool positions in the world frame, shape ``(n, 3)`` [m].
    """
    data = mujoco.MjData(model)
    positions = np.empty((len(configurations), 3))
    for index, q in enumerate(configurations):
        robot.set_configuration(data, robot.as_configuration(q))
        mujoco.mj_kinematics(model, data)
        positions[index] = data.site_xpos[robot.end_effector_site_id]
    return positions


def classify_passage(tool_positions: np.ndarray, obstacle: Obstacle) -> Passage:
    """Labels how a tool path passes one obstacle.

    Args:
        tool_positions: Tool positions along the path in the world frame, shape
            ``(n, 3)`` or ``(n, 2)`` with ``n >= 2`` [m]; only the horizontal
            coordinates are used. Neighbours are joined by straight lines.
        obstacle: The obstacle, standing on the floor.

    Returns:
        The label of the passage. A path that does not turn around the
        obstacle at all is labelled ``RIGHT``.

    Raises:
        ValueError: If the positions have the wrong shape or a value that is
            not finite.
    """
    positions = np.asarray(tool_positions, dtype=float)
    if (
        positions.ndim != _POSITIONS_NDIM
        or positions.shape[1] < _HORIZONTAL
        or len(positions) < _MIN_POSITIONS
    ):
        raise ValueError(
            f"expected at least two tool positions of shape (n, 3), got {positions.shape}"
        )
    if not np.all(np.isfinite(positions[:, :_HORIZONTAL])):
        raise ValueError("tool positions must be finite")
    offset = positions[:, :_HORIZONTAL] - np.asarray(obstacle.position[:_HORIZONTAL])

    # Footprint test in the frame of the box, in which it is an axis-aligned rectangle.
    cos_yaw, sin_yaw = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
    in_box_frame = np.zeros((len(offset), 3))
    in_box_frame[:, 0] = cos_yaw * offset[:, 0] + sin_yaw * offset[:, 1]
    in_box_frame[:, 1] = -sin_yaw * offset[:, 0] + cos_yaw * offset[:, 1]
    half_extents = np.empty((len(offset) - 1, 3))
    # The height does not matter: all points lie in the plane z = 0 of the box frame.
    half_extents[:] = (obstacle.size[0] / 2.0, obstacle.size[1] / 2.0, 0.0)
    if segments_cross_boxes(in_box_frame[:-1], in_box_frame[1:], half_extents).any():
        return Passage.OVER

    # The path stays outside the footprint, so the direction from the obstacle center to
    # the tool is defined everywhere and turns by less than half a turn per segment.
    direction = np.arctan2(offset[:, 1], offset[:, 0])
    turns = np.diff(direction)
    turns = (turns + math.pi) % (2.0 * math.pi) - math.pi
    return Passage.LEFT if float(turns.sum()) < 0.0 else Passage.RIGHT


def homotopy_class(
    tool_positions: np.ndarray, obstacles: Sequence[Obstacle]
) -> tuple[Passage, ...]:
    """Labels a tool path against every obstacle of a scene.

    Args:
        tool_positions: Tool positions along the path, see ``classify_passage``.
        obstacles: Obstacles of the scene.

    Returns:
        One label per obstacle, in the order of ``obstacles``.
    """
    return tuple(classify_passage(tool_positions, obstacle) for obstacle in obstacles)
