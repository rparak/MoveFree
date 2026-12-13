"""Homotopy labels of a path: how the tool passes every obstacle.

Operational definition (docs/decisions/0006-homotopy-classes-and-scene-encoding.md):
seen from above, the path of the tool
center point passes an obstacle on the **left** or on the **right**, relative
to the direction of the motion, or it goes **over** or **under** the obstacle.
The homotopy class of a path is the tuple of these labels over all obstacles
of the scene.

* **over** and **under**: the horizontal projection of the tool path crosses
  the footprint of the obstacle. Where it crosses for the first time, the tool
  is above the center of the box (over) or below it (under); a box that stands
  on the floor can only be passed over. A path whose start or goal lies above
  or below the box is over the footprint there without passing the box: that
  first or last stretch is left out, and the rest of the path is labelled.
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

# Tool positions are an array of at least two points in space; the first two coordinates
# are horizontal, and their count is the index of the height.
_POSITIONS_NDIM = 2
_MIN_POSITIONS = 2
_SPACE = 3
_HORIZONTAL = 2
_HEIGHT = 2


class Passage(enum.Enum):
    """How a tool path passes one obstacle."""

    LEFT = "left"
    RIGHT = "right"
    OVER = "over"
    UNDER = "under"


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
            ``(n, 3)`` with ``n >= 2`` [m]. Neighbours are joined by straight
            lines.
        obstacle: The obstacle.

    Returns:
        The label of the passage; it means something only for a path whose
        tool does not pass through the box. A path that crosses the footprint
        several times is labelled by its first crossing. A stretch at the
        start or at the end of the path that lies over the footprint does not
        count as a crossing. A path that does not turn around the obstacle at
        all, or that stays over the footprint, is labelled ``RIGHT``.

    Raises:
        ValueError: If the positions have the wrong shape or a value that is
            not finite.
    """
    positions = np.asarray(tool_positions, dtype=float)
    if (
        positions.ndim != _POSITIONS_NDIM
        or positions.shape[1] != _SPACE
        or len(positions) < _MIN_POSITIONS
    ):
        raise ValueError(
            f"expected at least two tool positions of shape (n, 3), got {positions.shape}"
        )
    if not np.all(np.isfinite(positions)):
        raise ValueError("tool positions must be finite")
    offset = positions[:, :_HORIZONTAL] - np.asarray(obstacle.position[:_HORIZONTAL])

    # Footprint test in the frame of the box, in which it is an axis-aligned rectangle.
    cos_yaw, sin_yaw = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
    in_box_frame = np.zeros((len(offset), 3))
    in_box_frame[:, 0] = cos_yaw * offset[:, 0] + sin_yaw * offset[:, 1]
    in_box_frame[:, 1] = -sin_yaw * offset[:, 0] + cos_yaw * offset[:, 1]
    # The height does not matter: all points lie in the plane z = 0 of the box frame.
    half_extent = np.array([obstacle.size[0] / 2.0, obstacle.size[1] / 2.0, 0.0])
    # A start or a goal above or below the box is over the footprint without passing it:
    # the stretch up to the first position outside, and from the last one outside, is left out.
    outside = np.flatnonzero(np.any(np.abs(in_box_frame) > half_extent, axis=1))
    if len(outside) == 0:
        return Passage.RIGHT
    first_outside, last_outside = int(outside[0]), int(outside[-1])
    in_box_frame = in_box_frame[first_outside : last_outside + 1]
    positions = positions[first_outside : last_outside + 1]
    offset = offset[first_outside : last_outside + 1]
    if len(positions) < _MIN_POSITIONS:
        return Passage.RIGHT
    half_extents = np.tile(half_extent, (len(positions) - 1, 1))
    crossings = segments_cross_boxes(in_box_frame[:-1], in_box_frame[1:], half_extents)
    if crossings.any():
        # A collision-free tool is not inside the box, so over its footprint it is either
        # above the box or below it; the middle of the first crossing segment tells which.
        first = int(np.argmax(crossings))
        height = (positions[first, _HEIGHT] + positions[first + 1, _HEIGHT]) / 2.0
        return Passage.OVER if height > obstacle.position[_HEIGHT] else Passage.UNDER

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
