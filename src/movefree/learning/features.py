"""Values derived from a scene encoding: the tool and the obstacles seen from the tool.

The scene encoding (``movefree.scenes.encode_scene``) gives start and goal as
joint angles and every obstacle relative to the robot base. As an option of
the training config (``encoding: tool_frame``) a model is also given, appended
to the encoding, values that a network would otherwise have to work out by
itself:

* **the tool position** at the start q_A, at the goal q_B and at the middle of
  the straight joint-space motion, (q_A + q_B) / 2, by forward kinematics of
  the end-effector site of the robot config: p_A, p_B and p_M, relative to the
  robot base like the obstacles (9 values). p_M is the tool at the middle of
  the joint-space motion, not the point halfway between p_A and p_B;
* **every obstacle slot in a frame at p_M** (5 values per slot): the centre of
  the box in that frame (3) and the sine and cosine of its yaw relative to the
  frame (2). The size of a box does not depend on the frame and is in the slot
  already. An empty slot is all zeros, and the slots keep their order.

The frame at p_M: its z axis is the world vertical; its x axis is the
horizontal part of p_B - p_A, normalized; its y axis is z cross x. If that
horizontal part is shorter than a minimum length (a parameter of the training
config), x is the horizontal direction from the base to p_M, and if that is
too short as well, the world x axis. Every frame is right-handed, its z axis
exactly vertical; the rise from p_A to p_B is in p_A and p_B themselves.

The kinematics run on a model and a data of their own, never on those of a
simulation or of the collision checker.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from movefree.config import MAX_OBSTACLES, RobotConfig
from movefree.robots import RobotModel
from movefree.scenes import (
    SLOT_FLAG,
    SLOT_POSITION,
    SLOT_SIZE,
    SLOT_YAW,
    build_scene_model,
    encoding_size,
)

TOOL_VALUES = 9
"""Number of derived values of the tool: its position at the start, the goal and the middle."""

FRAME_SLOT_SIZE = 5
"""Derived values per obstacle slot: the centre in the frame (3), sine and cosine of the yaw (2)."""

FRAME_POSITION = slice(0, 3)
"""Where a derived slot holds the centre of its box in the frame at the middle tool position [m]."""

FRAME_YAW = slice(3, 5)
"""Where a derived slot holds the sine and cosine of the yaw of its box relative to the frame."""

DERIVED_SIZE = TOOL_VALUES + MAX_OBSTACLES * FRAME_SLOT_SIZE
"""Number of values that the tool frame appends to a scene encoding."""

# How the x axis of a frame was found; the order of the fallbacks.
FROM_START_TO_GOAL = 0
FROM_BASE_TO_MIDDLE = 1
WORLD_X = 2
FRAME_SOURCES = ("start_to_goal", "base_to_middle", "world_x")
"""Names of the directions that the x axis of a frame is taken from, in the order they are tried."""

_TOOL_POINTS = 3


@dataclass(frozen=True)
class DerivedValues:
    """The derived values of some scene encodings, with how their frames were found.

    Attributes:
        values: Shape ``(..., DERIVED_SIZE)``: the tool positions (p_A, p_B,
            p_M, each x, y, z) [m], then for every slot the centre of its box
            in the frame [m] and the sine and cosine of its relative yaw;
            zeros for an empty slot.
        frame_sources: Shape ``(...)``: for every encoding the index in
            ``FRAME_SOURCES`` of the direction its x axis was taken from.
    """

    values: np.ndarray
    frame_sources: np.ndarray


class ToolFrame:
    """Derives the tool and frame values of scene encodings by forward kinematics.

    Args:
        robot: Robot config; its end-effector site is the tool.
        root: Directory that ``robot.mjcf_path`` is relative to.
        min_horizontal_distance: Shortest horizontal length of a direction
            that the x axis of a frame is taken from [m]; positive.

    Raises:
        ValueError: If the minimum length is not positive.
    """

    def __init__(self, robot: RobotConfig, root: Path, min_horizontal_distance: float) -> None:
        if not (np.isfinite(min_horizontal_distance) and min_horizontal_distance > 0.0):
            raise ValueError(
                f"min_horizontal_distance must be a positive length, got {min_horizontal_distance}"
            )
        # The world of the encodings: the robot without obstacles, as base_position_of builds it.
        self._model = build_scene_model(robot, (), Path(root))
        self._data = mujoco.MjData(self._model)
        self._robot = RobotModel.from_model(self._model, robot)
        mujoco.mj_kinematics(self._model, self._data)
        self._base = self._data.xpos[self._robot.base_body_id].copy()
        self.min_horizontal_distance = float(min_horizontal_distance)

    @property
    def dof(self) -> int:
        """Number of joints of the robot."""
        return self._robot.dof

    def tool_positions(self, q: np.ndarray) -> np.ndarray:
        """Positions of the end-effector site, relative to the robot base.

        Args:
            q: Joint angles, shape ``(n, dof)`` [rad].

        Returns:
            Shape ``(n, 3)`` [m].
        """
        q = np.asarray(q, dtype=float).reshape(-1, self.dof)
        positions = np.empty((len(q), 3))
        site = self._robot.end_effector_site_id
        for row, configuration in enumerate(q):
            self._robot.set_configuration(self._data, configuration)
            mujoco.mj_kinematics(self._model, self._data)
            positions[row] = self._data.site_xpos[site] - self._base
        return positions

    def derive(self, inputs: np.ndarray) -> DerivedValues:
        """Derives the values of scene encodings.

        The kinematics run once per different encoding: the paths of one
        scene share it.

        Args:
            inputs: Raw scene encodings, shape ``(..., encoding_size(dof))``.

        Returns:
            The derived values and the source of every frame.

        Raises:
            ValueError: If the encodings do not have the size of this robot.
        """
        inputs = np.asarray(inputs, dtype=float)
        dof = self.dof
        if inputs.shape[-1] != encoding_size(dof):
            raise ValueError(
                f"scene encodings of a robot with {dof} joints have {encoding_size(dof)} values, "
                f"got arrays of shape {inputs.shape}"
            )
        flat = inputs.reshape(-1, inputs.shape[-1])
        unique, inverse = np.unique(flat, axis=0, return_inverse=True)
        values, sources = self._derive_rows(unique)
        inverse = inverse.reshape(-1)
        return DerivedValues(
            values=values[inverse].reshape(*inputs.shape[:-1], DERIVED_SIZE),
            frame_sources=sources[inverse].reshape(inputs.shape[:-1]),
        )

    def _derive_rows(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The derived values and frame sources of a 2-D array of encodings."""
        dof = self.dof
        count = len(inputs)
        start, goal = inputs[:, :dof], inputs[:, dof : 2 * dof]
        tool = self.tool_positions(np.concatenate([start, goal, (start + goal) / 2.0]))
        p_a, p_b, p_m = tool[:count], tool[count : 2 * count], tool[2 * count :]
        x_axis, sources = self._x_axes(p_b - p_a, p_m)
        cos_frame, sin_frame = x_axis[:, 0], x_axis[:, 1]
        slots = inputs[:, 2 * dof :].reshape(count, MAX_OBSTACLES, SLOT_SIZE)
        present = slots[..., SLOT_FLAG] == 1.0
        offset = slots[..., SLOT_POSITION] - p_m[:, None, :]
        derived_slots = np.zeros((count, MAX_OBSTACLES, FRAME_SLOT_SIZE))
        # The frame axes are x = (cos, sin, 0), y = (-sin, cos, 0) and z = (0, 0, 1).
        derived_slots[..., 0] = (
            cos_frame[:, None] * offset[..., 0] + sin_frame[:, None] * offset[..., 1]
        )
        derived_slots[..., 1] = (
            -sin_frame[:, None] * offset[..., 0] + cos_frame[:, None] * offset[..., 1]
        )
        derived_slots[..., 2] = offset[..., 2]
        # The yaw of the box minus that of the frame, from their sines and cosines.
        sin_box, cos_box = slots[..., SLOT_YAW.start], slots[..., SLOT_YAW.start + 1]
        derived_slots[..., 3] = sin_box * cos_frame[:, None] - cos_box * sin_frame[:, None]
        derived_slots[..., 4] = cos_box * cos_frame[:, None] + sin_box * sin_frame[:, None]
        derived_slots[~present] = 0.0
        values = np.concatenate(
            [p_a, p_b, p_m, derived_slots.reshape(count, MAX_OBSTACLES * FRAME_SLOT_SIZE)], axis=1
        )
        return values, sources

    def _x_axes(
        self, start_to_goal: np.ndarray, middle: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The x axis of every frame, horizontal and of unit length, and where it came from."""
        axes = np.zeros((len(middle), 3))
        axes[:, 0] = 1.0
        sources = np.full(len(middle), WORLD_X)
        # The fallbacks first, so that a direction tried earlier overwrites them.
        for source, direction in (
            (FROM_BASE_TO_MIDDLE, middle),
            (FROM_START_TO_GOAL, start_to_goal),
        ):
            horizontal = direction[:, :2]
            length = np.linalg.norm(horizontal, axis=1)
            usable = length >= self.min_horizontal_distance
            axes[usable, :2] = horizontal[usable] / length[usable, None]
            sources[usable] = source
        return axes, sources


def summarize_frame_sources(
    tool_frame: ToolFrame, inputs: np.ndarray, scene_seeds: np.ndarray
) -> dict[str, int]:
    """How often the x axis of the frame of a scene came from each direction.

    Args:
        tool_frame: The derivation.
        inputs: Raw scene encodings of some paths, shape ``(n, encoding size)``.
        scene_seeds: Seed of the scene of every path, shape ``(n,)``; the
            paths of one scene share their encoding.

    Returns:
        JSON-serializable counts over the scenes: ``scenes``, their number,
        and for every name of ``FRAME_SOURCES`` the number of scenes whose
        frame took its x axis from that direction.
    """
    _, first = np.unique(np.asarray(scene_seeds), return_index=True)
    sources = tool_frame.derive(np.asarray(inputs)[first]).frame_sources
    return {
        "scenes": len(first),
        **{name: int(np.sum(sources == index)) for index, name in enumerate(FRAME_SOURCES)},
    }
