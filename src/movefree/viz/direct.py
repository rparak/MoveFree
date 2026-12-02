"""The straight joint-space motion of a scene and the box that was placed on it.

A diagnostic of the scene generator (``movefree.scenes.SceneGenerator``): a
scene is built by placing a box on the tool position of the configuration
``q(s)`` at a fraction ``s`` of the straight joint-space motion from the start
to the goal. This module measures, from the finished scene alone, whether
that holds: where the tool is at ``q(s)`` relative to the box, and how far the
robot at ``q(s)`` is from the box.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.bench.homotopy import tool_path
from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig
from movefree.robots import RobotModel
from movefree.scenes import Scene, build_scene_model

# What the offset of a tool position that was placed exactly at the largest allowed
# offset can exceed it by, after the box and the kinematics were computed in floats.
_ROUNDING = 1e-9


@dataclass(frozen=True, eq=False)
class DirectMotion:
    """The straight joint-space motion of a scene, measured against its box.

    Attributes:
        path_fraction: The fraction ``s`` of the way from the start (0) to
            the goal (1) at which the motion is measured.
        configuration: The configuration ``q(s)`` [rad].
        tool_positions: Tool positions along the motion from the start to the
            goal, sampled as densely as the collision checker samples it,
            shape ``(n, 3)`` [m].
        tool_position: Tool position at ``q(s)``, in the world frame [m].
        box_offset: From that tool position to the center of the box, in the
            world frame [m].
        offset_in_box: Where that tool position lies in the box: along its
            thickness, width and height axes from its center, as fractions of
            its half extents. Within ``[-1, 1]`` on every axis means inside.
        tool_inside_box: True if the tool position at ``q(s)`` lies inside the
            box or on its surface.
        box_distance: Smallest signed distance between the robot at ``q(s)``
            and the obstacles of the scene, of which a generated scene has
            the one box [m], capped at the clearance cutoff of the checker.
            Zero or negative means that they collide; the depth of a
            penetration is not exact (``movefree.collision.ConfigCheck``).

    The two verdicts are stricter in one way and looser in another than what
    the generator itself checks. The generator accepts a scene if the motion
    comes closer to the box than the safety margin anywhere along it;
    ``collides`` asks for contact at ``q(s)`` itself. The generator places the
    tool position within ``max_center_offset`` of the half extents;
    ``tool_inside_box`` holds up to the surface of the box, and
    ``within_center_offset`` compares with the configured share.
    """

    path_fraction: float
    configuration: np.ndarray
    tool_positions: np.ndarray
    tool_position: np.ndarray
    box_offset: np.ndarray
    offset_in_box: np.ndarray
    tool_inside_box: bool
    box_distance: float

    @property
    def collides(self) -> bool:
        """True if the robot at ``q(s)`` touches or penetrates the box."""
        return self.box_distance <= 0.0

    def within_center_offset(self, max_center_offset: float) -> bool:
        """Tells whether the tool position lies as near the center as the generator promises.

        Args:
            max_center_offset: Largest offset of the tool position from the
                center of the box along each of its axes, as a share of the
                half extent (``obstacle.max_center_offset`` of the scene config).

        Returns:
            True if the offset is within that share on every axis, up to rounding.
        """
        return bool(np.all(np.abs(self.offset_in_box) <= max_center_offset + _ROUNDING))


def direct_motion(
    robot_config: RobotConfig,
    scene: Scene,
    path_fraction: float,
    collision: CollisionConfig,
    root: Path,
) -> DirectMotion:
    """Measures the straight joint-space motion of a scene against its box.

    Args:
        robot_config: Robot config.
        scene: The scene; its first obstacle is the box.
        path_fraction: The fraction ``s`` of the motion at which the
            generator placed the box, within [0, 1].
        collision: Parameters of the shared collision checker.
        root: Directory that ``robot_config.mjcf_path`` is relative to.

    Returns:
        The motion and its measurements.

    Raises:
        ValueError: If the scene has no obstacle or the fraction lies outside [0, 1].
    """
    if not scene.obstacles:
        raise ValueError("the scene has no obstacle to measure the direct motion against")
    if not 0.0 <= path_fraction <= 1.0:
        raise ValueError(f"path_fraction must lie within [0, 1], got {path_fraction}")
    model = build_scene_model(robot_config, scene.obstacles, root)
    robot = RobotModel.from_model(model, robot_config)
    checker = CollisionChecker(model, robot, collision)
    q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
    configuration = q_start + path_fraction * (q_goal - q_start)
    tool_position = tool_path(model, robot, configuration[None, :])[0]

    box = scene.obstacles[0]
    box_offset = np.array(box.position) - tool_position
    cos_yaw, sin_yaw = math.cos(box.yaw), math.sin(box.yaw)
    # The columns are the thickness, width and height axes of the box in the world frame.
    axes = np.array([[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]])
    offset_in_box = (-box_offset @ axes) / (np.array(box.size) / 2.0)
    return DirectMotion(
        path_fraction=path_fraction,
        configuration=configuration,
        tool_positions=tool_path(
            model, robot, checker.path_configurations(np.array([q_start, q_goal]))
        ),
        tool_position=tool_position,
        box_offset=box_offset,
        offset_in_box=offset_in_box,
        tool_inside_box=bool(np.all(np.abs(offset_in_box) <= 1.0)),
        box_distance=checker.check_config(configuration).obstacle_clearance,
    )
