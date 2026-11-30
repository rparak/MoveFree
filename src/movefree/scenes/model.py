"""Builds the MuJoCo model of a scene: the robot, the floor and the obstacles.

The vendored robot MJCF is never edited; the floor and the obstacles are added
in code, and the collision geoms of the robot are adapted as the robot config
asks. The model is rebuilt for every scene, which takes well under a
millisecond without visual meshes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import mujoco

from movefree.config import RobotConfig
from movefree.robots import robot_mjcf_path
from movefree.scenes.scene import Obstacle

FLOOR_GEOM_NAME = "floor"
OBSTACLE_GEOM_PREFIX = "obstacle_"

# Third size of the floor plane [m]: for MuJoCo the spacing of the grid that its
# default drawing of a plane uses. A plane is infinite, so the value changes no
# geometry; rendered scenes draw their own grid (movefree.viz).
_FLOOR_GRID_SPACING = 0.05


def obstacle_geom_name(index: int) -> str:
    """Name of the geom of the obstacle at a position in ``Scene.obstacles``."""
    return f"{OBSTACLE_GEOM_PREFIX}{index}"


def build_scene_spec(
    robot: RobotConfig,
    obstacles: Sequence[Obstacle],
    root: Path,
    *,
    with_visuals: bool = False,
) -> mujoco.MjSpec:
    """Describes the model of a scene, before it is compiled.

    The floor is the plane z = 0 of the world frame, a geom named
    ``FLOOR_GEOM_NAME``. Every obstacle becomes a static box geom named by
    ``obstacle_geom_name``. If the robot config sets
    ``collision.cylinders_as_capsules``, every collision cylinder of the robot
    becomes a capsule of the same radius and half length; visual geoms are
    left as they are.

    Rendering adds lights and materials to the result before it compiles it
    (``movefree.viz``); everything else uses ``build_scene_model``.

    Args:
        robot: Robot config; its MJCF is loaded unchanged.
        obstacles: Obstacles of the scene.
        root: Directory that ``robot.mjcf_path`` is relative to.
        with_visuals: Keep the visual meshes of the robot. Collision checking
            does not need them, and compiling without them is much faster.

    Returns:
        The editable model description.

    Raises:
        RobotModelError: If the robot MJCF is missing.
    """
    spec = mujoco.MjSpec.from_file(str(robot_mjcf_path(robot, root)))
    spec.compiler.discardvisual = not with_visuals
    if robot.collision.cylinders_as_capsules:
        for geom in spec.geoms:
            is_collision_geom = bool(geom.contype or geom.conaffinity)
            if is_collision_geom and geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                # Radius and half length keep their meaning between the two types.
                geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    spec.worldbody.add_geom(
        name=FLOOR_GEOM_NAME,
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, _FLOOR_GRID_SPACING],
    )
    for index, obstacle in enumerate(obstacles):
        spec.worldbody.add_geom(
            name=obstacle_geom_name(index),
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=list(obstacle.position),
            size=[extent / 2.0 for extent in obstacle.size],
            quat=[math.cos(obstacle.yaw / 2.0), 0.0, 0.0, math.sin(obstacle.yaw / 2.0)],
        )
    return spec


def build_scene_model(
    robot: RobotConfig,
    obstacles: Sequence[Obstacle],
    root: Path,
    *,
    with_visuals: bool = False,
) -> mujoco.MjModel:
    """Compiles the model of a scene, as ``build_scene_spec`` describes it.

    Args:
        robot: Robot config; its MJCF is loaded unchanged.
        obstacles: Obstacles of the scene.
        root: Directory that ``robot.mjcf_path`` is relative to.
        with_visuals: Keep the visual meshes of the robot. Collision checking
            does not need them, and compiling without them is much faster.

    Returns:
        The compiled model.

    Raises:
        RobotModelError: If the robot MJCF is missing.
    """
    return build_scene_spec(robot, obstacles, root, with_visuals=with_visuals).compile()
