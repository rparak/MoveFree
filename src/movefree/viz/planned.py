"""Plans a path in a scene for display: search, shortcut and prune, labels, tool paths.

This is the expert pipeline in its dataset mode (docs/PROJECT.md, steps 2 and
3) for one scene and one planner seed, without a time limit, so that the
content of a picture is a pure function of its seeds. It gathers what a picture
needs. When the planner with the shared interface exists, it takes the place
of the two calls here.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig, RRTConnectPlannerConfig
from movefree.planning import PlanStatus, path_length, rrt_connect, shortcut_and_prune
from movefree.robots import RobotModel
from movefree.scenes import Scene, build_scene_model


@dataclass(frozen=True, eq=False)
class DisplayPath:
    """A joint-space path with what is needed to draw it.

    Attributes:
        waypoints: Waypoints of shape ``(n, dof)`` [rad].
        length: Length of the path in joint space [rad].
        tool_positions: Tool positions along the path, sampled as densely as
            the collision checker samples it, shape ``(m, 3)`` [m].
        waypoint_positions: Tool positions of the waypoints, shape ``(n, 3)`` [m].
        passages: Homotopy label of the path against every obstacle of the scene.
    """

    waypoints: np.ndarray
    length: float
    tool_positions: np.ndarray
    waypoint_positions: np.ndarray
    passages: tuple[Passage, ...]


@dataclass(frozen=True, eq=False)
class PlannedScene:
    """The outcome of planning in a scene for display.

    Attributes:
        scene: The scene.
        planner_seed: Seed of the search and of the shortcut.
        status: Outcome of the search.
        iterations: Number of samples the search used.
        raw: The path of the search; ``None`` unless the search succeeded.
        shortened: That path after shortcut and prune; ``None`` unless the
            search succeeded.
    """

    scene: Scene
    planner_seed: int
    status: PlanStatus
    iterations: int
    raw: DisplayPath | None
    shortened: DisplayPath | None


def plan_for_display(
    robot_config: RobotConfig,
    scene: Scene,
    collision: CollisionConfig,
    planner: RRTConnectPlannerConfig,
    root: Path,
    *,
    planner_seed: int,
) -> PlannedScene:
    """Searches a path in a scene and shortens it, without a time limit.

    Args:
        robot_config: Robot config.
        scene: The scene.
        collision: Parameters of the shared collision checker.
        planner: Parameters of the planner; its time limit is not used, the
            search ends at its iteration limit.
        root: Directory that ``robot_config.mjcf_path`` is relative to.
        planner_seed: Seed of the search and of the shortcut.

    Returns:
        The scene with its raw and its shortened path, or without paths if
        the search did not succeed.
    """
    model = build_scene_model(robot_config, scene.obstacles, root)
    robot = RobotModel.from_model(model, robot_config)
    checker = CollisionChecker(model, robot, collision)

    def display(waypoints: np.ndarray) -> DisplayPath:
        tool_positions = tool_path(model, robot, checker.path_configurations(waypoints))
        return DisplayPath(
            waypoints=waypoints,
            length=path_length(waypoints),
            tool_positions=tool_positions,
            waypoint_positions=tool_path(model, robot, waypoints),
            passages=homotopy_class(tool_positions, scene.obstacles),
        )

    result = rrt_connect(
        checker,
        robot,
        np.array(scene.q_start),
        np.array(scene.q_goal),
        planner.rrt_connect,
        seed=planner_seed,
        time_budget=math.inf,
    )
    if result.path is None:
        return PlannedScene(scene, planner_seed, result.status, result.iterations, None, None)
    shortened = shortcut_and_prune(
        checker, result.path, planner.shortcut, seed=planner_seed, time_budget=math.inf
    )
    return PlannedScene(
        scene=scene,
        planner_seed=planner_seed,
        status=result.status,
        iterations=result.iterations,
        raw=display(result.path),
        shortened=display(shortened),
    )
