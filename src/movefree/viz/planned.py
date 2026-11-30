"""Plans a path in a scene for display: the planner, homotopy labels, tool paths.

The path comes from the RRT-Connect planner with the shared interface
(``movefree.planning.RRTConnectPlanner``), run without a time limit, so that
the content of a picture is a pure function of its seeds. This module gathers
what a picture needs of the result: the tool paths and the homotopy labels of
the raw search path and of the path after shortcut and prune.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.config import CollisionConfig, RobotConfig, RRTConnectPlannerConfig
from movefree.planning import PlanStatus, RRTConnectPlanner, path_length
from movefree.scenes import Scene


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
    """Plans a path in a scene, without a time limit, and gathers what a picture needs.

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
    planner_of_scene = RRTConnectPlanner(robot_config, collision, planner, root)
    prepared = planner_of_scene.prepare(scene)

    def display(waypoints: np.ndarray) -> DisplayPath:
        dense = prepared.checker.path_configurations(waypoints)
        tool_positions = tool_path(prepared.model, prepared.robot, dense)
        return DisplayPath(
            waypoints=waypoints,
            length=path_length(waypoints),
            tool_positions=tool_positions,
            waypoint_positions=tool_path(prepared.model, prepared.robot, waypoints),
            passages=homotopy_class(tool_positions, scene.obstacles),
        )

    result = planner_of_scene.plan(
        np.array(scene.q_start), np.array(scene.q_goal), scene, math.inf, seed=planner_seed
    )
    if result.path is None or result.raw_path is None:
        return PlannedScene(scene, planner_seed, result.status, result.iterations, None, None)
    return PlannedScene(
        scene=scene,
        planner_seed=planner_seed,
        status=result.status,
        iterations=result.iterations,
        raw=display(result.raw_path),
        shortened=display(result.path),
    )
