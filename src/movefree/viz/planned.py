"""Plans a path in a scene for display: the planner, homotopy labels, tool paths.

The path comes from the RRT-Connect planner with the shared interface
(``movefree.planning.RRTConnectPlanner``), run without a time limit, so that
the content of a picture is a pure function of its seeds. This module gathers
what a picture needs of the result: the tool paths and the homotopy labels of
the raw search path and of the path after shortcut and prune, and, if the
planner runs with its post-processing, the tool path of the spline and the
timed trajectory along it.

``stored_for_display`` gathers the same for a path that any method returned
in a stored evaluation run, with the timed trajectory that the run stored
(``movefree.bench.stored``), without planning again: a picture then shows
what was evaluated.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.config import (
    CollisionConfig,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
)
from movefree.optim import PostProcessStatus, Trajectory, spline_configurations
from movefree.planning import (
    PlanningScene,
    PlanStatus,
    RRTConnectPlanner,
    build_planning_scene,
    path_length,
)
from movefree.scenes import Scene

# A path is an array of shape (n, dof).
_PATH_NDIM = 2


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
        raw: The path of the search; ``None`` unless the search succeeded,
            and for a stored path, whose search is not known.
        shortened: That path after shortcut and prune, or the path that a
            stored run holds of any method; ``None`` unless the search
            succeeded or the run holds a path.
        postprocessing: Outcome of the post-processing of the shortened path;
            ``None`` if it did not run.
        spline_positions: Tool positions along the spline through the
            shortened path, sampled as densely as the collision checker
            samples a path, shape ``(m, 3)`` [m]; ``None`` without a spline.
        spline_passages: Homotopy label of the spline against every obstacle;
            ``None`` without a spline. It can differ from that of the
            shortened path, which is the label that a dataset stores.
        trajectory: The timed trajectory along the spline; ``None`` without one.
    """

    scene: Scene
    planner_seed: int
    status: PlanStatus
    iterations: int
    raw: DisplayPath | None
    shortened: DisplayPath | None
    postprocessing: PostProcessStatus | None = None
    spline_positions: np.ndarray | None = None
    spline_passages: tuple[Passage, ...] | None = None
    trajectory: Trajectory | None = None


def plan_for_display(
    robot_config: RobotConfig,
    scene: Scene,
    collision: CollisionConfig,
    planner: RRTConnectPlannerConfig,
    root: Path,
    *,
    planner_seed: int,
    postprocessing: PostProcessingConfig | None = None,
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
        postprocessing: Parameters of the spline and of the time
            parametrization; ``None`` to plan the geometric path only.

    Returns:
        The scene with its raw and its shortened path, or without paths if
        the search did not succeed; with a post-processing config also with
        the tool path of the spline and the timed trajectory, as far as the
        post-processing got.
    """
    planner_of_scene = RRTConnectPlanner(robot_config, collision, planner, root, postprocessing)
    prepared = planner_of_scene.prepare(scene)

    def display(waypoints: np.ndarray) -> DisplayPath:
        return _display_path(prepared, scene, waypoints)

    result = planner_of_scene.plan(
        np.array(scene.q_start), np.array(scene.q_goal), scene, math.inf, seed=planner_seed
    )
    if result.path is None or result.raw_path is None:
        return PlannedScene(scene, planner_seed, result.status, result.iterations, None, None)
    processed = result.postprocessing
    spline_positions = None
    if processed is not None and processed.spline is not None:
        dense = spline_configurations(processed.spline, collision.max_joint_step)
        spline_positions = tool_path(prepared.model, prepared.robot, dense)
    return PlannedScene(
        scene=scene,
        planner_seed=planner_seed,
        status=result.status,
        iterations=result.iterations,
        raw=display(result.raw_path),
        shortened=display(result.path),
        postprocessing=None if processed is None else processed.status,
        spline_positions=spline_positions,
        spline_passages=None
        if spline_positions is None
        else homotopy_class(spline_positions, scene.obstacles),
        trajectory=result.trajectory,
    )


def stored_for_display(
    robot_config: RobotConfig,
    scene: Scene,
    collision: CollisionConfig,
    root: Path,
    *,
    path: np.ndarray | None,
    trajectory: Trajectory | None,
    status: PlanStatus,
    postprocessing: PostProcessStatus | None,
    planner_seed: int,
) -> PlannedScene:
    """Gathers what a picture needs of a path that a stored evaluation run holds.

    Nothing is planned or post-processed again: the path is the one that the
    method returned and the trajectory the one that the run stored, so the
    picture shows what was evaluated, for any method.

    Args:
        robot_config: Robot config of the run.
        scene: The scene of the query, generated again from its seed.
        collision: Parameters of the collision checker of the run; its joint
            step sets how densely the lines are sampled.
        root: Directory that ``robot_config.mjcf_path`` is relative to.
        path: Waypoints of the path that the run holds, shape ``(n, dof)``
            [rad]; ``None`` if the method returned none.
        trajectory: The timed trajectory that the run holds; ``None`` without one.
        status: Outcome of the query as the run recorded it.
        postprocessing: Outcome of its post-processing as the run recorded
            it; ``None`` if it did not run.
        planner_seed: Planner seed of the run.

    Returns:
        The scene with the path as its ``shortened`` path and no ``raw``
        path, the tool path of the spline of the trajectory and the
        trajectory; without a path, the scene alone.

    Raises:
        ValueError: If the path does not start at the start of the scene, or
            the trajectory does not start there.
    """
    if path is None:
        return PlannedScene(scene, planner_seed, status, 0, None, None, postprocessing)
    waypoints = np.array(path, dtype=float)
    q_start = np.array(scene.q_start)
    if waypoints.ndim != _PATH_NDIM or waypoints.shape[1] != len(q_start):
        raise ValueError(f"the path must have the shape (n, {len(q_start)}), got {waypoints.shape}")
    if not np.array_equal(waypoints[0], q_start):
        raise ValueError("the path does not start at the start of the scene")
    if trajectory is not None and not np.allclose(trajectory.position(0.0), q_start):
        raise ValueError("the trajectory does not start at the start of the scene")
    prepared = build_planning_scene(robot_config, collision, tuple(scene.obstacles), root)
    spline_positions = None
    if trajectory is not None:
        dense = spline_configurations(trajectory.spline, collision.max_joint_step)
        spline_positions = tool_path(prepared.model, prepared.robot, dense)
    return PlannedScene(
        scene=scene,
        planner_seed=planner_seed,
        status=status,
        iterations=0,
        raw=None,
        shortened=_display_path(prepared, scene, waypoints),
        postprocessing=postprocessing,
        spline_positions=spline_positions,
        spline_passages=None
        if spline_positions is None
        else homotopy_class(spline_positions, scene.obstacles),
        trajectory=trajectory,
    )


def _display_path(prepared: PlanningScene, scene: Scene, waypoints: np.ndarray) -> DisplayPath:
    """The tool paths and the homotopy label of a path in a prepared scene."""
    dense = prepared.checker.path_configurations(waypoints)
    tool_positions = tool_path(prepared.model, prepared.robot, dense)
    return DisplayPath(
        waypoints=waypoints,
        length=path_length(waypoints),
        tool_positions=tool_positions,
        waypoint_positions=tool_path(prepared.model, prepared.robot, waypoints),
        passages=homotopy_class(tool_positions, scene.obstacles),
    )
