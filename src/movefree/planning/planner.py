"""The RRT-Connect planner behind the interface that all compared methods share.

``plan(q_start, q_goal, scene, time_budget, seed=...)`` runs the expert
pipeline of docs/SPEC.md, "Expert pipeline and dataset", in one of two modes:

* **dataset mode** (no post-processing config): the RRT-Connect search, then
  shortcut and prune (steps 2 and 3). The result is a geometric path;
  ``trajectory`` and ``duration`` are ``None``. Datasets are generated this way.
* **full mode** (with a post-processing config): the same two steps, then the
  post-processing that every compared method shares (steps 4 and 5): a cubic
  spline with a collision recheck and a time parametrization with TOPP-RA.

The geometric path of a query is the same in both modes. With
``time_budget=math.inf`` it is a pure function of the scene and the seed.

Time is reported per step. ``planning_time`` is the time to the geometric
path, which is what the methods are compared by, and ``step_times`` splits it
into the steps of the method by name. The time of the post-processing is
reported apart from it, in ``postprocessing``, since it is the same work for
every method, and so is the time to build the collision model of the scene.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig, RRTConnectPlannerConfig
from movefree.config.postprocessing import PostProcessingConfig
from movefree.optim import PostProcessResult, Trajectory, postprocess
from movefree.planning.rrt import PlanStatus, rrt_connect
from movefree.planning.shorten import shortcut_and_prune
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, Scene, build_scene_model

SEARCH_STEP = "search"
"""Name of the RRT-Connect search among the step times of a query."""

SHORTCUT_STEP = "shortcut_and_prune"
"""Name of shortcut and prune among the step times of a query."""


@dataclass(frozen=True, eq=False)
class PlanResult:
    """Result of one planning query.

    Attributes:
        status: Outcome of the query: whether a geometric path was found.
        path: Waypoints of the planned path, shape ``(n, dof)`` from the start
            to the goal with ``n >= 2`` [rad]; ``None`` unless the query
            succeeded. For this planner it is the path after shortcut and
            prune, whose straight segments are collision-free.
        raw_path: The path of the search before shortcut and prune, shape
            ``(m, dof)`` [rad]; ``None`` unless the search succeeded, and for
            a planner without a search.
        planning_time: Wall-clock time to the geometric path: the search and
            shortcut and prune together [s]. Building the collision model of
            the scene is not part of it, nor is the post-processing.
        iterations: Number of samples the search used; for a learned
            planner, the number of candidates it checked.
        min_clearance: Smallest distance between the robot and the obstacles
            along the path [m], measured at the configurations at which the
            collision checker samples it and capped at the clearance cutoff
            of the checker; ``None`` without a path.
        step_times: Wall-clock time of every step on the way to the geometric
            path, by the name of the step [s]; together they are the planning
            time. A step that did not run is 0. For this planner the steps
            are ``SEARCH_STEP`` and ``SHORTCUT_STEP``.
        scene_model_time: Wall-clock time to build the collision model of the
            scene for this query [s]; 0 if the planner still had it from the
            query before. Not part of the planning time.
        trajectory: The timed trajectory; ``None`` in dataset mode, without a
            path, and if the post-processing failed.
        duration: Duration of the timed trajectory [s]; ``None`` without one.
        postprocessing: Outcome of the post-processing, with the spline and
            the use of the limits; ``None`` in dataset mode and without a path.
        details: Measurements of the query that belong to one method, by
            name, as plain values; empty for RRT-Connect and MoveFree-IL. MoveFree-IL-Hybrid
            reports how it came to its path here.
        clock_cut: Whether the clock may have changed the outcome of the
            query: true whenever the time budget of a search, a shortcut, a
            check or a repair ran out, or the planning time reached the time
            budget, where the judge's time limit makes the verdict depend on
            the speed of the machine. Only then can the path or the verdict
            depend on it; a repeat of a query that was not cut returns the
            same path and the same verdict.
    """

    status: PlanStatus
    path: np.ndarray | None
    raw_path: np.ndarray | None
    planning_time: float
    iterations: int
    min_clearance: float | None
    step_times: dict[str, float]
    scene_model_time: float = 0.0
    trajectory: Trajectory | None = None
    duration: float | None = None
    postprocessing: PostProcessResult | None = None
    details: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    clock_cut: bool = False


@dataclass(frozen=True, eq=False)
class PlanningScene:
    """The collision model of a scene with what belongs to it.

    Attributes:
        model: Compiled model of the scene, without visual meshes.
        robot: Binding of the robot to this model.
        checker: The collision checker of the scene.
    """

    model: mujoco.MjModel
    robot: RobotModel
    checker: CollisionChecker


def build_planning_scene(
    robot: RobotConfig, collision: CollisionConfig, obstacles: tuple[Obstacle, ...], root: Path
) -> PlanningScene:
    """Builds the collision model and the checker of the obstacles of a scene.

    Args:
        robot: Robot config.
        collision: Parameters of the collision checker.
        obstacles: The obstacles of the scene.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        The model, the robot binding and the checker.

    Raises:
        RobotModelError: If the robot model is missing or does not match the
            robot config.
    """
    model = build_scene_model(robot, obstacles, root)
    binding = RobotModel.from_model(model, robot)
    return PlanningScene(model, binding, CollisionChecker(model, binding, collision))


class RRTConnectPlanner:
    """Plans collision-free paths with RRT-Connect, shortens them and times them."""

    def __init__(
        self,
        robot: RobotConfig,
        collision: CollisionConfig,
        planner: RRTConnectPlannerConfig,
        root: Path,
        postprocessing: PostProcessingConfig | None = None,
    ) -> None:
        """Prepares the planner.

        Args:
            robot: Robot config.
            collision: Parameters of the shared collision checker.
            planner: Parameters of the search and of the shortcut.
            root: Directory that ``robot.mjcf_path`` is relative to.
            postprocessing: Parameters of the spline and of the time
                parametrization. Without them the planner works in dataset
                mode and returns geometric paths only.
        """
        self._robot = robot
        self._collision = collision
        self._planner = planner
        self._root = Path(root)
        self._postprocessing = postprocessing
        self._prepared: tuple[tuple[Obstacle, ...], PlanningScene] | None = None

    def prepare(self, scene: Scene) -> PlanningScene:
        """Builds the collision model and the checker of a scene.

        The last scene is remembered, so several queries in one scene build
        them once.

        Args:
            scene: The scene; only its obstacles matter.

        Returns:
            The model, the robot binding and the checker of the scene.

        Raises:
            RobotModelError: If the robot model is missing or does not match
                the robot config.
        """
        # A copy of the obstacles as the key: a scene given a list could change it later.
        obstacles = tuple(scene.obstacles)
        if self._prepared is None or self._prepared[0] != obstacles:
            prepared = build_planning_scene(self._robot, self._collision, obstacles, self._root)
            self._prepared = (obstacles, prepared)
        return self._prepared[1]

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        scene: Scene,
        time_budget: float,
        *,
        seed: int,
    ) -> PlanResult:
        """Plans a collision-free path from a start to a goal configuration.

        Args:
            q_start: Start configuration of shape ``(dof,)`` [rad].
            q_goal: Goal configuration of shape ``(dof,)`` [rad].
            scene: The scene; its obstacles are avoided. Its own start and
                goal are not used.
            time_budget: Wall-clock time for the search and for shortcut and
                prune together [s]. ``math.inf`` means no time limit: the
                search ends at its iteration limit, and the path is a pure
                function of the scene and the seed. The post-processing is
                not part of the budget.
            seed: Seed of the search and of the shortcut.

        Returns:
            The result; ``path`` is set only on success. When the time budget
            ends during shortcut and prune, the path is returned as far as it
            has been shortened. In full mode a path is followed by its
            post-processing; if that fails, or the start is the goal and there
            is nothing to time, the result keeps its path and its status and
            has no trajectory.

        Raises:
            ValueError: If a configuration has the wrong shape or a value
                that is not finite, or if the time budget is negative or not
                a number.
        """
        started = time.perf_counter()
        prepared = self.prepare(scene)
        model_time = time.perf_counter() - started
        started = time.perf_counter()
        search = rrt_connect(
            prepared.checker,
            prepared.robot,
            q_start,
            q_goal,
            self._planner.rrt_connect,
            seed=seed,
            time_budget=time_budget,
        )
        searched = time.perf_counter()
        if search.path is None:
            return PlanResult(
                status=search.status,
                path=None,
                raw_path=None,
                planning_time=searched - started,
                iterations=search.iterations,
                min_clearance=None,
                step_times={SEARCH_STEP: searched - started, SHORTCUT_STEP: 0.0},
                scene_model_time=model_time,
                clock_cut=search.status is PlanStatus.TIMEOUT,
            )
        remaining = max(0.0, time_budget - (searched - started))
        path = shortcut_and_prune(
            prepared.checker, search.path, self._planner.shortcut, seed=seed, time_budget=remaining
        )
        shortened = time.perf_counter()
        # A metric of the result, measured after the clock of the planning has stopped.
        clearance = min(
            prepared.checker.obstacle_clearance(q)
            for q in prepared.checker.path_configurations(path)
        )
        processed = None
        if self._postprocessing is not None:
            processed = postprocess(path, prepared.checker, prepared.robot, self._postprocessing)
        return PlanResult(
            status=PlanStatus.SUCCESS,
            path=path,
            raw_path=search.path,
            planning_time=shortened - started,
            iterations=search.iterations,
            min_clearance=float(clearance),
            step_times={SEARCH_STEP: searched - started, SHORTCUT_STEP: shortened - searched},
            scene_model_time=model_time,
            trajectory=None if processed is None else processed.trajectory,
            duration=None if processed is None else processed.duration,
            postprocessing=processed,
            # The shortcut stops when its budget, what the search left, runs out.
            clock_cut=shortened - started >= time_budget,
        )
