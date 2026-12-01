"""The RRT-Connect planner behind the interface that all compared methods share.

``plan(q_start, q_goal, scene, time_budget, seed=...)`` runs the expert
pipeline of docs/PROJECT.md in one of two modes:

* **dataset mode** (no post-processing config): the RRT-Connect search, then
  shortcut and prune (steps 2 and 3). The result is a geometric path;
  ``trajectory`` and ``duration`` are ``None``. Datasets are generated this way.
* **full mode** (with a post-processing config): the same two steps, then the
  post-processing that every compared method shares (steps 4 and 5): a cubic
  spline with a collision recheck and a time parametrization with TOPP-RA.

The geometric path of a query is the same in both modes. With
``time_budget=math.inf`` it is a pure function of the scene and the seed.

Time is reported per step. ``planning_time`` is the time to the geometric
path, which is what the methods are compared by; the time of the
post-processing is reported apart from it, since it is the same work for
every method.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class StepTimes:
    """Wall-clock time of every step of a query [s]; 0 for a step that did not run.

    Attributes:
        search: The RRT-Connect search.
        shortcut_and_prune: Shortcut and prune.
        spline: Fitting and rechecking the spline.
        time_parametrization: TOPP-RA and the limit check.
    """

    search: float
    shortcut_and_prune: float
    spline: float = 0.0
    time_parametrization: float = 0.0

    @property
    def planning(self) -> float:
        """Time to the geometric path: the search and shortcut and prune."""
        return self.search + self.shortcut_and_prune

    @property
    def postprocessing(self) -> float:
        """Time of the spline and of the time parametrization."""
        return self.spline + self.time_parametrization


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
            ``(m, dof)`` [rad]; ``None`` unless the search succeeded.
        planning_time: Wall-clock time to the geometric path: the search and
            shortcut and prune together [s]. Building the collision model of
            the scene is not part of it, nor is the post-processing.
        iterations: Number of samples the search used.
        min_clearance: Smallest distance between the robot and the obstacles
            along the path [m], measured at the configurations at which the
            collision checker samples it and capped at the clearance cutoff
            of the checker; ``None`` without a path.
        step_times: Wall-clock time of every step of the query.
        trajectory: The timed trajectory; ``None`` in dataset mode, without a
            path, and if the post-processing failed.
        duration: Duration of the timed trajectory [s]; ``None`` without one.
        postprocessing: Outcome of the post-processing, with the spline and
            the use of the limits; ``None`` in dataset mode and without a path.
    """

    status: PlanStatus
    path: np.ndarray | None
    raw_path: np.ndarray | None
    planning_time: float
    iterations: int
    min_clearance: float | None
    step_times: StepTimes
    trajectory: Trajectory | None = None
    duration: float | None = None
    postprocessing: PostProcessResult | None = None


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
            model = build_scene_model(self._robot, obstacles, self._root)
            robot = RobotModel.from_model(model, self._robot)
            checker = CollisionChecker(model, robot, self._collision)
            self._prepared = (obstacles, PlanningScene(model, robot, checker))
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
            post-processing; if that fails, the result keeps its path and its
            status and has no trajectory.

        Raises:
            ValueError: If a configuration has the wrong shape or a value
                that is not finite, or if the time budget is negative or not
                a number.
        """
        prepared = self.prepare(scene)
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
                step_times=StepTimes(search=searched - started, shortcut_and_prune=0.0),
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
            step_times=StepTimes(
                search=searched - started,
                shortcut_and_prune=shortened - searched,
                spline=0.0 if processed is None else processed.spline_time,
                time_parametrization=0.0
                if processed is None
                else processed.time_parametrization_time,
            ),
            trajectory=None if processed is None else processed.trajectory,
            duration=None if processed is None else processed.duration,
            postprocessing=processed,
        )
