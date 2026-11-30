"""The RRT-Connect planner behind the interface that all compared methods share.

``plan(q_start, q_goal, scene, time_budget, seed=...)`` runs the expert
pipeline as far as it exists: the RRT-Connect search, then shortcut and prune
(docs/PROJECT.md, steps 2 and 3). The spline and the time parametrization add
the timed trajectory later; until then ``trajectory`` and ``duration`` of a
result are ``None``.

The planner is the expert of the dataset and the classical baseline of the
benchmark. With ``time_budget=math.inf`` a result is a pure function of the
scene and the seed, which is how datasets are generated.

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
from movefree.planning.rrt import PlanStatus, rrt_connect
from movefree.planning.shorten import shortcut_and_prune
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, Scene, build_scene_model


@dataclass(frozen=True, eq=False)
class PlanResult:
    """Result of one planning query.

    Attributes:
        status: Outcome of the query.
        path: Waypoints of the planned path, shape ``(n, dof)`` from the start
            to the goal with ``n >= 2`` [rad]; ``None`` unless the query
            succeeded. For this planner it is the path after shortcut and
            prune, whose straight segments are collision-free.
        raw_path: The path of the search before shortcut and prune, shape
            ``(m, dof)`` [rad]; ``None`` unless the search succeeded.
        planning_time: Wall-clock time of the search and of shortcut and
            prune together [s]. Building the collision model of the scene is
            not part of it.
        iterations: Number of samples the search used.
        min_clearance: Smallest distance between the robot and the obstacles
            along the path [m], measured at the configurations at which the
            collision checker samples it and capped at the clearance cutoff
            of the checker; ``None`` without a path.
        trajectory: The timed trajectory; ``None`` until the spline and the
            time parametrization exist.
        duration: Duration of the timed trajectory [s]; ``None`` until then.
    """

    status: PlanStatus
    path: np.ndarray | None
    raw_path: np.ndarray | None
    planning_time: float
    iterations: int
    min_clearance: float | None
    trajectory: None = None
    duration: float | None = None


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
    """Plans collision-free paths with RRT-Connect and shortens them."""

    def __init__(
        self,
        robot: RobotConfig,
        collision: CollisionConfig,
        planner: RRTConnectPlannerConfig,
        root: Path,
    ) -> None:
        """Prepares the planner.

        Args:
            robot: Robot config.
            collision: Parameters of the shared collision checker.
            planner: Parameters of the search and of the shortcut.
            root: Directory that ``robot.mjcf_path`` is relative to.
        """
        self._robot = robot
        self._collision = collision
        self._planner = planner
        self._root = Path(root)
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
                search ends at its iteration limit, and the result is a pure
                function of the scene and the seed.
            seed: Seed of the search and of the shortcut.

        Returns:
            The result; ``path`` is set only on success. When the time budget
            ends during shortcut and prune, the path is returned as far as it
            has been shortened.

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
        if search.path is None:
            return PlanResult(
                status=search.status,
                path=None,
                raw_path=None,
                planning_time=time.perf_counter() - started,
                iterations=search.iterations,
                min_clearance=None,
            )
        remaining = max(0.0, time_budget - (time.perf_counter() - started))
        path = shortcut_and_prune(
            prepared.checker, search.path, self._planner.shortcut, seed=seed, time_budget=remaining
        )
        planning_time = time.perf_counter() - started
        # A metric of the result, measured after the clock has stopped.
        clearance = min(
            prepared.checker.obstacle_clearance(q)
            for q in prepared.checker.path_configurations(path)
        )
        return PlanResult(
            status=PlanStatus.SUCCESS,
            path=path,
            raw_path=search.path,
            planning_time=planning_time,
            iterations=search.iterations,
            min_clearance=float(clearance),
        )
