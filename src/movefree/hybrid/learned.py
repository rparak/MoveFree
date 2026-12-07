"""Pure IL behind the interface that all compared methods share.

``plan(q_start, q_goal, scene, time_budget, seed=...)`` runs steps 1 and 2 of
IL-Hybrid (docs/PROJECT.md, "IL-Hybrid"):

1. **Sampling:** the scene of the query is encoded as the model was trained
   on it, and the model returns N candidate paths. Every candidate starts at
   the start and ends at the goal of the query by construction.
2. **Check:** the candidates are checked shortest first, in joint-space
   length, by the shared collision checker: first their waypoints, then every
   straight segment between two of them in steps of the joint step of the
   checker, as the judge of the benchmark checks a path. The first candidate
   that passes is the path of the query, and the shortest collision-free one.

A query without a collision-free candidate fails with ``NO_FREE_CANDIDATE``;
pure IL does not repair (``docs/DECISIONS.md``, 2026-11-27). In full mode the
path gets the post-processing that every method shares.

**What is timed.** The planning time runs from the encoding of the scene to the
end of the check, split into the steps ``SAMPLING_STEP`` and ``CHECK_STEP``.
The model is loaded once, when the planner is built (``load_il_planner``), and
the collision model of a scene is built once per scene; neither is part of the
planning time, and the first queries of a benchmark run, which pay for what
PyTorch sets up on its first call, are left out of its timing statistics
(``docs/DECISIONS.md``, 2026-12-07). The post-processing is timed apart.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, ILPlannerConfig, RobotConfig, to_data
from movefree.config.postprocessing import PostProcessingConfig
from movefree.learning import PathSampler, base_position_of, load_trained_run, stream_seed
from movefree.optim import postprocess
from movefree.planning import (
    PlanningScene,
    PlanResult,
    PlanStatus,
    build_planning_scene,
    path_length,
)
from movefree.scenes import Obstacle, Scene, encode_scene

SAMPLING_STEP = "sampling"
"""Name of the encoding of the scene and the sampling of the candidates among the step times."""

CHECK_STEP = "check"
"""Name of the check of the candidates among the step times."""

CANDIDATE_STREAM = "candidates"
"""Name of the stream of the seed of a query that the candidates are drawn from."""

# Candidates are arrays of shape (m, K, dof).
_CANDIDATES_NDIM = 3
_MIN_WAYPOINTS = 2


class ILPlannerError(ValueError):
    """Raised when a trained model does not fit the planner it is to be used in."""


def candidate_is_free(path: np.ndarray, checker: CollisionChecker) -> bool:
    """Checks a candidate path as the judge of the benchmark checks a path.

    Args:
        path: Waypoints of shape ``(K, dof)`` [rad].
        checker: Collision checker of the scene.

    Returns:
        True if every value is finite, every waypoint is free, and so is every
        straight segment between two of them. The waypoints come first: a
        waypoint outside the joint limits is refused at once, before a
        segment to it is sampled.
    """
    if not np.all(np.isfinite(path)):
        return False
    if not all(checker.is_free(q) for q in path):
        return False
    return all(
        checker.is_segment_free(start, end) for start, end in zip(path[:-1], path[1:], strict=True)
    )


def shortest_first(candidates: np.ndarray) -> np.ndarray:
    """The order in which candidates are checked: by joint-space length, shortest first.

    Args:
        candidates: Paths of shape ``(m, K, dof)`` [rad].

    Returns:
        Indices of the candidates. Candidates of the same length keep their
        order; a candidate with a value that is not finite comes last.
    """
    lengths = np.array(
        [path_length(path) if np.all(np.isfinite(path)) else math.inf for path in candidates]
    )
    return np.argsort(lengths, kind="stable")


class ILPlanner:
    """Plans with the candidates of a trained model: the shortest collision-free one."""

    def __init__(
        self,
        robot: RobotConfig,
        collision: CollisionConfig,
        planner: ILPlannerConfig,
        root: Path,
        model: PathSampler,
        postprocessing: PostProcessingConfig | None = None,
    ) -> None:
        """Prepares the planner with a model that is already loaded.

        Args:
            robot: Robot config, the one the model was trained with.
            collision: Parameters of the shared collision checker; the
                candidates are checked with its safety margin.
            planner: Parameters of pure IL.
            root: Directory that ``robot.mjcf_path`` is relative to.
            model: The trained model; ``sample(x, n, seed)`` returns at most
                ``n`` paths of shape ``(K, dof)`` for one raw scene encoding.
            postprocessing: Parameters of the spline and of the time
                parametrization. Without them the planner returns geometric
                paths only.
        """
        self._robot = robot
        self._collision = collision
        self._planner = planner
        self._root = Path(root)
        self._model = model
        self._postprocessing = postprocessing
        self._dof = len(robot.joints)
        # The origin of the robot base, which the encodings of the scenes are relative to.
        self._base_position = tuple(float(value) for value in base_position_of(robot, root))
        self._prepared: tuple[tuple[Obstacle, ...], PlanningScene] | None = None

    def prepare(self, scene: Scene) -> PlanningScene:
        """Builds the collision model and the checker of a scene, once per scene.

        Args:
            scene: The scene; only its obstacles matter.

        Returns:
            The model, the robot binding and the checker of the scene.

        Raises:
            RobotModelError: If the robot model is missing or does not match
                the robot config.
        """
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
        """Plans a path from a start to a goal configuration with the candidates of the model.

        Args:
            q_start: Start configuration of shape ``(dof,)`` [rad].
            q_goal: Goal configuration of shape ``(dof,)`` [rad].
            scene: The scene; its obstacles are avoided and encoded for the
                model. Its own start and goal are not used.
            time_budget: Wall-clock time for the sampling and the check [s].
                It is compared before every candidate: when it is used up, no
                further candidate is checked and the query ends with
                ``TIMEOUT``. A candidate whose check started in time is
                returned even if the check ends after the budget; the judge of
                the benchmark then counts the query as over the time limit.
                ``math.inf`` means no limit.
            seed: Seed of the query, not negative; the candidates are drawn
                from its stream ``CANDIDATE_STREAM``.

        Returns:
            The result: ``SUCCESS`` with the shortest collision-free
            candidate as its path, ``NO_FREE_CANDIDATE`` if no candidate is
            free, or ``TIMEOUT``. ``iterations`` is the number of candidates
            that were checked. In full mode a path is followed by its
            post-processing.

        Raises:
            ValueError: If a configuration has the wrong shape or a value
                that is not finite, if the time budget is negative or not a
                number, if the seed is negative, or if the model returns paths
                that do not fit the query.
        """
        q_start = self._configuration(q_start, "q_start")
        q_goal = self._configuration(q_goal, "q_goal")
        if math.isnan(time_budget) or time_budget < 0.0:
            raise ValueError(f"time_budget must not be negative, got {time_budget}")
        started = time.perf_counter()
        prepared = self.prepare(scene)
        model_time = time.perf_counter() - started

        started = time.perf_counter()
        query = Scene(q_start=tuple(q_start), q_goal=tuple(q_goal), obstacles=scene.obstacles)
        x = encode_scene(query, self._base_position)
        candidates = self._model.sample(
            x, self._planner.candidates, stream_seed(seed, CANDIDATE_STREAM)
        )
        candidates = self._checked_candidates(candidates, q_start, q_goal)
        order = shortest_first(candidates)
        sampled = time.perf_counter()

        path = None
        status = PlanStatus.NO_FREE_CANDIDATE
        checked = 0
        for index in order:
            if time.perf_counter() - started > time_budget:
                status = PlanStatus.TIMEOUT
                break
            checked += 1
            if candidate_is_free(candidates[index], prepared.checker):
                path = candidates[index]
                status = PlanStatus.SUCCESS
                break
        finished = time.perf_counter()

        step_times = {SAMPLING_STEP: sampled - started, CHECK_STEP: finished - sampled}
        if path is None:
            return PlanResult(
                status=status,
                path=None,
                raw_path=None,
                planning_time=finished - started,
                iterations=checked,
                min_clearance=None,
                step_times=step_times,
                scene_model_time=model_time,
            )
        # A metric of the result, measured after the clock of the planning has stopped.
        clearance = min(
            prepared.checker.obstacle_clearance(q)
            for q in prepared.checker.path_configurations(path)
        )
        processed = None
        if self._postprocessing is not None:
            processed = postprocess(path, prepared.checker, prepared.robot, self._postprocessing)
        return PlanResult(
            status=status,
            path=path,
            raw_path=None,
            planning_time=finished - started,
            iterations=checked,
            min_clearance=float(clearance),
            step_times=step_times,
            scene_model_time=model_time,
            trajectory=None if processed is None else processed.trajectory,
            duration=None if processed is None else processed.duration,
            postprocessing=processed,
        )

    def _configuration(self, q: np.ndarray, name: str) -> np.ndarray:
        """A configuration of the query as a float array, checked for shape and values."""
        q = np.asarray(q, dtype=float)
        if q.shape != (self._dof,) or not np.all(np.isfinite(q)):
            raise ValueError(
                f"{name} must be {self._dof} finite joint angles, got an array of shape {q.shape}"
            )
        return q

    def _checked_candidates(
        self, candidates: np.ndarray, q_start: np.ndarray, q_goal: np.ndarray
    ) -> np.ndarray:
        """The candidates of the model as an array, refused if they do not fit the query."""
        candidates = np.asarray(candidates, dtype=float)
        if (
            candidates.ndim != _CANDIDATES_NDIM
            or not 1 <= len(candidates) <= self._planner.candidates
            or candidates.shape[1] < _MIN_WAYPOINTS
            or candidates.shape[2] != self._dof
        ):
            raise ValueError(
                f"the model returned candidates of shape {candidates.shape}, expected "
                f"(m, K, {self._dof}) with 1 <= m <= {self._planner.candidates} and K >= "
                f"{_MIN_WAYPOINTS}"
            )
        if not (
            np.array_equal(candidates[:, 0], np.broadcast_to(q_start, candidates[:, 0].shape))
            and np.array_equal(candidates[:, -1], np.broadcast_to(q_goal, candidates[:, -1].shape))
        ):
            raise ValueError("the model returned candidates that do not start and end at the query")
        return candidates


def load_il_planner(
    robot: RobotConfig,
    collision: CollisionConfig,
    planner: ILPlannerConfig,
    root: Path,
    postprocessing: PostProcessingConfig | None = None,
) -> ILPlanner:
    """Builds pure IL with the model of a training run, loaded once, on the CPU.

    Sets the number of threads of PyTorch for the whole process to
    ``planner.torch_threads``.

    Args:
        robot: Robot config; it must be the one the run stored.
        collision: Parameters of the shared collision checker.
        planner: Parameters of pure IL, with the training run and its model.
        root: Root of the repository: ``planner.training_run`` and
            ``robot.mjcf_path`` are relative to it.
        postprocessing: Parameters of the post-processing; ``None`` for
            geometric paths only.

    Returns:
        The planner.

    Raises:
        ILPlannerError: If the run was trained with another robot config.
        TrainedRunError: If the folder is not a finished training run.
        CheckpointError: If its model cannot be read.
    """
    root = Path(root)
    run = load_trained_run(root / planner.training_run, planner.checkpoint, root)
    if to_data(run.robot) != to_data(robot):
        raise ILPlannerError(
            f"{planner.training_run}: the model was trained with another robot config than "
            f"the planner's ({robot.name})"
        )
    torch.set_num_threads(planner.torch_threads)
    return ILPlanner(robot, collision, planner, root, run.checkpoint.model, postprocessing)
