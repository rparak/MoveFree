"""MoveFree-IL-Hybrid behind the interface that all compared methods share.

``plan(q_start, q_goal, scene, time_budget, seed=...)`` runs the pipeline of
docs/SPEC.md, "MoveFree-IL-Hybrid"
(``docs/decisions/0007-il-hybrid-repair-and-fallback.md``):

1. **Sampling** and 2. **check:** as MoveFree-IL (``movefree.hybrid.learned``): N
   candidates of the model, checked shortest first; the first collision-free
   one is the path.
3. **Local repair** when no candidate is free: the shortest candidate is
   repaired (``repair_path``). For every colliding stretch, from the last free
   waypoint before it to the first free waypoint after it, RRT-Connect
   searches a way between the two, and the way is pruned, not shortened. The
   stretches are repaired in the order of the path and share one repair
   budget per query.
4. **Fallback** when the repair fails, or when the start or the goal of the
   candidate is not free: the full RRT-Connect planner from the start to the
   goal, search and shortcut and prune, within the time that is left of the
   time budget.
5. **Post-processing** as for every method.

**What is timed.** The planning time runs from the encoding of the scene to
the path, by the steps ``sampling``, ``check``, ``repair`` and ``fallback``; a
step that did not run is 0. The model is loaded once when the planner is built
and the collision model of a scene once per scene, neither part of the
planning time. The post-processing is timed apart.

**What is reported.** ``PlanResult.details`` holds the last stage that ran
(``STAGE``: ``check``, ``repair`` or ``fallback``; a stage that the time left
did not allow to start is not counted), the number of repaired
stretches, the share of the length of the path that RRT-Connect planned
(``REPAIRED_FRACTION``: 0 for a candidate, 1 for the fallback), and the samples
that the searches of the repair and of the fallback used.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    ILHybridPlannerConfig,
    RobotConfig,
    RRTConnectConfig,
)
from movefree.config.postprocessing import PostProcessingConfig
from movefree.hybrid.learned import (
    CHECK_STEP,
    SAMPLING_STEP,
    CandidatePlanner,
    load_model,
)
from movefree.learning import PathSampler, stream_seed
from movefree.planning import (
    PlanResult,
    PlanStatus,
    path_length,
    prune,
    rrt_connect,
    shortcut_and_prune,
)
from movefree.robots import RobotModel
from movefree.scenes import Scene

REPAIR_STEP = "repair"
"""Name of the local repair among the step times."""

FALLBACK_STEP = "fallback"
"""Name of the full RRT-Connect fallback among the step times."""

REPAIR_STREAM = "repair"
"""Name of the stream of the seed of a query that the searches of the repair draw from."""

FALLBACK_STREAM = "fallback"
"""Name of the stream of the seed of a query that the fallback draws from."""

STAGE = "stage"
"""Key of ``PlanResult.details``: the last stage that ran, ``check``, ``repair`` or ``fallback``."""

REPAIRED_STRETCHES = "repaired_stretches"
"""Key of ``PlanResult.details``: the number of colliding stretches that the repair replaced."""

REPAIRED_FRACTION = "repaired_fraction"
"""Key of ``PlanResult.details``: the share of the joint-space length of the path that
RRT-Connect planned; 0 for a candidate, 1 for the fallback, ``None`` without a path."""

REPAIR_ITERATIONS = "repair_iterations"
"""Key of ``PlanResult.details``: the samples that the searches of the repair used."""

FALLBACK_ITERATIONS = "fallback_iterations"
"""Key of ``PlanResult.details``: the samples that the search of the fallback used."""

REPAIRED = "repaired"
"""Outcome of a repair whose every colliding stretch was replaced."""

NO_FREE_END = "no_free_end"
"""Outcome of a repair of a candidate whose start or goal is not free: nothing to anchor to."""


@dataclass(frozen=True, eq=False)
class Repair:
    """Outcome of the local repair of one path.

    Attributes:
        outcome: ``REPAIRED``, ``NO_FREE_END``, or the status of the search
            that failed (a value of ``PlanStatus``).
        path: The repaired path, shape ``(n, dof)`` [rad]; ``None`` unless the
            outcome is ``REPAIRED``.
        stretches: Colliding stretches replaced by a way of RRT-Connect.
        repaired_length: Joint-space length of those ways in the repaired
            path [rad].
        iterations: Samples that the searches used, the failed one included.
    """

    outcome: str
    path: np.ndarray | None
    stretches: int
    repaired_length: float
    iterations: int


def repair_path(
    path: np.ndarray,
    checker: CollisionChecker,
    robot: RobotModel,
    config: RRTConnectConfig,
    *,
    seed: int,
    time_budget: float,
) -> Repair:
    """Replaces the colliding stretches of a path by ways that RRT-Connect finds.

    The free waypoints of the path are its anchors. Between two neighbouring
    anchors the path is kept if they follow each other and the segment between
    them is free; otherwise that stretch, with the waypoints in between that
    are not free, is colliding. RRT-Connect searches a way from the first anchor
    of a stretch to the second, and the way is pruned. The stretches are
    repaired in the order of the path, the k-th with the seed of the stream
    ``repair:k`` of ``seed``. The repair stops at the first stretch that finds
    no way, or when the time budget is used up.

    Args:
        path: Waypoints of shape ``(K, dof)`` [rad]; values that are not
            finite make a waypoint not free.
        checker: Collision checker of the scene.
        robot: Binding of the robot to the model of the checker.
        config: Parameters of the search.
        seed: Seed of the query, not negative.
        time_budget: Wall-clock time for all stretches together [s].

    Returns:
        The outcome. A repaired path has the waypoints of the free parts of the
        path, both anchors of every stretch, and the pruned ways between them;
        its straight segments are collision-free.
    """
    deadline = time.perf_counter() + time_budget
    free = [bool(np.all(np.isfinite(q))) and checker.is_free(q) for q in path]
    if not (free[0] and free[-1]):
        return Repair(NO_FREE_END, None, 0, 0.0, 0)
    anchors = [index for index, is_free in enumerate(free) if is_free]
    pieces = [path[:1]]
    stretches = 0
    repaired_length = 0.0
    iterations = 0
    for first, second in zip(anchors[:-1], anchors[1:], strict=True):
        if second == first + 1 and checker.is_segment_free(path[first], path[second]):
            pieces.append(path[second : second + 1])
            continue
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            return Repair(PlanStatus.TIMEOUT.value, None, stretches, repaired_length, iterations)
        search = rrt_connect(
            checker,
            robot,
            path[first],
            path[second],
            config,
            seed=stream_seed(seed, f"{REPAIR_STREAM}:{stretches}"),
            time_budget=remaining,
        )
        iterations += search.iterations
        if search.path is None:
            return Repair(search.status.value, None, stretches, repaired_length, iterations)
        way = prune(checker, search.path, time_budget=max(0.0, deadline - time.perf_counter()))
        stretches += 1
        repaired_length += path_length(way)
        pieces.append(way[1:])
    return Repair(REPAIRED, np.concatenate(pieces), stretches, repaired_length, iterations)


class ILHybridPlanner(CandidatePlanner):
    """Plans with the candidates of a trained model, repairs them locally, falls back to RRT."""

    def __init__(
        self,
        robot: RobotConfig,
        collision: CollisionConfig,
        planner: ILHybridPlannerConfig,
        root: Path,
        model: PathSampler,
        postprocessing: PostProcessingConfig | None = None,
    ) -> None:
        """Prepares the planner with a model that is already loaded.

        Args:
            robot: Robot config, the one the model was trained with.
            collision: Parameters of the shared collision checker, with which
                the candidates are checked, repaired and the fallback plans.
            planner: Parameters of MoveFree-IL-Hybrid.
            root: Directory that ``robot.mjcf_path`` is relative to.
            model: The trained model; ``sample(x, n, seed)`` returns at most
                ``n`` paths of shape ``(K, dof)`` for one raw scene encoding.
            postprocessing: Parameters of the spline and of the time
                parametrization. Without them the planner returns geometric
                paths only.
        """
        super().__init__(robot, collision, root, model, planner.candidates, postprocessing)
        self._planner = planner

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        scene: Scene,
        time_budget: float,
        *,
        seed: int,
    ) -> PlanResult:
        """Plans a path from a start to a goal configuration.

        Args:
            q_start: Start configuration of shape ``(dof,)`` [rad].
            q_goal: Goal configuration of shape ``(dof,)`` [rad].
            scene: The scene; its obstacles are avoided and encoded for the
                model. Its own start and goal are not used.
            time_budget: Wall-clock time of the whole pipeline [s]. The check
                compares it before every candidate; the repair gets the
                repair budget or what is left, whichever is less; the fallback
                gets what is left. When nothing is left after a stage, the
                query ends with ``TIMEOUT``. ``math.inf`` means no limit for
                the check and the fallback; the repair is still limited by
                the repair budget, so the result is not a pure function of
                the seed.
            seed: Seed of the query, not negative; the candidates, the repair
                and the fallback draw from streams of their own.

        Returns:
            The result: ``SUCCESS`` with a free candidate, a repaired
            candidate or the path of the fallback; otherwise the status of the
            search of the fallback, or ``TIMEOUT`` if the time ran out before
            it. ``iterations`` is the number of candidates that were checked;
            ``details`` tells how the path came about.

        Raises:
            ValueError: If a configuration has the wrong shape or a value
                that is not finite, if the time budget is negative or not a
                number, if the seed is negative, or if the model returns paths
                that do not fit the query.
        """
        q_start, q_goal = self._query(q_start, q_goal, time_budget)
        started = time.perf_counter()
        prepared = self.prepare(scene)
        model_time = time.perf_counter() - started

        started = time.perf_counter()
        candidates = self._sampled(q_start, q_goal, scene, seed)
        sampled = time.perf_counter()
        found, checked, timed_out = self._first_free(
            candidates, prepared.checker, started, time_budget
        )
        checked_at = time.perf_counter()
        step_times = {
            SAMPLING_STEP: sampled - started,
            CHECK_STEP: checked_at - sampled,
            REPAIR_STEP: 0.0,
            FALLBACK_STEP: 0.0,
        }
        details: dict[str, object] = {
            STAGE: CHECK_STEP,
            REPAIRED_STRETCHES: 0,
            REPAIRED_FRACTION: None,
            REPAIR_ITERATIONS: 0,
            FALLBACK_ITERATIONS: 0,
        }

        def result(
            path: np.ndarray | None, status: PlanStatus, finished: float, *, cut: bool
        ) -> PlanResult:
            return self._result(
                prepared,
                path,
                status=status,
                planning_time=finished - started,
                iterations=checked,
                step_times=step_times,
                scene_model_time=model_time,
                details=details,
                # A query that reaches its budget meets the time limit of the judge.
                clock_cut=cut or finished - started >= time_budget,
            )

        if found is not None:
            details[REPAIRED_FRACTION] = 0.0
            return result(candidates[found], PlanStatus.SUCCESS, checked_at, cut=False)
        if timed_out:
            return result(None, PlanStatus.TIMEOUT, checked_at, cut=True)

        now = time.perf_counter()
        left = time_budget - (now - started)
        if left <= 0.0:
            return result(None, PlanStatus.TIMEOUT, checked_at, cut=True)
        # The shortest candidate is repaired
        # (docs/decisions/0007-il-hybrid-repair-and-fallback.md).
        details[STAGE] = REPAIR_STEP
        repair_budget = min(self._planner.repair_budget, left)
        repair = repair_path(
            candidates[0],
            prepared.checker,
            prepared.robot,
            self._planner.rrt_connect,
            seed=seed,
            time_budget=repair_budget,
        )
        repaired_at = time.perf_counter()
        # Only a repair whose budget ran out can have been cut by the clock.
        repair_cut = repaired_at - now >= repair_budget
        step_times[REPAIR_STEP] = repaired_at - checked_at
        details[REPAIR_ITERATIONS] = repair.iterations
        if repair.path is not None:
            length = path_length(repair.path)
            details[REPAIRED_STRETCHES] = repair.stretches
            # A query whose start is its goal has a path without length.
            details[REPAIRED_FRACTION] = repair.repaired_length / length if length > 0.0 else 0.0
            return result(repair.path, PlanStatus.SUCCESS, repaired_at, cut=repair_cut)

        left = time_budget - (time.perf_counter() - started)
        if left <= 0.0:
            return result(None, PlanStatus.TIMEOUT, repaired_at, cut=True)
        details[STAGE] = FALLBACK_STEP
        fallback_seed = stream_seed(seed, FALLBACK_STREAM)
        search = rrt_connect(
            prepared.checker,
            prepared.robot,
            q_start,
            q_goal,
            self._planner.rrt_connect,
            seed=fallback_seed,
            time_budget=left,
        )
        details[FALLBACK_ITERATIONS] = search.iterations
        path = None
        if search.path is not None:
            path = shortcut_and_prune(
                prepared.checker,
                search.path,
                self._planner.shortcut,
                seed=fallback_seed,
                time_budget=max(0.0, time_budget - (time.perf_counter() - started)),
            )
            details[REPAIRED_FRACTION] = 1.0
        finished = time.perf_counter()
        step_times[FALLBACK_STEP] = finished - repaired_at
        fallback_cut = search.status is PlanStatus.TIMEOUT or finished - started >= time_budget
        return result(
            path,
            PlanStatus.SUCCESS if path is not None else search.status,
            finished,
            cut=repair_cut or fallback_cut,
        )


def load_il_hybrid_planner(
    robot: RobotConfig,
    collision: CollisionConfig,
    planner: ILHybridPlannerConfig,
    root: Path,
    postprocessing: PostProcessingConfig | None = None,
) -> ILHybridPlanner:
    """Builds MoveFree-IL-Hybrid with the model of a training run (``load_model``).

    Args:
        robot: Robot config; it must be the one the run stored.
        collision: Parameters of the shared collision checker.
        planner: Parameters of MoveFree-IL-Hybrid, with the training run and its model.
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
    model = load_model(robot, planner.training_run, planner.checkpoint, planner.torch_threads, root)
    return ILHybridPlanner(robot, collision, planner, root, model, postprocessing)
