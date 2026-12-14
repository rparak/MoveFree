"""The benchmark: one query per scene, judged apart from the planner, and its metrics.

Every compared method is measured in the same way (docs/SPEC.md,
"Evaluation protocol"): a planner with the shared interface
``plan(q_start, q_goal, scene, time_budget, seed=...)`` gets one query per
scene with the same time limit (``run_benchmark``), and its result is judged
here, not by the planner (``judge``). The judge has a collision model and a
checker of its own for every scene, built from the collision config of the
evaluation, and it measures what it reports itself:

* a query **succeeds** if it returns a path that starts at the start, reaches
  the goal and whose straight segments the checker of the evaluation accepts,
  and if its planning time is within the time limit;
* its **trajectory is valid** if the timed motion starts at the start and ends
  at the goal, the same checker accepts its geometric path, and it keeps the
  position, velocity and acceleration limits of the robot. The geometric path
  of a timed motion is its spline, which the motion follows by construction.
  The judge samples the spline itself, by the rule of the recheck of the
  post-processing (``spline_configurations``: no joint moves more than the
  joint step of the checker between two samples), so the safety margin is
  held at samples of a spline as it is at samples of a path. The limits are
  checked at samples in time, at a step of the evaluation that is not the step
  at which the post-processing checked them.

The margin is a property of samples: between two samples that keep it, a path
or a spline can come a little closer
(``docs/decisions/0004-one-shared-collision-checker.md``). For
information the judge also checks the motion at its samples in time, which lie
elsewhere and closer together, and reports whether they keep the margin and
the smallest clearance among them; neither is part of a verdict.

Timing follows the protocol of docs/SPEC.md, "Evaluation protocol": the queries run one after the
other in one process, times are wall-clock times per query, and the first
queries of a run are left out of the timing statistics. The planning time is
the time to the geometric path, as the planner reports it, split into the
steps of the method; the time of the post-processing, which is the same work
for every method, is reported apart from it, and so is the time to build the
collision model of the scene. The benchmark also measures the wall-clock time
of the whole call of ``plan``, which bounds what a planner reports.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import collections
import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from movefree.bench.stored import PathStore
from movefree.bench.survey import NO_SCENE, QueryLog
from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, EvaluationConfig, RobotConfig
from movefree.optim import Trajectory, limit_usage, spline_configurations
from movefree.planning import PlanResult, PlanStatus, path_length
from movefree.robots import RobotModel
from movefree.scenes import Scene, build_scene_model

ERROR = "error"
"""Status of a query whose planner raised an exception instead of returning a result."""

_P95 = 95.0
# A path is an array of shape (n, dof) with at least two waypoints.
_PATH_NDIM = 2
_MIN_WAYPOINTS = 2
# Samples of a motion in time are halved in their step until neighbours are close enough.
_REFINEMENT = 2
# Of the samples of a motion in time, one is kept for the collision check whenever a
# joint has moved this share of the joint step of the checker since the last one kept.
_KEPT_STEP_SHARE = 0.5
# The progress of a run is logged about this many times.
_PROGRESS_REPORTS = 10
# What MoveFree-IL-Hybrid reports of a query (movefree.hybrid; a test holds the names equal):
# the last stage that ran, by the names of its steps, and how much was repaired.
_STAGE = "stage"
_STAGES = ("check", "repair", "fallback")
_REPAIR, _FALLBACK = "repair", "fallback"
_REPAIRED_FRACTION = "repaired_fraction"
_REPAIRED_STRETCHES = "repaired_stretches"
_REPAIR_ITERATIONS = "repair_iterations"
_FALLBACK_ITERATIONS = "fallback_iterations"


class Planner(Protocol):
    """The interface that all compared methods share."""

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        scene: Scene,
        time_budget: float,
        *,
        seed: int,
    ) -> PlanResult:
        """Plans a motion from a start to a goal configuration in a scene."""


@dataclass(frozen=True)
class Judgement:
    """What the evaluation finds about the result of a query.

    Attributes:
        path_valid: True if the path starts at the start, reaches the goal
            and is collision-free for the checker of the evaluation.
        over_time_limit: True if the planning time exceeds the time limit.
        path_min_clearance: Smallest distance between the robot and the
            obstacles along the straight segments of the path [m], capped at
            the clearance cutoff of the checker; ``None`` unless the path is
            valid.
        trajectory_reaches_goal: Whether the timed motion starts at the start
            and ends at the goal; ``None`` without a trajectory.
        trajectory_collision_free: Whether the checker accepts every sample of
            the spline of the motion, taken by the rule of the recheck;
            ``None`` without a trajectory.
        trajectory_within_limits: Whether the motion keeps the position,
            velocity and acceleration limits of the robot; ``None`` without a
            trajectory.
        trajectory_min_clearance: Smallest distance between the robot and the
            obstacles at those samples of the spline [m]; ``None`` without a
            trajectory.
        trajectory_free_in_time: For information, not part of a verdict:
            whether the checker accepts every configuration of the motion at
            its samples in time; ``None`` without a trajectory.
        trajectory_min_clearance_in_time: For information: the smallest
            obstacle clearance at those samples in time [m]; ``None`` without
            a trajectory.
        velocity_usage: Largest joint velocity of the motion as a share of
            its limit, at the samples of the evaluation; ``None`` without a
            trajectory.
        acceleration_usage: The same for the joint accelerations.
    """

    path_valid: bool
    over_time_limit: bool
    path_min_clearance: float | None
    trajectory_reaches_goal: bool | None
    trajectory_collision_free: bool | None
    trajectory_within_limits: bool | None
    trajectory_min_clearance: float | None
    trajectory_free_in_time: bool | None
    trajectory_min_clearance_in_time: float | None
    velocity_usage: float | None
    acceleration_usage: float | None

    @property
    def success(self) -> bool:
        """True if the query counts as solved: a valid path within the time limit."""
        return self.path_valid and not self.over_time_limit

    @property
    def trajectory_valid(self) -> bool | None:
        """True if the trajectory passes all three checks; ``None`` without one."""
        if self.trajectory_reaches_goal is None:
            return None
        return bool(
            self.trajectory_reaches_goal
            and self.trajectory_collision_free
            and self.trajectory_within_limits
        )


@dataclass(frozen=True)
class EvaluationRecord:
    """Outcome of one benchmark query: a line of ``queries.jsonl``.

    Attributes:
        scene_seed: Seed of the scene.
        planner_seed: Seed of the query.
        method: The method that was measured.
        warmup: True for a query at the start of the run whose times are left
            out of the timing statistics.
        status: What the planner reported: a value of ``PlanStatus``;
            ``NO_SCENE`` if the generator found no valid scene for the seed;
            ``ERROR`` if the planner raised an exception.
        error: The exception of the planner, as text; ``None`` without one.
        success: True if the evaluation accepts the path of the query and its
            planning time is within the time limit.
        path_valid: True if the evaluation accepts the path: it starts at the
            start, reaches the goal and is collision-free.
        over_time_limit: True if the planning time exceeds the time limit.
        planning_time: Wall-clock time to the geometric path, as the planner
            reports it [s].
        step_times: That time by the steps of the method, as pairs of the
            name of a step and its time [s].
        scene_model_time: Time the planner took to build the collision model
            of the scene [s]; not part of the planning time.
        wall_time: Wall-clock time of the whole call of the planner, measured
            by the benchmark [s]: the scene model, the planning, the
            post-processing and what else the planner does.
        spline_time: Time of fitting and rechecking the spline [s]; ``None``
            if the post-processing did not run.
        time_parametrization_time: Time of TOPP-RA and its limit check [s];
            ``None`` if the post-processing did not run.
        iterations: Number of samples the search used.
        waypoints: Number of waypoints of the path; ``None`` without a path.
        path_length: Length of the path in joint space [rad].
        path_min_clearance: Smallest obstacle clearance along the path,
            measured by the evaluation [m]; ``None`` unless the path is valid.
        postprocessing_status: Outcome of the post-processing, a value of
            ``PostProcessStatus``; ``None`` if it did not run.
        trajectory_reaches_goal: Verdict of the evaluation on the ends of the
            timed trajectory; ``None`` without one.
        trajectory_collision_free: Its verdict on collisions along the motion,
            at the samples of its spline.
        trajectory_within_limits: Its verdict on the limits of the robot.
        trajectory_valid: All three verdicts together; ``None`` without a
            trajectory.
        trajectory_min_clearance: Smallest obstacle clearance at the samples
            of the spline of the timed motion, measured by the evaluation [m].
        trajectory_free_in_time: Whether the motion keeps the margin at its
            samples in time; for information, not part of a verdict.
        trajectory_min_clearance_in_time: Smallest obstacle clearance at the
            samples in time [m]; for information.
        duration: Duration of the timed trajectory [s]; ``None`` without one.
        spline_refits: Number of times the spline was fitted again.
        time_scale: Factor by which the trajectory was slowed down to keep
            the limits; 1 if it was not.
        velocity_usage: Largest joint velocity of the trajectory as a share
            of its limit, measured by the evaluation.
        acceleration_usage: Largest joint acceleration as a share of its limit.
        stage: For MoveFree-IL-Hybrid, the last stage that ran: ``check``,
            ``repair`` or ``fallback`` (``PlanResult.details``); ``None`` for
            the other methods and without a result of the planner.
        repaired_stretches: For MoveFree-IL-Hybrid, the colliding stretches that the
            repair replaced.
        repaired_fraction: For MoveFree-IL-Hybrid, the share of the joint-space length
            of the path that RRT-Connect planned; ``None`` without a path.
        repair_iterations: For MoveFree-IL-Hybrid, the samples of the searches of the
            repair.
        fallback_iterations: For MoveFree-IL-Hybrid, the samples of the search of the
            fallback.
        clock_cut: Whether the clock may have cut a search, a shortcut, a
            check or a repair of the query short (``PlanResult.clock_cut``);
            ``None`` without a result of the planner.
    """

    scene_seed: int
    planner_seed: int
    method: str
    warmup: bool
    status: str
    error: str | None
    success: bool
    path_valid: bool
    over_time_limit: bool
    planning_time: float
    step_times: tuple[tuple[str, float], ...]
    scene_model_time: float
    wall_time: float
    spline_time: float | None
    time_parametrization_time: float | None
    iterations: int
    waypoints: int | None
    path_length: float | None
    path_min_clearance: float | None
    postprocessing_status: str | None
    trajectory_reaches_goal: bool | None
    trajectory_collision_free: bool | None
    trajectory_within_limits: bool | None
    trajectory_valid: bool | None
    trajectory_min_clearance: float | None
    trajectory_free_in_time: bool | None
    trajectory_min_clearance_in_time: float | None
    duration: float | None
    spline_refits: int | None
    time_scale: float | None
    velocity_usage: float | None
    acceleration_usage: float | None
    stage: str | None = None
    repaired_stretches: int | None = None
    repaired_fraction: float | None = None
    repair_iterations: int | None = None
    fallback_iterations: int | None = None
    clock_cut: bool | None = None


def path_is_valid(
    path: np.ndarray | None,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    checker: CollisionChecker,
    goal_tolerance: float,
) -> bool:
    """Judges the path of a query, whatever the planner says about it.

    Args:
        path: Waypoints of shape ``(n, dof)`` [rad], or ``None``.
        q_start: Start configuration of the query [rad].
        q_goal: Goal configuration of the query [rad].
        checker: Collision checker of the evaluation for the scene.
        goal_tolerance: Largest difference of any joint between an end of the
            path and the configuration it should be at [rad].

    Returns:
        True if the path has at least two finite waypoints of the right
        shape, starts at the start and ends at the goal within the tolerance,
        and every straight segment between two waypoints is collision-free.

    The waypoints are checked before the segments. A waypoint is an end of a
    segment and so one of the configurations that the dense check of the
    segments visits: a path with a waypoint that is not free is refused either
    way, and the order changes no verdict. It bounds the cost: a waypoint far
    outside the joint position limits, as a learned model can return it, is
    refused at once, where the dense check would first sample the whole way
    to it, a number of configurations without a bound. Between two waypoints
    within the limits a segment has at most as many samples as the ranges of
    the joints allow.
    """
    if path is None:
        return False
    waypoints = np.asarray(path, dtype=float)
    if (
        waypoints.ndim != _PATH_NDIM
        or len(waypoints) < _MIN_WAYPOINTS
        or waypoints.shape[1] != len(q_start)
        or not np.all(np.isfinite(waypoints))
    ):
        return False
    if (
        np.max(np.abs(waypoints[0] - q_start)) > goal_tolerance
        or np.max(np.abs(waypoints[-1] - q_goal)) > goal_tolerance
    ):
        return False
    if not all(checker.is_free(q) for q in waypoints):
        return False
    return all(
        checker.is_segment_free(start, end)
        for start, end in zip(waypoints[:-1], waypoints[1:], strict=True)
    )


def motion_configurations(
    trajectory: Trajectory, time_step: float, max_joint_step: float
) -> np.ndarray:
    """Samples a timed motion in time, independently of the knots of its spline.

    The samples lie elsewhere than those of the spline and closer together;
    the judge checks the motion at them for information only. The motion is
    sampled in time. The step is halved until no joint moves
    more than ``max_joint_step`` between two samples; then samples at which
    the robot has hardly moved, as near its rest at both ends, are left out.

    Args:
        trajectory: The timed motion.
        time_step: Largest time between two samples [s].
        max_joint_step: Largest change of any joint between two samples that
            are checked [rad].

    Returns:
        Configurations of shape ``(m, dof)`` from the start of the motion to
        its end, both included, in which no joint changes by more than
        ``max_joint_step`` between neighbours.
    """
    while True:
        positions = trajectory.position(trajectory.sample_times(time_step))
        if np.max(np.abs(np.diff(positions, axis=0)), initial=0.0) <= max_joint_step:
            break
        time_step /= _REFINEMENT
    kept = [0]
    for index in range(1, len(positions) - 1):
        # The next sample would be too far from the last one kept: this one is needed.
        if (
            np.max(np.abs(positions[index + 1] - positions[kept[-1]]))
            > _KEPT_STEP_SHARE * max_joint_step
        ):
            kept.append(index)
    kept.append(len(positions) - 1)
    return positions[kept]


def judge(
    result: PlanResult,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    checker: CollisionChecker,
    robot: RobotModel,
    *,
    time_limit: float,
    goal_tolerance: float,
    trajectory_check_time_step: float,
) -> Judgement:
    """Judges the result of a query with the checker of the evaluation.

    Args:
        result: The result of the query.
        q_start: Start configuration of the query [rad].
        q_goal: Goal configuration of the query [rad].
        checker: Collision checker of the evaluation for the scene, not that
            of the planner.
        robot: Robot whose limits apply.
        time_limit: Time limit of a query [s]; a planning time above it is
            not a success.
        goal_tolerance: Largest difference of any joint between an end of the
            path or of the motion and the configuration it should be at [rad].
        trajectory_check_time_step: Time between two samples in time of the
            timed trajectory [s], at which its limits are checked and, for
            information, its clearance.

    Returns:
        The verdicts and what the evaluation measured.
    """
    path_valid = path_is_valid(result.path, q_start, q_goal, checker, goal_tolerance)
    path_clearance = None
    if path_valid:
        path_clearance = _min_clearance(checker, checker.path_configurations(result.path))
    over_time_limit = result.planning_time > time_limit
    trajectory = result.trajectory
    if trajectory is None:
        return Judgement(
            path_valid=path_valid,
            over_time_limit=over_time_limit,
            path_min_clearance=path_clearance,
            trajectory_reaches_goal=None,
            trajectory_collision_free=None,
            trajectory_within_limits=None,
            trajectory_min_clearance=None,
            trajectory_free_in_time=None,
            trajectory_min_clearance_in_time=None,
            velocity_usage=None,
            acceleration_usage=None,
        )
    ends = (trajectory.position(0.0), trajectory.position(trajectory.duration))
    reaches_goal = bool(
        np.max(np.abs(ends[0] - q_start)) <= goal_tolerance
        and np.max(np.abs(ends[1] - q_goal)) <= goal_tolerance
    )
    # The samples of the spline are taken here from the spline of the motion, by the rule
    # of the recheck, not read from what the post-processing of the planner reports.
    on_spline = spline_configurations(trajectory.spline, checker.config.max_joint_step)
    in_time = motion_configurations(
        trajectory, trajectory_check_time_step, checker.config.max_joint_step
    )
    usage = limit_usage(trajectory, robot, trajectory_check_time_step)
    return Judgement(
        path_valid=path_valid,
        over_time_limit=over_time_limit,
        path_min_clearance=path_clearance,
        trajectory_reaches_goal=reaches_goal,
        trajectory_collision_free=all(checker.is_free(q) for q in on_spline),
        trajectory_within_limits=usage.within_limits,
        trajectory_min_clearance=_min_clearance(checker, on_spline),
        trajectory_free_in_time=all(checker.is_free(q) for q in in_time),
        trajectory_min_clearance_in_time=_min_clearance(checker, in_time),
        velocity_usage=usage.velocity,
        acceleration_usage=usage.acceleration,
    )


def record_of(
    result: PlanResult,
    judgement: Judgement,
    *,
    scene_seed: int,
    planner_seed: int,
    method: str,
    warmup: bool,
    wall_time: float,
) -> EvaluationRecord:
    """Gathers the outcome of a query into its record.

    Args:
        result: The result of the query.
        judgement: What the evaluation found about it.
        scene_seed: Seed of the scene.
        planner_seed: Seed of the query.
        method: The method that was measured.
        warmup: Whether the times of the query are left out of the statistics.
        wall_time: Wall-clock time of the whole call of the planner [s].

    Returns:
        The record.
    """
    processed = result.postprocessing
    trajectory = result.trajectory
    has_path = result.path is not None
    return EvaluationRecord(
        scene_seed=scene_seed,
        planner_seed=planner_seed,
        method=method,
        warmup=warmup,
        status=result.status.value,
        error=None,
        success=judgement.success,
        path_valid=judgement.path_valid,
        over_time_limit=judgement.over_time_limit,
        planning_time=result.planning_time,
        step_times=tuple((name, float(value)) for name, value in result.step_times.items()),
        scene_model_time=result.scene_model_time,
        wall_time=wall_time,
        spline_time=None if processed is None else processed.spline_time,
        time_parametrization_time=None
        if processed is None
        else processed.time_parametrization_time,
        iterations=result.iterations,
        waypoints=len(result.path) if has_path else None,
        path_length=path_length(result.path) if has_path else None,
        path_min_clearance=judgement.path_min_clearance,
        postprocessing_status=None if processed is None else processed.status.value,
        trajectory_reaches_goal=judgement.trajectory_reaches_goal,
        trajectory_collision_free=judgement.trajectory_collision_free,
        trajectory_within_limits=judgement.trajectory_within_limits,
        trajectory_valid=judgement.trajectory_valid,
        trajectory_min_clearance=judgement.trajectory_min_clearance,
        trajectory_free_in_time=judgement.trajectory_free_in_time,
        trajectory_min_clearance_in_time=judgement.trajectory_min_clearance_in_time,
        duration=None if trajectory is None else trajectory.duration,
        spline_refits=None if processed is None else processed.spline_refits,
        time_scale=None if trajectory is None else trajectory.time_scale,
        velocity_usage=judgement.velocity_usage,
        acceleration_usage=judgement.acceleration_usage,
        stage=result.details.get(_STAGE),
        repaired_stretches=result.details.get(_REPAIRED_STRETCHES),
        repaired_fraction=result.details.get(_REPAIRED_FRACTION),
        repair_iterations=result.details.get(_REPAIR_ITERATIONS),
        fallback_iterations=result.details.get(_FALLBACK_ITERATIONS),
        clock_cut=result.clock_cut,
    )


def unplanned_record(
    *,
    scene_seed: int,
    planner_seed: int,
    method: str,
    warmup: bool,
    status: str,
    error: str | None = None,
    wall_time: float = 0.0,
) -> EvaluationRecord:
    """The record of a query that has no result of a planner.

    Args:
        scene_seed: Seed of the scene.
        planner_seed: Seed of the query.
        method: The method that was measured.
        warmup: Whether the query is a warm-up query.
        status: ``NO_SCENE`` if the generator found no valid scene for the
            seed, ``ERROR`` if the planner raised an exception.
        error: The exception as text.
        wall_time: Wall-clock time until the planner raised [s].

    Returns:
        The record: a failure without times of its own and without a path.
    """
    return EvaluationRecord(
        scene_seed=scene_seed,
        planner_seed=planner_seed,
        method=method,
        warmup=warmup,
        status=status,
        error=error,
        success=False,
        path_valid=False,
        over_time_limit=False,
        planning_time=0.0,
        step_times=(),
        scene_model_time=0.0,
        wall_time=wall_time,
        spline_time=None,
        time_parametrization_time=None,
        iterations=0,
        waypoints=None,
        path_length=None,
        path_min_clearance=None,
        postprocessing_status=None,
        trajectory_reaches_goal=None,
        trajectory_collision_free=None,
        trajectory_within_limits=None,
        trajectory_valid=None,
        trajectory_min_clearance=None,
        trajectory_free_in_time=None,
        trajectory_min_clearance_in_time=None,
        duration=None,
        spline_refits=None,
        time_scale=None,
        velocity_usage=None,
        acceleration_usage=None,
    )


def run_benchmark(
    planner: Planner,
    scenes: Iterable[tuple[int, Scene | None]],
    log: QueryLog,
    *,
    evaluation: EvaluationConfig,
    robot_config: RobotConfig,
    collision: CollisionConfig,
    root: Path,
    time_limit: float,
    logger: logging.Logger | None = None,
    paths: PathStore | None = None,
) -> None:
    """Gives a planner one query per scene and writes every judged outcome to a log.

    The queries run one after the other. For every scene the evaluation
    builds its own collision model and checker from ``collision``; nothing of
    the planner is used to judge its result. An exception of the planner is
    logged and recorded as a failed query with the status ``ERROR``; the run
    goes on.

    Args:
        planner: The planner of the method.
        scenes: The scene of every scene seed, in the order of the run, or
            ``None`` for a seed without a valid scene.
        log: Log that takes the record of every query.
        evaluation: What is measured: the method, the seed of the queries,
            the number of warm-up queries and the tolerances of the judge.
            Warm-up queries are the first queries that reach the planner; a
            seed without a scene is not one of them.
        robot_config: Robot config.
        collision: Collision checker config of the evaluation.
        root: Directory that ``robot_config.mjcf_path`` is relative to.
        time_limit: Time limit of every query [s], handed to the planner as
            its time budget and applied by the judge.
        logger: Logger for the progress and for exceptions of the planner.
        paths: Store that keeps the path and the timed trajectory of every
            query, or ``None``; a query without a result is kept as one
            without a path.
    """
    report_every = max(1, evaluation.scene_count // _PROGRESS_REPORTS)
    planned = 0
    for index, (scene_seed, scene) in enumerate(scenes, start=1):
        identity = {
            "scene_seed": scene_seed,
            "planner_seed": evaluation.planner_seed,
            "method": evaluation.method,
        }
        if scene is None:
            log.append(unplanned_record(**identity, warmup=False, status=NO_SCENE))
            if paths is not None:
                paths.add(scene_seed, None)
            continue
        warmup = planned < evaluation.warmup_queries
        planned += 1
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        started = time.perf_counter()
        try:
            result = planner.plan(q_start, q_goal, scene, time_limit, seed=evaluation.planner_seed)
        # Whatever a planner raises is a failure of its method on this query, not of the run.
        except Exception as err:  # noqa: BLE001
            wall_time = time.perf_counter() - started
            if logger is not None:
                logger.exception("scene %d: the planner raised an exception", scene_seed)
            message = f"{type(err).__name__}: {err}"
            log.append(
                unplanned_record(
                    **identity, warmup=warmup, status=ERROR, error=message, wall_time=wall_time
                )
            )
            if paths is not None:
                paths.add(scene_seed, None)
            continue
        wall_time = time.perf_counter() - started
        # The model and the checker of the evaluation, built here and not taken from the planner.
        model = build_scene_model(robot_config, scene.obstacles, root)
        robot = RobotModel.from_model(model, robot_config)
        checker = CollisionChecker(model, robot, collision)
        judgement = judge(
            result,
            q_start,
            q_goal,
            checker,
            robot,
            time_limit=time_limit,
            goal_tolerance=evaluation.goal_tolerance,
            trajectory_check_time_step=evaluation.trajectory_check_time_step,
        )
        log.append(record_of(result, judgement, **identity, warmup=warmup, wall_time=wall_time))
        if paths is not None:
            paths.add(scene_seed, result)
        if logger is not None and index % report_every == 0:
            logger.info("%d of %d queries", index, evaluation.scene_count)


def summarize_evaluation(records: Iterable[EvaluationRecord]) -> dict[str, Any]:
    """Condenses the queries of a benchmark run into its metrics.

    Args:
        records: The records of all queries.

    Returns:
        JSON-serializable metrics:

        * ``queries``: their number, how many gave no scene, the counts of
          what the planner reported (``by_status``), how many raised an
          exception (``errors``), how many returned a valid path too late
          (``over_time_limit``), how many the clock may have cut short
          (``clock_cut``), the number of successes and the ``success_rate``
          over all scenes with a scene;
        * ``claimed_but_rejected``: queries for which the planner reported a
          success whose path the evaluation did not accept;
        * ``timed_queries``: the queries behind the timing statistics, which
          are all but the warm-up queries, and how many of them succeeded;
        * ``planning_time_s``: mean, median and 95th percentile of the time
          to the geometric path over the timed queries, successful or not;
          ``planning_time_solved_s`` over the successful ones;
        * ``step_time_s``: the same statistics for every step of the method
          by its name, over the timed successful queries;
        * ``spline_time_s``, ``time_parametrization_time_s`` and
          ``postprocessing_time_s`` for the two together, ``scene_model_time_s``
          and ``wall_time_s``, over the timed successful queries; the first
          three over those whose post-processing ran;
        * ``path_length_rad``, ``waypoints`` and ``path_min_clearance_m``
          (with its minimum) over the successful queries;
        * ``trajectory_duration_s``, ``trajectory_min_clearance_m`` and, for
          information, ``trajectory_min_clearance_in_time_m`` (both with
          their minimum) over the successful queries with a timed trajectory;
        * ``trajectories``: how many successful queries have a timed
          trajectory; how many of those the evaluation accepts (``valid``)
          and how many pass each of its three checks (``reach_goal``,
          ``collision_free``, ``within_limits``); for information, how many
          do not keep the margin at their samples in time
          (``not_free_in_time``) and how many of those pass the check of
          their spline (``not_free_in_time_only``); the counts of the
          post-processing outcomes; how many trajectories were slowed down
          to keep the limits; and the largest use of the velocity and
          acceleration limits;
        * ``repairs``, for a method that reports the stage of its queries
          (MoveFree-IL-Hybrid), else ``None``: over the queries for which the
          planner returned a result (warm-up queries included, queries
          without a scene and queries whose planner raised left out), how
          many ended in each stage (``by_stage``), how many ran
          the local repair (``repair_runs``, with their ``repair_share``) and
          how many of those it solved (``repaired``), how many ran the full
          fallback (``fallback_runs``, ``fallback_share``) and how many of those
          it solved (``fallback_successes``); over the successful queries the
          share of the length of the path that RRT-Connect planned
          (``repaired_fraction``: 0 for a candidate, 1 for the fallback), and
          over those solved by the repair that share and the number of
          repaired stretches (``repaired_fraction_of_repairs``,
          ``repaired_stretches``).

        Statistics are ``None`` where there is nothing to take them of.
    """
    ordered = sorted(records, key=lambda record: (record.scene_seed, record.planner_seed))
    with_scene = [record for record in ordered if record.status != NO_SCENE]
    solved = [record for record in with_scene if record.success]
    timed = [record for record in with_scene if not record.warmup]
    timed_solved = [record for record in timed if record.success]
    processed = [record for record in timed_solved if record.spline_time is not None]
    with_trajectory = [record for record in solved if record.duration is not None]
    steps = list(dict.fromkeys(name for record in timed_solved for name, _ in record.step_times))
    return {
        "queries": {
            "count": len(ordered),
            "no_scene": len(ordered) - len(with_scene),
            "by_status": _sorted_counts(collections.Counter(r.status for r in with_scene)),
            "errors": sum(record.status == ERROR for record in with_scene),
            "over_time_limit": sum(
                record.path_valid and record.over_time_limit for record in with_scene
            ),
            "clock_cut": sum(bool(record.clock_cut) for record in with_scene),
            "successes": len(solved),
            "success_rate": len(solved) / len(with_scene) if with_scene else None,
        },
        "claimed_but_rejected": sum(
            record.status == PlanStatus.SUCCESS.value and not record.path_valid
            for record in with_scene
        ),
        "timed_queries": {"count": len(timed), "successes": len(timed_solved)},
        "planning_time_s": _statistics([record.planning_time for record in timed]),
        "planning_time_solved_s": _statistics([record.planning_time for record in timed_solved]),
        "step_time_s": {
            step: _statistics([dict(record.step_times).get(step) for record in timed_solved])
            for step in steps
        },
        "spline_time_s": _statistics([record.spline_time for record in processed]),
        "time_parametrization_time_s": _statistics(
            [record.time_parametrization_time for record in processed]
        ),
        "postprocessing_time_s": _statistics(
            [record.spline_time + record.time_parametrization_time for record in processed]
        ),
        "scene_model_time_s": _statistics([record.scene_model_time for record in timed_solved]),
        "wall_time_s": _statistics([record.wall_time for record in timed_solved]),
        "path_length_rad": _statistics([record.path_length for record in solved]),
        "waypoints": _statistics([record.waypoints for record in solved]),
        "path_min_clearance_m": _statistics(
            [record.path_min_clearance for record in solved], with_minimum=True
        ),
        "trajectory_duration_s": _statistics([record.duration for record in with_trajectory]),
        "trajectory_min_clearance_m": _statistics(
            [record.trajectory_min_clearance for record in with_trajectory], with_minimum=True
        ),
        "trajectory_min_clearance_in_time_m": _statistics(
            [record.trajectory_min_clearance_in_time for record in with_trajectory],
            with_minimum=True,
        ),
        "trajectories": {
            "count": len(with_trajectory),
            "valid": sum(bool(record.trajectory_valid) for record in with_trajectory),
            "reach_goal": sum(bool(r.trajectory_reaches_goal) for r in with_trajectory),
            "collision_free": sum(bool(r.trajectory_collision_free) for r in with_trajectory),
            "within_limits": sum(bool(r.trajectory_within_limits) for r in with_trajectory),
            "not_free_in_time": sum(r.trajectory_free_in_time is False for r in with_trajectory),
            "not_free_in_time_only": sum(
                r.trajectory_free_in_time is False and bool(r.trajectory_collision_free)
                for r in with_trajectory
            ),
            "by_postprocessing_status": _sorted_counts(
                collections.Counter(
                    record.postprocessing_status
                    for record in solved
                    if record.postprocessing_status is not None
                )
            ),
            "slowed_down": sum(
                record.time_scale is not None and record.time_scale > 1.0
                for record in with_trajectory
            ),
            "max_velocity_usage": max(
                (r.velocity_usage for r in with_trajectory if r.velocity_usage is not None),
                default=None,
            ),
            "max_acceleration_usage": max(
                (r.acceleration_usage for r in with_trajectory if r.acceleration_usage is not None),
                default=None,
            ),
        },
        "repairs": _repairs([record for record in with_scene if record.stage is not None]),
    }


def _repairs(records: list[EvaluationRecord]) -> dict[str, Any] | None:
    """The frequency of local repairs and fallbacks and the fraction of the paths repaired."""
    if not records:
        return None
    stages = collections.Counter(record.stage for record in records)
    repair_runs = [record for record in records if record.stage in (_REPAIR, _FALLBACK)]
    fallback_runs = [record for record in records if record.stage == _FALLBACK]
    repaired = [record for record in records if record.stage == _REPAIR and record.success]
    return {
        "queries": len(records),
        "by_stage": {stage: stages[stage] for stage in _STAGES},
        "repair_runs": len(repair_runs),
        "repair_share": len(repair_runs) / len(records),
        "repaired": len(repaired),
        "fallback_runs": len(fallback_runs),
        "fallback_share": len(fallback_runs) / len(records),
        "fallback_successes": sum(record.success for record in fallback_runs),
        "repaired_fraction": _statistics(
            [record.repaired_fraction for record in records if record.success]
        ),
        "repaired_fraction_of_repairs": _statistics(
            [record.repaired_fraction for record in repaired]
        ),
        "repaired_stretches": _statistics([record.repaired_stretches for record in repaired]),
    }


def _min_clearance(checker: CollisionChecker, configurations: np.ndarray) -> float:
    """Smallest distance between the robot and the obstacles over some configurations [m]."""
    return float(min(checker.obstacle_clearance(q) for q in configurations))


def _statistics(
    values: Sequence[float | None], *, with_minimum: bool = False
) -> dict[str, float] | None:
    """Mean, median and 95th percentile of some values; ``None`` without any."""
    numbers = np.array([value for value in values if value is not None], dtype=float)
    if not len(numbers):
        return None
    statistics = {
        "mean": float(numbers.mean()),
        "median": float(np.median(numbers)),
        "p95": float(np.percentile(numbers, _P95)),
    }
    if with_minimum:
        statistics["min"] = float(numbers.min())
    return statistics


def _sorted_counts(counter: collections.Counter[str]) -> dict[str, int]:
    """Counts as a dictionary with sorted keys, independent of the order of the records."""
    return {key: counter[key] for key in sorted(counter)}
