"""The benchmark: one query per scene, judged apart from the planner, and its metrics.

Every compared method is measured in the same way (docs/PROJECT.md,
"Evaluation"): a planner with the shared interface
``plan(q_start, q_goal, scene, time_budget, seed=...)`` gets one query per
scene with the same time limit, and its result is judged here, not by the
planner:

* a query **succeeds** if it returns a path that starts at the start, reaches
  the goal and whose straight segments the collision checker of the
  evaluation accepts;
* its **trajectory is valid** if every configuration of the timed motion is
  accepted by the same checker and the motion keeps the velocity and
  acceleration limits of the robot.

Timing follows the protocol of docs/PROJECT.md: the queries run one after the
other in one process, times are wall-clock times per query, and the first
queries of a run are left out of the timing statistics. The planning time is
the time to the geometric path; the time of the post-processing, which is the
same work for every method, is reported apart from it, and every step has its
own time.

Units: angles in radians, lengths in meters, time in seconds.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from movefree.bench.survey import NO_SCENE
from movefree.collision import CollisionChecker
from movefree.optim import limit_usage, spline_configurations
from movefree.planning import PlanResult, PlanStatus, path_length
from movefree.robots import RobotModel
from movefree.scenes import Scene

_P95 = 95.0
# A path is an array of shape (n, dof) with at least two waypoints.
_PATH_NDIM = 2
_MIN_WAYPOINTS = 2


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
class EvaluationRecord:
    """Outcome of one benchmark query: a line of ``queries.jsonl``.

    Attributes:
        scene_seed: Seed of the scene.
        planner_seed: Seed of the query.
        method: The method that was measured.
        warmup: True for a query at the start of the run whose times are left
            out of the timing statistics.
        status: What the planner reported: a value of ``PlanStatus``, or
            ``NO_SCENE`` if the generator found no valid scene for the seed.
        success: True if the evaluation accepts the path of the query: it
            starts at the start, reaches the goal and is collision-free.
        planning_time: Wall-clock time to the geometric path [s].
        search_time: Time of the search [s].
        shortcut_time: Time of shortcut and prune [s].
        spline_time: Time of fitting and rechecking the spline [s].
        time_parametrization_time: Time of TOPP-RA and the limit check [s].
        iterations: Number of samples the search used.
        waypoints: Number of waypoints of the path; ``None`` without a path.
        path_length: Length of the path in joint space [rad].
        min_clearance: Smallest obstacle clearance along the path [m].
        postprocessing_status: Outcome of the post-processing, a value of
            ``PostProcessStatus``; ``None`` if it did not run.
        trajectory_valid: Whether the evaluation accepts the timed
            trajectory; ``None`` without one.
        duration: Duration of the timed trajectory [s]; ``None`` without one.
        spline_refits: Number of times the spline was fitted again.
        time_scale: Factor by which the trajectory was slowed down to keep
            the limits; 1 if it was not.
        velocity_usage: Largest joint velocity of the trajectory as a share
            of its limit.
        acceleration_usage: Largest joint acceleration as a share of its limit.
    """

    scene_seed: int
    planner_seed: int
    method: str
    warmup: bool
    status: str
    success: bool
    planning_time: float
    search_time: float
    shortcut_time: float
    spline_time: float
    time_parametrization_time: float
    iterations: int
    waypoints: int | None
    path_length: float | None
    min_clearance: float | None
    postprocessing_status: str | None
    trajectory_valid: bool | None
    duration: float | None
    spline_refits: int | None
    time_scale: float | None
    velocity_usage: float | None
    acceleration_usage: float | None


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
    return all(
        checker.is_segment_free(start, end)
        for start, end in zip(waypoints[:-1], waypoints[1:], strict=True)
    )


def trajectory_is_valid(
    result: PlanResult,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    checker: CollisionChecker,
    robot: RobotModel,
    goal_tolerance: float,
    check_time_step: float,
) -> bool | None:
    """Judges the timed trajectory of a query.

    Args:
        result: The result of the query.
        q_start: Start configuration of the query [rad].
        q_goal: Goal configuration of the query [rad].
        checker: Collision checker of the evaluation for the scene.
        robot: Robot whose velocity and acceleration limits apply.
        goal_tolerance: Largest difference of any joint between an end of the
            motion and the configuration it should be at [rad].
        check_time_step: Time step of the check against the limits [s].

    Returns:
        ``None`` if the result has no trajectory. Otherwise True if the
        motion starts at the start and ends at the goal, every configuration
        of its spline is collision-free at the joint step of the checker, and
        it keeps the position, velocity and acceleration limits of the robot.
    """
    if result.trajectory is None or result.postprocessing is None:
        return None
    spline = result.postprocessing.spline
    if spline is None:
        return False
    trajectory = result.trajectory
    ends = (trajectory.position(0.0), trajectory.position(trajectory.duration))
    if (
        np.max(np.abs(ends[0] - q_start)) > goal_tolerance
        or np.max(np.abs(ends[1] - q_goal)) > goal_tolerance
    ):
        return False
    configurations = spline_configurations(spline, checker.config.max_joint_step)
    if not all(checker.is_free(q) for q in configurations):
        return False
    return limit_usage(trajectory, robot, check_time_step).within_limits


def record_of(
    result: PlanResult,
    *,
    scene_seed: int,
    planner_seed: int,
    method: str,
    warmup: bool,
    success: bool,
    trajectory_valid: bool | None,
) -> EvaluationRecord:
    """Gathers the outcome of a query into its record.

    Args:
        result: The result of the query.
        scene_seed: Seed of the scene.
        planner_seed: Seed of the query.
        method: The method that was measured.
        warmup: Whether the times of the query are left out of the statistics.
        success: Verdict of the evaluation on the path.
        trajectory_valid: Verdict of the evaluation on the trajectory.

    Returns:
        The record.
    """
    processed = result.postprocessing
    usage = None if processed is None else processed.usage
    has_path = result.path is not None
    return EvaluationRecord(
        scene_seed=scene_seed,
        planner_seed=planner_seed,
        method=method,
        warmup=warmup,
        status=result.status.value,
        success=success,
        planning_time=result.planning_time,
        search_time=result.step_times.search,
        shortcut_time=result.step_times.shortcut_and_prune,
        spline_time=result.step_times.spline,
        time_parametrization_time=result.step_times.time_parametrization,
        iterations=result.iterations,
        waypoints=len(result.path) if has_path else None,
        path_length=path_length(result.path) if has_path else None,
        min_clearance=result.min_clearance,
        postprocessing_status=None if processed is None else processed.status.value,
        trajectory_valid=trajectory_valid,
        duration=result.duration,
        spline_refits=None if processed is None else processed.spline_refits,
        time_scale=None if result.trajectory is None else result.trajectory.time_scale,
        velocity_usage=None if usage is None else usage.velocity,
        acceleration_usage=None if usage is None else usage.acceleration,
    )


def no_scene_record(
    *, scene_seed: int, planner_seed: int, method: str, warmup: bool
) -> EvaluationRecord:
    """The record of a scene seed for which the generator found no valid scene."""
    return EvaluationRecord(
        scene_seed=scene_seed,
        planner_seed=planner_seed,
        method=method,
        warmup=warmup,
        status=NO_SCENE,
        success=False,
        planning_time=0.0,
        search_time=0.0,
        shortcut_time=0.0,
        spline_time=0.0,
        time_parametrization_time=0.0,
        iterations=0,
        waypoints=None,
        path_length=None,
        min_clearance=None,
        postprocessing_status=None,
        trajectory_valid=None,
        duration=None,
        spline_refits=None,
        time_scale=None,
        velocity_usage=None,
        acceleration_usage=None,
    )


def summarize_evaluation(records: Iterable[EvaluationRecord]) -> dict[str, Any]:
    """Condenses the queries of a benchmark run into its metrics.

    Args:
        records: The records of all queries.

    Returns:
        JSON-serializable metrics:

        * ``queries``: their number, how many gave no scene, the counts of
          what the planner reported (``by_status``), the number of successes
          and the ``success_rate`` over all scenes with a scene;
        * ``claimed_but_rejected``: queries for which the planner reported a
          success that the evaluation did not accept;
        * ``timed_queries``: the queries behind the timing statistics, which
          are all but the warm-up queries, and how many of them succeeded;
        * ``planning_time_s``: mean, median and 95th percentile of the time
          to the geometric path over the timed queries, successful or not;
          ``planning_time_solved_s`` over the successful ones;
        * ``step_time_s``: the same statistics for the search, shortcut and
          prune, the spline and the time parametrization, and
          ``postprocessing_time_s`` for the last two together, over the timed
          successful queries;
        * ``path_length_rad``, ``waypoints``, ``min_clearance_m`` (with its
          minimum) and ``trajectory_duration_s`` over the successful queries;
        * ``trajectories``: how many successful queries have a timed
          trajectory, how many of those the evaluation accepts, the counts of
          the post-processing outcomes, how many trajectories were slowed
          down to keep the limits, and the largest use of the velocity and
          acceleration limits.

        Statistics are ``None`` where there is nothing to take them of.
    """
    ordered = sorted(records, key=lambda record: (record.scene_seed, record.planner_seed))
    with_scene = [record for record in ordered if record.status != NO_SCENE]
    solved = [record for record in with_scene if record.success]
    timed = [record for record in with_scene if not record.warmup]
    timed_solved = [record for record in timed if record.success]
    with_trajectory = [record for record in solved if record.duration is not None]
    return {
        "queries": {
            "count": len(ordered),
            "no_scene": len(ordered) - len(with_scene),
            "by_status": _sorted_counts(collections.Counter(r.status for r in with_scene)),
            "successes": len(solved),
            "success_rate": len(solved) / len(with_scene) if with_scene else None,
        },
        "claimed_but_rejected": sum(
            record.status == PlanStatus.SUCCESS.value and not record.success
            for record in with_scene
        ),
        "timed_queries": {"count": len(timed), "successes": len(timed_solved)},
        "planning_time_s": _statistics([record.planning_time for record in timed]),
        "planning_time_solved_s": _statistics([record.planning_time for record in timed_solved]),
        "step_time_s": {
            "search": _statistics([record.search_time for record in timed_solved]),
            "shortcut_and_prune": _statistics([record.shortcut_time for record in timed_solved]),
            "spline": _statistics([record.spline_time for record in timed_solved]),
            "time_parametrization": _statistics(
                [record.time_parametrization_time for record in timed_solved]
            ),
        },
        "postprocessing_time_s": _statistics(
            [record.spline_time + record.time_parametrization_time for record in timed_solved]
        ),
        "path_length_rad": _statistics([record.path_length for record in solved]),
        "waypoints": _statistics([record.waypoints for record in solved]),
        "min_clearance_m": _statistics(
            [record.min_clearance for record in solved], with_minimum=True
        ),
        "trajectory_duration_s": _statistics([record.duration for record in with_trajectory]),
        "trajectories": {
            "count": len(with_trajectory),
            "valid": sum(bool(record.trajectory_valid) for record in with_trajectory),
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
    }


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
