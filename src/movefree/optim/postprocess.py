"""The post-processing that every compared method applies to its geometric path.

A path of straight joint-space segments becomes a timed trajectory in two
steps (docs/SPEC.md, "Expert pipeline and dataset", steps 4 and 5): a cubic
spline that the shared collision checker accepts, and a time parametrization
within the velocity and acceleration limits of the robot. RRT-Connect,
MoveFree-IL and MoveFree-IL-Hybrid call the same function, so their trajectories can be compared.

If a step fails, the outcome says which one and holds no trajectory. The
geometric path is not changed by any of this: it stays the collision-free
result of the planner.

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass

import numpy as np

from movefree.collision import CollisionChecker
from movefree.config.postprocessing import PostProcessingConfig
from movefree.optim.spline import PathSpline, PathWithoutLengthError, fit_spline
from movefree.optim.timing import LimitUsage, Trajectory, time_parametrize
from movefree.robots import RobotModel


class PostProcessStatus(enum.Enum):
    """Outcome of the post-processing of a path."""

    SUCCESS = "success"
    """The path has a spline and a timed trajectory within the limits."""

    NO_SPLINE = "no_spline"
    """No spline was found that keeps the safety margin and the joint limits."""

    NOT_TIMED = "not_timed"
    """The spline has no time parametrization within the limits."""

    NO_MOTION = "no_motion"
    """The path has no length: its start is its goal, and there is nothing to time."""


@dataclass(frozen=True, eq=False)
class PostProcessResult:
    """Outcome of the post-processing of one path.

    Attributes:
        status: Which step succeeded or failed.
        spline: The spline through the path; ``None`` if none was found.
        trajectory: The timed trajectory; ``None`` unless the status is
            ``SUCCESS``.
        spline_time: Wall-clock time of fitting and rechecking the spline [s].
        time_parametrization_time: Wall-clock time of TOPP-RA and of the
            limit check [s]; 0 if the step did not run.
        spline_refits: Number of times the spline was fitted again with more
            waypoints.
        usage: How much of the limits of the robot the trajectory uses;
            ``None`` without a trajectory.
        planned_usage: The same for the trajectory as TOPP-RA returned it,
            before it was slowed down to the limits; ``None`` if TOPP-RA
            returned none.
    """

    status: PostProcessStatus
    spline: PathSpline | None
    trajectory: Trajectory | None
    spline_time: float
    time_parametrization_time: float
    spline_refits: int
    usage: LimitUsage | None
    planned_usage: LimitUsage | None

    @property
    def duration(self) -> float | None:
        """Duration of the timed trajectory [s]; ``None`` without one."""
        return None if self.trajectory is None else self.trajectory.duration


def postprocess(
    path: np.ndarray,
    checker: CollisionChecker,
    robot: RobotModel,
    config: PostProcessingConfig,
) -> PostProcessResult:
    """Turns a geometric path into a timed trajectory.

    Args:
        path: Waypoints of shape ``(n, dof)`` with ``n >= 2`` [rad], whose
            straight segments the checker accepts.
        checker: Collision checker of the scene, which rechecks the spline.
        robot: Robot whose position, velocity and acceleration limits apply.
        config: Parameters of the spline and of the time parametrization.

    Returns:
        The outcome with the spline, the trajectory and the time of each step.

    Raises:
        ValueError: If the path has the wrong shape or values that are not finite.
    """
    started = time.perf_counter()
    try:
        fit = fit_spline(path, checker, config.spline)
    except PathWithoutLengthError:
        fit = None
    spline_time = time.perf_counter() - started
    if fit is None or fit.spline is None:
        return PostProcessResult(
            status=PostProcessStatus.NO_MOTION if fit is None else PostProcessStatus.NO_SPLINE,
            spline=None,
            trajectory=None,
            spline_time=spline_time,
            time_parametrization_time=0.0,
            spline_refits=0 if fit is None else fit.rounds,
            usage=None,
            planned_usage=None,
        )
    started = time.perf_counter()
    timed = time_parametrize(fit.spline, robot, config.time_parametrization)
    timing_time = time.perf_counter() - started
    return PostProcessResult(
        status=PostProcessStatus.NOT_TIMED
        if timed.trajectory is None
        else PostProcessStatus.SUCCESS,
        spline=fit.spline,
        trajectory=timed.trajectory,
        spline_time=spline_time,
        time_parametrization_time=timing_time,
        spline_refits=fit.rounds,
        usage=timed.usage,
        planned_usage=timed.planned_usage,
    )
