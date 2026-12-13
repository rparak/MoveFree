"""Time parametrization of a spline with TOPP-RA, and the dense limit check.

TOPP-RA computes the fastest motion along a given geometric path that keeps
the velocity and acceleration limits of the robot (docs/SPEC.md, "Expert
pipeline and dataset", step 5). The result is time-optimal along that path, not globally.

TOPP-RA works on gridpoints along the path, here equally spaced ones and the
knots of the spline. It returns the path velocity at every gridpoint, and
between two gridpoints the path acceleration is constant (``Trajectory``). It
holds the limits at the gridpoints; between them a joint can exceed its
acceleration limit by a few percent. The joint accelerations jump at a
gridpoint and have a kink where the motion passes a knot of the spline, and
their largest values lie at such points. Three things are done about that:

* TOPP-RA plans for limits that are reduced by a margin from the config;
* every timed trajectory is checked densely against the full limits of the
  robot (``limit_usage``): at a fixed time step, at every gridpoint from both
  sides, and at every knot of the spline;
* a trajectory that still exceeds a limit is slowed down as a whole: stretching
  time by a factor divides every velocity by it and every acceleration by its
  square, so the factor that is needed follows from the check. It is slowed
  down to the reduced limits, so that what it needs between two samples of
  the check stays below the full ones. The motion stays on the same path and
  still starts and ends at rest; it is no longer time-optimal along it.

A trajectory that this module returns therefore does not exceed a velocity or
acceleration limit at any sample of its check. The joint positions do not
depend on the timing: they are checked exactly, by the extremes of the spline.

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import toppra
import toppra.algorithm
import toppra.constraint

from movefree.config.postprocessing import TimeParametrizationConfig
from movefree.optim.spline import BOUNDARY, PathSpline
from movefree.robots import RobotModel

_DISCRETIZATIONS = {
    "interpolation": toppra.constraint.DiscretizationType.Interpolation,
    "collocation": toppra.constraint.DiscretizationType.Collocation,
}
# The solver that TOPP-RA would pick by itself for these constraints; named here so
# that it does not announce its choice with every query.
_SOLVER = "seidel"
LIMIT_TOLERANCE = 1e-9
"""A limit counts as exceeded above ``1 + LIMIT_TOLERANCE`` times its value: 1,
up to the rounding of the division by the time scale."""

# Gridpoints and their path velocities are arrays of shape (n,) with at least two entries.
_MIN_GRIDPOINTS = 2
# The last gridpoint is the length of the spline, up to the rounding of a sum.
_END_TOLERANCE = 1e-12


class Trajectory:
    """A timed motion along a spline: configuration, velocity and acceleration over time.

    The motion is given by the velocity along the path at gridpoints of the
    path parameter; between two gridpoints the acceleration along the path is
    constant. The joint accelerations are continuous within such an interval
    and jump at a gridpoint.
    """

    def __init__(
        self,
        spline: PathSpline,
        gridpoints: np.ndarray,
        path_velocities: np.ndarray,
        time_scale: float = 1.0,
    ) -> None:
        """Builds the motion from its path velocities at the gridpoints.

        Args:
            spline: The geometric path.
            gridpoints: Path parameters from 0 to the length of the spline,
                strictly increasing, shape ``(n,)`` with ``n >= 2`` [rad].
            path_velocities: Velocity along the path at every gridpoint, not
                negative, shape ``(n,)`` [rad/s]. Two neighbours must not both
                be zero: the motion would never leave that interval.
            time_scale: Factor by which time is stretched, at least 1.

        Raises:
            ValueError: If the arrays do not have these properties.
        """
        gridpoints = np.asarray(gridpoints, dtype=float)
        path_velocities = np.asarray(path_velocities, dtype=float)
        if gridpoints.ndim != 1 or len(gridpoints) < _MIN_GRIDPOINTS:
            raise ValueError(f"expected at least two gridpoints, got shape {gridpoints.shape}")
        if path_velocities.shape != gridpoints.shape:
            raise ValueError(
                f"expected one path velocity per gridpoint, got {path_velocities.shape} "
                f"for {gridpoints.shape}"
            )
        steps = np.diff(gridpoints)
        if gridpoints[0] != 0.0 or not np.all(steps > 0.0):
            raise ValueError("the gridpoints must start at 0 and increase strictly")
        if not math.isclose(gridpoints[-1], spline.length, rel_tol=_END_TOLERANCE):
            raise ValueError("the gridpoints must end at the end of the spline")
        sums = path_velocities[:-1] + path_velocities[1:]
        if not (np.all(np.isfinite(path_velocities)) and np.all(path_velocities >= 0.0)):
            raise ValueError("the path velocities must be finite and not negative")
        if not np.all(sums > 0.0):
            raise ValueError("two neighbouring path velocities must not both be zero")
        if not (math.isfinite(time_scale) and time_scale >= 1.0):
            raise ValueError(f"time_scale must be finite and at least 1, got {time_scale}")
        self._spline = spline
        self._gridpoints = gridpoints
        self._path_velocities = path_velocities
        self._time_scale = time_scale
        # Constant acceleration along the path within an interval, and the time at which
        # every gridpoint is reached.
        self._path_accelerations = np.diff(path_velocities**2) / (2.0 * steps)
        self._grid_times = np.concatenate([[0.0], np.cumsum(2.0 * steps / sums)])

    @property
    def spline(self) -> PathSpline:
        """The geometric path of the motion."""
        return self._spline

    @property
    def gridpoints(self) -> np.ndarray:
        """Path parameters at which the path velocities are given, shape ``(n,)`` [rad]."""
        return self._gridpoints.copy()

    @property
    def path_velocities(self) -> np.ndarray:
        """Velocity along the path at every gridpoint, shape ``(n,)`` [rad/s].

        It is the velocity before the time scale, which divides it.
        """
        return self._path_velocities.copy()

    @property
    def duration(self) -> float:
        """Duration of the motion [s]."""
        return float(self._grid_times[-1]) * self._time_scale

    @property
    def time_scale(self) -> float:
        """Factor by which the motion was slowed down; 1 if it was not."""
        return self._time_scale

    @property
    def grid_times(self) -> np.ndarray:
        """Times at which the gridpoints are reached, shape ``(n,)`` [s]."""
        return self._grid_times * self._time_scale

    @property
    def knot_times(self) -> np.ndarray:
        """Times at which the motion passes the knots of its spline, shape ``(k,)`` [s]."""
        knots = self._spline.parameters
        interval = np.clip(
            np.searchsorted(self._gridpoints, knots, side="right") - 1,
            0,
            len(self._path_accelerations) - 1,
        )
        distance = knots - self._gridpoints[interval]
        start_speed = self._path_velocities[interval]
        # With a constant acceleration a from the speed v, a distance d is covered in
        # 2 d / (v + sqrt(v^2 + 2 a d)); the root is the speed at the knot.
        end_speed = np.sqrt(
            np.maximum(start_speed**2 + 2.0 * self._path_accelerations[interval] * distance, 0.0)
        )
        elapsed = np.divide(
            2.0 * distance,
            start_speed + end_speed,
            out=np.zeros_like(distance),
            where=start_speed + end_speed > 0.0,
        )
        return (self._grid_times[interval] + elapsed) * self._time_scale

    def slowed_down(self, factor: float) -> Trajectory:
        """The same motion with time stretched by a factor.

        Args:
            factor: Factor of at least 1 on top of the time scale it has.

        Returns:
            The slower motion: velocities divided by the factor,
            accelerations by its square.
        """
        if not (math.isfinite(factor) and factor >= 1.0):
            raise ValueError(f"factor must be finite and at least 1, got {factor}")
        return Trajectory(
            self._spline, self._gridpoints, self._path_velocities, self._time_scale * factor
        )

    def position(self, time: np.ndarray | float) -> np.ndarray:
        """Configuration at a time, or at an array of times, within ``[0, duration]`` [rad]."""
        parameter, _, _ = self._along_path(time, before=False)
        return self._spline(parameter)

    def velocity(self, time: np.ndarray | float) -> np.ndarray:
        """Joint velocities at a time, or at an array of times [rad/s]."""
        parameter, speed, _ = self._along_path(time, before=False)
        return self._spline(parameter, 1) * speed[..., None] / self._time_scale

    def acceleration(self, time: np.ndarray | float, *, before: bool = False) -> np.ndarray:
        """Joint accelerations at a time, or at an array of times [rad/s^2].

        Args:
            time: Time, or array of times, within ``[0, duration]`` [s].
            before: At a gridpoint the acceleration jumps. By default the
                value after the jump is returned; with ``before=True`` the
                value just before it.

        Returns:
            Shape ``(dof,)`` for a number and ``(m, dof)`` for an array.
        """
        parameter, speed, acceleration = self._along_path(time, before=before)
        joint = (
            self._spline(parameter, 2) * (speed**2)[..., None]
            + self._spline(parameter, 1) * acceleration[..., None]
        )
        return joint / self._time_scale**2

    def sample_times(self, time_step: float) -> np.ndarray:
        """Times from the start to the end of the motion, both included.

        Args:
            time_step: Largest time between two samples [s].

        Returns:
            Equally spaced times of shape ``(m,)`` [s].
        """
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f"time_step must be positive and finite, got {time_step}")
        return np.linspace(0.0, self.duration, max(1, math.ceil(self.duration / time_step)) + 1)

    def _along_path(
        self, time: np.ndarray | float, *, before: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Path parameter, velocity and acceleration along the path at unscaled times."""
        unscaled = np.asarray(time, dtype=float) / self._time_scale
        side = "left" if before else "right"
        interval = np.clip(
            np.searchsorted(self._grid_times, unscaled, side=side) - 1,
            0,
            len(self._path_accelerations) - 1,
        )
        elapsed = unscaled - self._grid_times[interval]
        acceleration = self._path_accelerations[interval]
        speed = self._path_velocities[interval] + acceleration * elapsed
        parameter = (
            self._gridpoints[interval]
            + self._path_velocities[interval] * elapsed
            + 0.5 * acceleration * elapsed**2
        )
        return np.clip(parameter, 0.0, self._spline.length), speed, acceleration


@dataclass(frozen=True)
class LimitUsage:
    """How much of the limits of the robot a trajectory uses at the samples of its check.

    Attributes:
        velocity: Largest joint velocity as a share of its limit.
        acceleration: Largest joint acceleration as a share of its limit.
        positions_within_limits: True if the path of the trajectory stays
            within the joint position limits everywhere, not only at samples.
    """

    velocity: float
    acceleration: float
    positions_within_limits: bool

    @property
    def within_limits(self) -> bool:
        """True if no limit is exceeded at any sample."""
        return (
            self.positions_within_limits
            and self.velocity <= 1.0 + LIMIT_TOLERANCE
            and self.acceleration <= 1.0 + LIMIT_TOLERANCE
        )


def limit_usage(trajectory: Trajectory, robot: RobotModel, time_step: float) -> LimitUsage:
    """Checks a timed trajectory densely against the limits of the robot.

    The trajectory is sampled at a fixed time step, at every gridpoint and at
    every knot of its spline. At a gridpoint the joint accelerations jump, so
    both the value before and the value after the jump are taken; at a knot
    they have a kink. Between such points they are smooth. The positions are
    those of the spline, whose extremes are computed exactly.

    Args:
        trajectory: The trajectory.
        robot: Robot whose position, velocity and acceleration limits apply.
        time_step: Largest time between two samples of the check [s].

    Returns:
        The largest shares of the velocity and acceleration limits that the
        trajectory uses, and whether its positions stay within their limits.
    """
    times = np.union1d(
        trajectory.sample_times(time_step),
        np.concatenate([trajectory.grid_times, trajectory.knot_times]),
    )
    lowest, highest = trajectory.spline.bounds()
    accelerations = np.concatenate(
        [trajectory.acceleration(times), trajectory.acceleration(times, before=True)]
    )
    return LimitUsage(
        velocity=float(np.max(np.abs(trajectory.velocity(times)) / robot.velocity_max)),
        acceleration=float(np.max(np.abs(accelerations) / robot.acceleration_max)),
        positions_within_limits=bool(
            np.all(lowest >= robot.position_lower) and np.all(highest <= robot.position_upper)
        ),
    )


def _gridpoints(spline: PathSpline, count: int) -> np.ndarray:
    """Gridpoints along a spline: equally spaced ones, and its knots.

    At a knot the curvature of the spline has a kink, and with it the joint
    accelerations. TOPP-RA holds the limits at its gridpoints, so every knot
    is made one. An equally spaced gridpoint that lies closer to a knot than
    half the spacing gives way to it.
    """
    even = np.linspace(0.0, spline.length, count)
    knots = spline.parameters
    spacing = spline.length / (count - 1)
    nearest = np.abs(even[:, None] - knots[None, :]).min(axis=1)
    return np.union1d(even[nearest >= spacing / 2.0], knots)


@dataclass(frozen=True, eq=False)
class TimedPath:
    """Outcome of the time parametrization of a spline.

    Attributes:
        trajectory: The timed trajectory, which keeps the limits of the robot
            at the samples of its check; ``None`` if TOPP-RA found no
            parametrization, the positions of the path leave their limits, or
            the trajectory still exceeds a limit after it was slowed down as
            often as the config allows.
        usage: How much of the limits the trajectory uses; ``None`` without one.
        planned_usage: The same for the trajectory as TOPP-RA planned it,
            before it was slowed down; equal to ``usage`` if it was not, and
            ``None`` if TOPP-RA found no parametrization.
    """

    trajectory: Trajectory | None
    usage: LimitUsage | None
    planned_usage: LimitUsage | None


def time_parametrize(
    spline: PathSpline, robot: RobotModel, config: TimeParametrizationConfig
) -> TimedPath:
    """Times a spline within the velocity and acceleration limits of a robot.

    The motion starts and ends at rest.

    Args:
        spline: The geometric path.
        robot: Robot whose limits apply.
        config: Parameters of TOPP-RA and of the limit check.

    Returns:
        The timed trajectory with its use of the limits, or an outcome
        without a trajectory.
    """
    reduced = 1.0 - config.limit_margin
    velocity_limits = reduced * np.column_stack([-robot.velocity_max, robot.velocity_max])
    acceleration_limits = reduced * np.column_stack(
        [-robot.acceleration_max, robot.acceleration_max]
    )
    gridpoints = _gridpoints(spline, config.gridpoints)
    # The same curve as the spline: the same knots and boundary condition.
    path = toppra.SplineInterpolator(spline.parameters, spline.knots, bc_type=BOUNDARY)
    instance = toppra.algorithm.TOPPRA(
        [
            toppra.constraint.JointVelocityConstraint(velocity_limits),
            toppra.constraint.JointAccelerationConstraint(
                acceleration_limits,
                discretization_scheme=_DISCRETIZATIONS[config.discretization],
            ),
        ],
        path,
        gridpoints=gridpoints,
        solver_wrapper=_SOLVER,
    )
    _, path_velocities, _ = instance.compute_parameterization(0.0, 0.0)
    # TOPP-RA returns no velocities for a path that it cannot time (seen with toppra
    # 0.6.3 for a path of almost no length), or values that are not numbers. A motion
    # that rests over a whole grid interval would never arrive.
    if (
        path_velocities is None
        or not np.all(np.isfinite(path_velocities))
        or np.any(path_velocities[:-1] + path_velocities[1:] <= 0.0)
    ):
        return TimedPath(trajectory=None, usage=None, planned_usage=None)
    planned = Trajectory(spline, gridpoints, path_velocities)
    planned_usage = limit_usage(planned, robot, config.check_time_step)
    if not planned_usage.positions_within_limits:
        return TimedPath(trajectory=None, usage=None, planned_usage=planned_usage)
    trajectory, usage = planned, planned_usage
    for _ in range(config.max_slow_downs):
        if usage.within_limits:
            return TimedPath(trajectory=trajectory, usage=usage, planned_usage=planned_usage)
        # Stretching time by a factor divides velocities by it and accelerations by its
        # square. The trajectory is slowed down to the reduced limits that TOPP-RA planned
        # for. The slower trajectory is sampled at other times, so it is checked again;
        # its positions are those of the same spline.
        trajectory = trajectory.slowed_down(
            max(usage.velocity / reduced, math.sqrt(usage.acceleration / reduced))
        )
        usage = limit_usage(trajectory, robot, config.check_time_step)
    if usage.within_limits:
        return TimedPath(trajectory=trajectory, usage=usage, planned_usage=planned_usage)
    return TimedPath(trajectory=None, usage=None, planned_usage=planned_usage)
