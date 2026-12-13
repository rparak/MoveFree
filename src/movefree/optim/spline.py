"""Cubic spline through the waypoints of a path, with a collision recheck.

A path after shortcut and prune has a corner at every waypoint. The spline
replaces it by a curve with a continuous velocity and acceleration, which a
time parametrization can follow without stopping (docs/SPEC.md, "Expert
pipeline and dataset", step 4).

The spline does not lie on the path, so it is rechecked by the shared
collision checker, in steps of at most the joint step of the checker. Where it
comes closer to something than the safety margin, or leaves the joint limits,
a waypoint is added near the middle of that stretch of the path and the spline
is fitted again. Every waypoint lies on the path, which is collision-free, so
the spline is pulled toward it round by round. An added waypoint is one of the
configurations at which the checker samples the path, where there is one: the
check of the path found exactly those free.

Units: angles in radians. The path parameter of a spline is the length along
the path in joint space [rad].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from movefree.collision import CollisionChecker
from movefree.config.postprocessing import SplineConfig

BOUNDARY = "natural"
"""Boundary condition of the spline: no curvature at its two ends."""

# A path is an array of shape (n, dof) with at least two waypoints.
_PATH_NDIM = 2
_MIN_WAYPOINTS = 2
# Samples of a stretch between two knots are doubled until neighbours are close enough.
_REFINEMENT = 2


class PathWithoutLengthError(ValueError):
    """Raised for a path whose start and goal are the same configuration."""


@dataclass(frozen=True, eq=False)
class PathSpline:
    """A cubic spline in joint space, parametrized by the length along its path.

    Attributes:
        parameters: Path parameter of every knot, strictly increasing from 0,
            shape ``(k,)`` [rad].
        knots: The configurations that the spline passes through, shape
            ``(k, dof)`` [rad].
    """

    parameters: np.ndarray
    knots: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.knots.ndim != _PATH_NDIM
            or len(self.knots) < _MIN_WAYPOINTS
            or self.parameters.shape != (len(self.knots),)
        ):
            raise ValueError(
                f"expected knots of shape (k, dof) with k >= {_MIN_WAYPOINTS} and as many "
                f"parameters, got {self.knots.shape} and {self.parameters.shape}"
            )
        if self.parameters[0] != 0.0 or not np.all(np.diff(self.parameters) > 0.0):
            raise ValueError("the parameters must start at 0 and increase strictly")
        object.__setattr__(
            self, "_curve", CubicSpline(self.parameters, self.knots, bc_type=BOUNDARY)
        )

    @property
    def length(self) -> float:
        """The path parameter at the end of the spline [rad]."""
        return float(self.parameters[-1])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The smallest and the largest value of every joint along the spline.

        They are exact up to rounding, not sampled: a joint of a cubic spline
        is extreme at a knot or where its first derivative vanishes.

        Returns:
            The lower and the upper bounds, each of shape ``(dof,)`` [rad].
        """
        lower, upper = self.knots.min(axis=0), self.knots.max(axis=0)
        turning_points = self._curve.derivative().roots(discontinuity=False, extrapolate=False)
        for joint, parameters in enumerate(turning_points):
            # A joint that rests over a stretch has no single turning point there.
            parameters = parameters[np.isfinite(parameters)]
            if len(parameters):
                values = self._curve(parameters)[:, joint]
                lower[joint] = min(lower[joint], values.min())
                upper[joint] = max(upper[joint], values.max())
        return lower, upper

    def __call__(self, parameter: np.ndarray | float, order: int = 0) -> np.ndarray:
        """Evaluates the spline or one of its derivatives.

        Args:
            parameter: Path parameter, a number or an array of shape ``(m,)``,
                within ``[0, length]`` [rad].
            order: 0 for the configuration, 1 or 2 for its first or second
                derivative with respect to the path parameter.

        Returns:
            Shape ``(dof,)`` for a number and ``(m, dof)`` for an array.
        """
        return self._curve(parameter, order)


@dataclass(frozen=True, eq=False)
class SplineFit:
    """Outcome of fitting a spline to a path.

    Attributes:
        spline: The spline, which the collision checker accepts; ``None`` if
            no such spline was found within the allowed rounds.
        rounds: Number of times the spline was fitted again with more waypoints.
        knot_count: Number of knots of the last spline that was fitted.
    """

    spline: PathSpline | None
    rounds: int
    knot_count: int


def fit_spline(path: np.ndarray, checker: CollisionChecker, config: SplineConfig) -> SplineFit:
    """Fits a collision-free cubic spline through the waypoints of a path.

    Args:
        path: Waypoints of shape ``(n, dof)`` with ``n >= 2`` [rad], whose
            straight segments the checker accepts. Waypoints that repeat
            their predecessor, or lie closer to it than
            ``config.min_waypoint_distance``, are left out; the start and the
            goal are always kept.
        checker: Collision checker of the scene; the spline is sampled so
            that no joint moves more than its joint step between two samples.
        config: Parameters of the spline.

    Returns:
        The fit. Its spline passes through every waypoint of the path and
        through those that were added on the path, and every sample of it is
        within the joint limits and keeps the safety margin of the checker.
        If the allowed rounds do not give such a spline, a knot on the path
        is itself refused by the checker, or a stretch that fails is too short
        for another knot, the fit has none: a spline in collision is never
        returned.

    Raises:
        PathWithoutLengthError: If the start and the goal of the path are the
            only waypoints left and lie closer together than
            ``config.min_waypoint_distance``.
        ValueError: If the path has the wrong shape or values that are not finite.
    """
    waypoints = np.asarray(path, dtype=float)
    if waypoints.ndim != _PATH_NDIM or len(waypoints) < _MIN_WAYPOINTS:
        raise ValueError(
            f"expected a path of shape (n, dof) with n >= {_MIN_WAYPOINTS}, got {waypoints.shape}"
        )
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("the path has values that are not finite")
    waypoints = _distinct_waypoints(waypoints, config.min_waypoint_distance)
    if len(waypoints) < _MIN_WAYPOINTS:
        raise PathWithoutLengthError(
            "the path has no length: its waypoints lie within "
            f"{config.min_waypoint_distance} rad of each other"
        )

    # Where the waypoints lie along the path; knots are added between them.
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))])
    checked = _checked_parameters(waypoints, along, checker)
    parameters = along.copy()
    step = checker.config.max_joint_step
    for rounds in range(config.max_refit_rounds + 1):
        knots = np.column_stack(
            [
                np.interp(parameters, along, waypoints[:, joint])
                for joint in range(waypoints.shape[1])
            ]
        )
        # Every spline passes through its knots. A knot that the checker refuses, because
        # the path itself is not free there, cannot be mended by more knots.
        if not all(checker.is_free(knot) for knot in knots):
            return SplineFit(spline=None, rounds=rounds, knot_count=len(parameters))
        spline = PathSpline(parameters=parameters, knots=knots)
        failed = _failed_stretches(spline, checker, step)
        if not failed.any():
            return SplineFit(spline=spline, rounds=rounds, knot_count=len(parameters))
        if rounds < config.max_refit_rounds:
            added = [
                _knot_between(start, end, checked, config.min_waypoint_distance)
                for start, end in zip(parameters[:-1][failed], parameters[1:][failed], strict=True)
            ]
            if any(parameter is None for parameter in added):
                return SplineFit(spline=None, rounds=rounds, knot_count=len(parameters))
            parameters = np.sort(np.concatenate([parameters, added]))
    return SplineFit(spline=None, rounds=config.max_refit_rounds, knot_count=len(parameters))


def spline_configurations(spline: PathSpline, max_joint_step: float) -> np.ndarray:
    """Samples a spline densely enough to check it.

    Args:
        spline: The spline.
        max_joint_step: Largest change of any joint between two samples [rad].

    Returns:
        Configurations of shape ``(m, dof)`` from the start of the spline to
        its end, both included, in which no joint changes by more than
        ``max_joint_step`` between neighbours.
    """
    pieces = [
        _stretch_configurations(spline, index, max_joint_step)[:-1]
        for index in range(len(spline.parameters) - 1)
    ]
    return np.concatenate([*pieces, spline.knots[-1:]])


def _distinct_waypoints(waypoints: np.ndarray, min_distance: float) -> np.ndarray:
    """Leaves out waypoints that are closer than a distance to the one kept before them.

    The start and the goal are always kept: waypoints too close to the goal
    give way to it. If the goal itself is that close to the start, only the
    start is left.
    """
    last = len(waypoints) - 1

    def close(first: int, second: int) -> bool:
        return bool(np.linalg.norm(waypoints[first] - waypoints[second]) < min_distance)

    kept = [0]
    for index in range(1, last):
        if not close(index, kept[-1]):
            kept.append(index)
    while len(kept) > 1 and close(last, kept[-1]):
        kept.pop()
    if not close(last, kept[-1]):
        kept.append(last)
    return waypoints[kept]


def _checked_parameters(
    waypoints: np.ndarray, along: np.ndarray, checker: CollisionChecker
) -> np.ndarray:
    """Path parameters of the configurations at which the checker samples a path."""
    pieces = [along[:1]]
    for index, (start, end) in enumerate(zip(waypoints[:-1], waypoints[1:], strict=True)):
        samples = checker.segment_configurations(start, end)
        pieces.append(along[index] + np.linalg.norm(samples[1:] - start, axis=1))
    return np.concatenate(pieces)


def _knot_between(
    start: float, end: float, checked: np.ndarray, min_distance: float
) -> float | None:
    """Path parameter of a new knot on the stretch between two knots.

    The sample of the checker that is nearest to the middle of the stretch,
    since the check of the path found it free; the middle itself if the
    stretch holds no sample. ``None`` if a knot would lie closer than the
    smallest distance to an end of the stretch.
    """
    middle = (start + end) / 2.0
    inside = checked[(checked >= start + min_distance) & (checked <= end - min_distance)]
    if len(inside):
        return float(inside[np.argmin(np.abs(inside - middle))])
    return middle if middle - start >= min_distance else None


def _stretch_configurations(spline: PathSpline, index: int, max_joint_step: float) -> np.ndarray:
    """Samples the stretch between two knots of a spline, both knots included."""
    start, end = spline.parameters[index], spline.parameters[index + 1]
    change = float(np.max(np.abs(spline.knots[index + 1] - spline.knots[index])))
    count = max(1, math.ceil(change / max_joint_step))
    while True:
        samples = spline(np.linspace(start, end, count + 1))
        if np.max(np.abs(np.diff(samples, axis=0))) <= max_joint_step:
            return samples
        count *= _REFINEMENT


def _failed_stretches(
    spline: PathSpline, checker: CollisionChecker, max_joint_step: float
) -> np.ndarray:
    """Tells for every stretch between two knots whether a sample of it is not free."""
    failed = np.zeros(len(spline.parameters) - 1, dtype=bool)
    for index in range(len(failed)):
        samples = _stretch_configurations(spline, index, max_joint_step)
        failed[index] = not all(checker.is_free(q) for q in samples)
    return failed
