"""Cubic spline through the waypoints of a path, with a collision recheck.

A path after shortcut and prune has a corner at every waypoint. The spline
replaces it by a curve with a continuous velocity and acceleration, which a
time parametrization can follow without stopping (docs/PROJECT.md, expert
pipeline, step 4).

The spline does not lie on the path, so it is rechecked by the shared
collision checker, in steps of at most the joint step of the checker. Where it
comes closer to something than the safety margin, or leaves the joint limits,
a waypoint is added in the middle of that stretch of the path and the spline
is fitted again. Every waypoint lies on the path, which is collision-free, so
the spline is pulled toward it round by round.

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
            their predecessor are left out.
        checker: Collision checker of the scene; the spline is sampled so
            that no joint moves more than its joint step between two samples.
        config: Parameters of the spline.

    Returns:
        The fit. Its spline passes through every waypoint of the path and
        through those that were added on the path, and every sample of it is
        within the joint limits and keeps the safety margin of the checker.
        If the allowed rounds do not give such a spline, or a knot on the path
        is itself refused by the checker, the fit has none: a spline in
        collision is never returned.

    Raises:
        ValueError: If the path has the wrong shape or values that are not
            finite, or fewer than two different waypoints.
    """
    waypoints = np.asarray(path, dtype=float)
    if waypoints.ndim != _PATH_NDIM or len(waypoints) < _MIN_WAYPOINTS:
        raise ValueError(
            f"expected a path of shape (n, dof) with n >= {_MIN_WAYPOINTS}, got {waypoints.shape}"
        )
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("the path has values that are not finite")
    different = np.concatenate([[True], np.any(np.diff(waypoints, axis=0) != 0.0, axis=1)])
    waypoints = waypoints[different]
    if len(waypoints) < _MIN_WAYPOINTS:
        raise ValueError("the path has no length: all its waypoints are the same")

    # Where the waypoints lie along the path; knots are added between them.
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))])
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
        # the path itself is not free there or only just keeps the margin between the
        # samples of its own check, cannot be mended by more knots.
        if not all(checker.is_free(knot) for knot in knots):
            return SplineFit(spline=None, rounds=rounds, knot_count=len(parameters))
        spline = PathSpline(parameters=parameters, knots=knots)
        failed = _failed_stretches(spline, checker, step)
        if not failed.any():
            return SplineFit(spline=spline, rounds=rounds, knot_count=len(parameters))
        if rounds < config.max_refit_rounds:
            middles = (parameters[:-1][failed] + parameters[1:][failed]) / 2.0
            parameters = np.sort(np.concatenate([parameters, middles]))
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
