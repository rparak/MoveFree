"""Configuration schema of the post-processing (``configs/planners/postprocessing.yaml``).

Every compared method hands its geometric path to the same post-processing: a
cubic spline that is rechecked for collisions, and a time parametrization
within the velocity and acceleration limits of the robot (docs/PROJECT.md,
expert pipeline, steps 4 and 5). Its parameters therefore have a config of
their own, apart from those of any one planner.

Units: time in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

# The first and the last gridpoint are the two ends of the path.
_MIN_GRIDPOINTS = 2


@dataclass(frozen=True)
class SplineConfig:
    """Parameters of the cubic spline with its collision recheck.

    Attributes:
        max_refit_rounds: How often the spline is fitted again with more
            waypoints after its recheck found it in collision or outside the
            joint limits. Each round adds a waypoint in the middle of every
            stretch of the path on which the spline failed. After the last
            round a spline that still fails is given up.
    """

    max_refit_rounds: int

    def __post_init__(self) -> None:
        if self.max_refit_rounds < 0:
            raise ValueError(f"max_refit_rounds must not be negative, got {self.max_refit_rounds}")


@dataclass(frozen=True)
class TimeParametrizationConfig:
    """Parameters of the time parametrization with TOPP-RA and of its limit check.

    Attributes:
        discretization: How TOPP-RA holds the acceleration limit between two
            gridpoints. ``interpolation`` enforces it at both ends of every
            grid interval, ``collocation`` only at its start.
        gridpoints: Number of gridpoints along the path, equally spaced in
            the path parameter, its two ends included.
        limit_margin: Share of the velocity and acceleration limits that
            TOPP-RA does not use, within [0, 1): it plans for
            ``(1 - limit_margin)`` times the limits of the robot. The reserve
            covers what the trajectory needs between two gridpoints.
        check_time_step: Time between two samples of the dense check of a
            timed trajectory against the limits of the robot [s].
    """

    discretization: Literal["interpolation", "collocation"]
    gridpoints: int
    limit_margin: float
    check_time_step: float

    def __post_init__(self) -> None:
        if self.gridpoints < _MIN_GRIDPOINTS:
            raise ValueError(
                f"gridpoints must be at least {_MIN_GRIDPOINTS}, got {self.gridpoints}"
            )
        if not 0.0 <= self.limit_margin < 1.0:
            raise ValueError(f"limit_margin must lie within [0, 1), got {self.limit_margin}")
        if not (math.isfinite(self.check_time_step) and self.check_time_step > 0.0):
            raise ValueError(
                f"check_time_step must be positive and finite, got {self.check_time_step}"
            )


@dataclass(frozen=True)
class PostProcessingConfig:
    """Parameters of the post-processing that all compared methods share.

    Attributes:
        spline: Parameters of the cubic spline and its recheck.
        time_parametrization: Parameters of TOPP-RA and of the limit check.
    """

    spline: SplineConfig
    time_parametrization: TimeParametrizationConfig
