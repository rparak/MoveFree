"""Configuration schema of the RRT-Connect planner (``configs/planners/rrt_connect.yaml``).

The planner is the expert of the dataset and the classical baseline of the
benchmark. Its config grows with the pipeline: spline and time
parametrization add their own sections.

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RRTConnectConfig:
    """Parameters of the RRT-Connect search.

    Attributes:
        max_extension: Largest joint-space length of one tree extension, as the
            Euclidean norm over all joints [rad].
        max_iterations: Number of samples after which the search gives up. A
            search without a time budget ends here at the same point on every
            machine, which a time limit cannot guarantee.
    """

    max_extension: float
    max_iterations: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_extension) and self.max_extension > 0.0):
            raise ValueError(f"max_extension must be positive and finite, got {self.max_extension}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")


@dataclass(frozen=True)
class ShortcutConfig:
    """Parameters of the random shortcut.

    Attributes:
        max_iterations: Number of iterations of the random shortcut, between
            the two prune steps. Each draws two points on the path and tries
            to join them, unless both lie on the same segment.
    """

    max_iterations: int

    def __post_init__(self) -> None:
        if self.max_iterations < 0:
            raise ValueError(f"max_iterations must not be negative, got {self.max_iterations}")


@dataclass(frozen=True)
class RRTConnectPlannerConfig:
    """Parameters of the RRT-Connect planner.

    Attributes:
        time_limit: Planning time limit per query of the benchmark [s].
        rrt_connect: Parameters of the search.
        shortcut: Parameters of the random shortcut that follows the search.
    """

    time_limit: float
    rrt_connect: RRTConnectConfig
    shortcut: ShortcutConfig

    def __post_init__(self) -> None:
        if not (math.isfinite(self.time_limit) and self.time_limit > 0.0):
            raise ValueError(f"time_limit must be positive and finite, got {self.time_limit}")
