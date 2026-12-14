"""Configuration schema of the random scene generator (``configs/scenes/*.yaml``).

Units: angles in radians, lengths in meters. A sampled quantity is given as a
list of intervals; a value is drawn from their union, each interval weighted by
its length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_OBSTACLES = 3
"""Number of obstacle slots of the scene encoding.

See docs/decisions/0006-homotopy-classes-and-scene-encoding.md.
"""


@dataclass(frozen=True)
class Interval:
    """A closed interval ``[min, max]``; ``min == max`` fixes the value."""

    min: float
    max: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.min) and math.isfinite(self.max)):
            raise ValueError(f"min and max must be finite, got {self.min} and {self.max}")
        if self.min > self.max:
            raise ValueError(f"min ({self.min}) must not be larger than max ({self.max})")

    @property
    def length(self) -> float:
        """Length of the interval."""
        return self.max - self.min


@dataclass(frozen=True)
class ObstacleConfig:
    """Sampling ranges of the obstacle, a box on the direct path from start to goal.

    Attributes:
        thickness: Extent along the direction the box faces [m].
        width: Horizontal extent across that direction [m].
        height: Vertical extent [m].
        yaw: Rotation about the vertical axis relative to facing the robot
            base; at 0 the thickness axis points along the horizontal line
            from the base to the tool position that the box is placed on [rad].
        path_fraction: Where on the straight joint-space motion from start (0)
            to goal (1) the tool position is taken that the box is placed on.
        max_center_offset: How far the box center may lie from that tool
            position along each box axis, as a fraction of the half extent;
            below 1, so that the tool position stays inside the box.
    """

    thickness: tuple[Interval, ...]
    width: tuple[Interval, ...]
    height: tuple[Interval, ...]
    yaw: tuple[Interval, ...]
    path_fraction: tuple[Interval, ...]
    max_center_offset: float

    def __post_init__(self) -> None:
        for name in ("thickness", "width", "height", "yaw", "path_fraction"):
            if not getattr(self, name):
                raise ValueError(f"{name} must list at least one interval")
        for name in ("thickness", "width", "height"):
            lowest = min(interval.min for interval in getattr(self, name))
            if lowest <= 0.0:
                raise ValueError(f"{name} must be positive, got an interval starting at {lowest}")
        for interval in self.yaw:
            if interval.min < -math.pi or interval.max > math.pi:
                raise ValueError(
                    f"yaw must lie within [-pi, pi], got [{interval.min}, {interval.max}]"
                )
        for interval in self.path_fraction:
            if not 0.0 < interval.min <= interval.max < 1.0:
                raise ValueError(
                    "path_fraction must lie strictly between 0 and 1, "
                    f"got [{interval.min}, {interval.max}]"
                )
        if not 0.0 <= self.max_center_offset < 1.0:
            raise ValueError(
                f"max_center_offset must lie within [0, 1), got {self.max_center_offset}"
            )


@dataclass(frozen=True)
class SceneConfig:
    """Distribution of random scenes.

    Attributes:
        obstacle: Sampling ranges of the obstacle.
        endpoint_clearance: Smallest distance that the robot keeps at the
            start and at the goal of a scene from the box, from the floor and
            between its own links [m]. Not smaller than the safety margin of
            the collision checker, and not smaller than the margin with which
            an expert plans in the scenes: a planner refuses a query whose
            start or goal is closer to something than its margin.
        reject_unreachable_goal: Reject a start and goal pair whose goal is
            proven unreachable from the start, by the reachability test of the
            robot config.
        max_pair_attempts: Number of start and goal pairs tried per scene.
        max_size_attempts: Number of box sizes tried per pair before another
            pair is drawn, when a box would touch the start or the goal.
    """

    obstacle: ObstacleConfig
    endpoint_clearance: float
    reject_unreachable_goal: bool
    max_pair_attempts: int
    max_size_attempts: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.endpoint_clearance) and self.endpoint_clearance >= 0.0):
            raise ValueError(
                f"endpoint_clearance must be finite and not negative, got {self.endpoint_clearance}"
            )
        if self.max_pair_attempts < 1:
            raise ValueError(f"max_pair_attempts must be at least 1, got {self.max_pair_attempts}")
        if self.max_size_attempts < 1:
            raise ValueError(f"max_size_attempts must be at least 1, got {self.max_size_attempts}")
