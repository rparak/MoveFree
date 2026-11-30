"""Configuration schema of the random scene generator (``configs/scenes/*.yaml``).

Units: angles in radians, lengths in meters. A sampled quantity is given as a
list of intervals; a value is drawn from their union, each interval weighted by
its length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

MAX_OBSTACLES = 3
"""Number of obstacle slots of the scene encoding (docs/DECISIONS.md)."""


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
class CountRange:
    """An inclusive range of obstacle counts."""

    min: int
    max: int

    def __post_init__(self) -> None:
        if not 1 <= self.min <= self.max <= MAX_OBSTACLES:
            raise ValueError(
                f"expected 1 <= min <= max <= {MAX_OBSTACLES}, got min={self.min}, max={self.max}"
            )


@dataclass(frozen=True)
class ObstacleConfig:
    """Sampling ranges of one obstacle, a box standing on the floor.

    Attributes:
        thickness: Extent along the direction the obstacle faces [m].
        width: Horizontal extent across that direction [m].
        height: Vertical extent [m].
        distance_from_base: Horizontal distance of the obstacle center from
            the origin of the robot base [m].
        azimuth: Direction of the obstacle center around the vertical axis of
            the robot base, measured from the world x-axis [rad].
        yaw: Rotation about the vertical axis relative to facing the robot
            base; at 0 the thickness axis points along the line from the base
            to the obstacle center [rad].
    """

    thickness: tuple[Interval, ...]
    width: tuple[Interval, ...]
    height: tuple[Interval, ...]
    distance_from_base: tuple[Interval, ...]
    azimuth: tuple[Interval, ...]
    yaw: tuple[Interval, ...]

    def __post_init__(self) -> None:
        for name in ("thickness", "width", "height", "distance_from_base", "azimuth", "yaw"):
            if not getattr(self, name):
                raise ValueError(f"{name} must list at least one interval")
        for name in ("thickness", "width", "height", "distance_from_base"):
            lowest = min(interval.min for interval in getattr(self, name))
            if lowest <= 0.0:
                raise ValueError(f"{name} must be positive, got an interval starting at {lowest}")
        for name in ("azimuth", "yaw"):
            for interval in getattr(self, name):
                if interval.min < -math.pi or interval.max > math.pi:
                    raise ValueError(
                        f"{name} must lie within [-pi, pi], got [{interval.min}, {interval.max}]"
                    )


@dataclass(frozen=True)
class SceneConfig:
    """Distribution of random scenes.

    Attributes:
        obstacle_count: Number of obstacles per scene.
        obstacle: Sampling ranges of every obstacle.
        direct_path: Which scenes are kept, judged by the straight joint-space
            motion from start to goal. ``blocked``: it comes closer to an
            obstacle than the safety margin, so the scene needs avoidance.
            ``free``: it is collision-free, an easy scene. ``any``: no filter.
        reject_unreachable_goal: Reject a start and goal pair whose goal is
            proven unreachable from the start, by the reachability test of the
            robot config. Another pair is drawn for the same obstacles.
        max_tool_angle_from_obstacle: Largest angle, seen from above around
            the robot base, between the tool center point of the start or the
            goal and the direction to the nearest obstacle [rad]. Keeps both
            ends of the motion near the obstacle; pi allows any direction.
        max_layout_attempts: Number of obstacle layouts tried per scene.
        max_start_goal_attempts: Number of start and goal pairs tried per
            obstacle layout.
    """

    obstacle_count: CountRange
    obstacle: ObstacleConfig
    direct_path: Literal["blocked", "free", "any"]
    reject_unreachable_goal: bool
    max_tool_angle_from_obstacle: float
    max_layout_attempts: int
    max_start_goal_attempts: int

    def __post_init__(self) -> None:
        if not 0.0 < self.max_tool_angle_from_obstacle <= math.pi:
            raise ValueError(
                "max_tool_angle_from_obstacle must lie within (0, pi], "
                f"got {self.max_tool_angle_from_obstacle}"
            )
        if self.max_layout_attempts < 1:
            raise ValueError(
                f"max_layout_attempts must be at least 1, got {self.max_layout_attempts}"
            )
        if self.max_start_goal_attempts < 1:
            raise ValueError(
                f"max_start_goal_attempts must be at least 1, got {self.max_start_goal_attempts}"
            )
