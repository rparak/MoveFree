"""Scene description: a start and a goal configuration and static box obstacles.

Units: angles in radians, lengths in meters. Positions are given in the world
frame, whose z-axis points up and whose plane z = 0 is the floor. A box need
not stand on the floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from movefree.config import MAX_OBSTACLES


@dataclass(frozen=True)
class Obstacle:
    """A static box obstacle.

    Attributes:
        position: Center of the box in the world frame [m].
        size: Full extents along the local axes of the box: thickness (x),
            width (y) and height (z) [m].
        yaw: Rotation of the box about the world z-axis [rad].
    """

    position: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in self.position):
            raise ValueError(f"position must be finite, got {self.position}")
        if not all(math.isfinite(extent) and extent > 0.0 for extent in self.size):
            raise ValueError(f"size must be positive and finite, got {self.size}")
        if not -math.pi <= self.yaw <= math.pi:
            raise ValueError(f"yaw must lie within [-pi, pi], got {self.yaw}")


@dataclass(frozen=True)
class SceneRejections:
    """What the generator rejected on the way to one scene.

    Attributes:
        pairs_blocked_without_obstacle: Start and goal pairs whose direct
            motion is not collision-free in the scene without the obstacle,
            where only the floor and the robot itself can be in the way, or
            whose start or goal is closer to them than the endpoint clearance.
        obstacles_at_start_or_goal: Boxes that left the start or the goal
            closer than the endpoint clearance to something; another size
            was tried.
        pairs_without_obstacle: Pairs that were given up because no box size
            of the budget kept the start and the goal clear.
        pairs_unreachable_goal: Pairs whose goal is proven unreachable.
    """

    pairs_blocked_without_obstacle: int
    obstacles_at_start_or_goal: int
    pairs_without_obstacle: int
    pairs_unreachable_goal: int


@dataclass(frozen=True)
class ObstaclePlacement:
    """What the generator drew to place the box of a scene on the direct motion.

    The scene itself holds only the result, the box; these values tell where
    on the motion it was put.

    Attributes:
        path_fraction: Fraction of the way from start (0) to goal (1) at which
            the tool position was taken that the box is placed on.
        center_offset: Offset of that tool position from the box center along
            the thickness, width and height axes of the box as drawn, as
            fractions of the half extents.
        relative_yaw: Yaw of the box relative to facing the base from that
            tool position, as drawn from the scene config [rad].

    A box is the same turned by half a turn, and the obstacle stores the yaw in
    a canonical form. Its yaw can therefore differ by half a turn from the yaw
    as drawn, and its two horizontal axes then point the other way than those
    that ``center_offset`` refers to.
    """

    path_fraction: float
    center_offset: tuple[float, float, float]
    relative_yaw: float


@dataclass(frozen=True)
class Scene:
    """A planning problem: move from ``q_start`` to ``q_goal`` among obstacles.

    Attributes:
        q_start: Start configuration, one angle per robot joint [rad].
        q_goal: Goal configuration [rad].
        obstacles: Obstacles of the scene, at most ``MAX_OBSTACLES``.
        seed: Seed the scene was generated from, if it was generated.
    """

    q_start: tuple[float, ...]
    q_goal: tuple[float, ...]
    obstacles: tuple[Obstacle, ...]
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.q_start:
            raise ValueError("q_start must not be empty")
        if len(self.q_start) != len(self.q_goal):
            raise ValueError(
                f"q_start has {len(self.q_start)} joints but q_goal has {len(self.q_goal)}"
            )
        if len(self.obstacles) > MAX_OBSTACLES:
            raise ValueError(
                f"a scene holds at most {MAX_OBSTACLES} obstacles, got {len(self.obstacles)}"
            )
