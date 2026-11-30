"""Scene description: a start and a goal configuration and static box obstacles.

Units: angles in radians, lengths in meters. Positions are given in the world
frame, whose z-axis points up and whose plane z = 0 is the floor.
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
        layouts_overlapping: Obstacle layouts whose obstacles overlap each
            other or the robot mount.
        layouts_without_pair: Obstacle layouts for which no valid start and
            goal pair was found within the sampling budget.
        pairs_wrong_side: Start and goal pairs whose tool positions do not lie
            on opposite sides of the nearest obstacle, near it.
        pairs_in_collision: Pairs whose start or goal is not collision-free.
        pairs_direct_path: Pairs whose direct motion does not match the
            ``direct_path`` filter; for ``blocked`` these have a free direct path.
        pairs_unreachable_goal: Pairs whose goal is proven unreachable.
    """

    layouts_overlapping: int
    layouts_without_pair: int
    pairs_wrong_side: int
    pairs_in_collision: int
    pairs_direct_path: int
    pairs_unreachable_goal: int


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
