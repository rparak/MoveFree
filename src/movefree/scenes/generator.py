"""Random scene generator.

A scene is built query first, with one obstacle on the direct path:

1. Start and goal are sampled uniformly from the start and goal ranges of the
   robot config. Their straight joint-space motion must be collision-free in
   the scene without the obstacle, where only the floor and the robot itself
   can be in the way, and at the start and at the goal the robot must keep
   the endpoint clearance of the scene config from both.
2. One box is placed on that motion: on the tool position of the configuration
   at a sampled fraction of the way from start to goal, shifted by a random
   offset that keeps this tool position inside the box. Size and yaw are
   sampled from the scene config. The box may float.
3. At the start and at the goal the robot must keep the endpoint clearance
   from the box as well. If the box is closer, another size is tried, a few
   times, and then another pair. The endpoint clearance is at least the
   safety margin of the collision checker; it is larger where an expert plans
   with a larger margin than the evaluation uses.
4. The direct motion now collides with the box. This holds by construction
   and is checked.
5. If the scene config asks for it, a pair whose goal is proven unreachable
   from the start is rejected (``movefree.collision.reachability``).

Every scene therefore needs a way around its obstacle. Every scene is a pure
function of its seed and the three configs.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from movefree.collision import CollisionChecker, PrefixRegions
from movefree.config import CollisionConfig, Interval, RobotConfig, SceneConfig
from movefree.robots import RobotModel
from movefree.scenes.encoding import canonical_yaw, wrap_angle
from movefree.scenes.model import build_scene_model
from movefree.scenes.scene import Obstacle, ObstaclePlacement, Scene, SceneRejections


class SceneGenerationError(RuntimeError):
    """Raised when no valid scene is found within the sampling budget.

    Attributes:
        rejections: What the generator rejected before it gave up.
    """

    def __init__(self, message: str, rejections: SceneRejections) -> None:
        super().__init__(message)
        self.rejections = rejections


class SceneConstructionError(RuntimeError):
    """Raised when a scene breaks a property that its construction is meant to give."""


@dataclass
class _Rejected:
    """Running counts of what was rejected on the way to one scene."""

    pairs_blocked_without_obstacle: int = 0
    obstacles_at_start_or_goal: int = 0
    pairs_without_obstacle: int = 0
    pairs_unreachable_goal: int = 0

    def frozen(self) -> SceneRejections:
        """The counts as the record that goes with the scene."""
        return SceneRejections(**dataclasses.asdict(self))


def sample_from_intervals(rng: np.random.Generator, intervals: Sequence[Interval]) -> float:
    """Draws a value uniformly from a union of intervals.

    Args:
        rng: Random number generator.
        intervals: Intervals to draw from, weighted by their length. If all
            have zero length, one of them is chosen uniformly.

    Returns:
        The sampled value.
    """
    lengths = np.array([interval.length for interval in intervals])
    total = float(lengths.sum())
    weights = lengths / total if total > 0.0 else None
    chosen = intervals[int(rng.choice(len(intervals), p=weights))]
    return float(rng.uniform(chosen.min, chosen.max))


class SceneGenerator:
    """Generates random valid scenes for one robot."""

    def __init__(
        self,
        robot: RobotConfig,
        scene: SceneConfig,
        collision: CollisionConfig,
        root: Path,
    ) -> None:
        """Prepares the generator.

        Args:
            robot: Robot config.
            scene: Distribution of the scenes.
            collision: Parameters of the collision checker that validates scenes.
            root: Directory that ``robot.mjcf_path`` is relative to.

        Raises:
            RobotModelError: If the robot model is missing or does not match
                the robot config.
            ValueError: If the endpoint clearance of the scene config is
                smaller than the safety margin of the collision checker, or
                not smaller than its clearance cutoff.
        """
        if scene.endpoint_clearance < collision.safety_margin:
            raise ValueError(
                f"endpoint_clearance of the scene config ({scene.endpoint_clearance} m) must "
                f"not be smaller than the safety margin of the collision checker "
                f"({collision.safety_margin} m): a start or a goal would not be collision-free"
            )
        if scene.endpoint_clearance >= collision.clearance_cutoff:
            raise ValueError(
                f"endpoint_clearance of the scene config ({scene.endpoint_clearance} m) must "
                f"be smaller than the clearance cutoff of the collision checker "
                f"({collision.clearance_cutoff} m), up to which distances are measured"
            )
        self._robot_config = robot
        self._scene_config = scene
        self._collision_config = collision
        # The same checker with the endpoint clearance as its margin, for start and goal.
        self._endpoint_config = dataclasses.replace(
            collision, safety_margin=scene.endpoint_clearance
        )
        self._root = Path(root)

        # The scene without an obstacle: for the first test of a pair and for tool positions.
        self._empty_model = build_scene_model(robot, (), self._root)
        self._empty_data = mujoco.MjData(self._empty_model)
        mujoco.mj_kinematics(self._empty_model, self._empty_data)
        self._robot = RobotModel.from_model(self._empty_model, robot)
        self._empty_checker = CollisionChecker(self._empty_model, self._robot, collision)
        self._empty_endpoint_checker = CollisionChecker(
            self._empty_model, self._robot, self._endpoint_config
        )
        self._base_position = tuple(
            float(value) for value in self._empty_data.xpos[self._robot.base_body_id]
        )

    @property
    def base_position(self) -> tuple[float, float, float]:
        """Origin of the robot base in the world frame [m]."""
        return self._base_position

    def generate(self, seed: int) -> Scene:
        """Generates the scene that belongs to a seed.

        Args:
            seed: Seed of the scene; the same seed always gives the same scene.

        Returns:
            A valid scene with one obstacle on the direct path from start to goal.

        Raises:
            SceneGenerationError: If the sampling budget of the scene config is
                used up without finding a valid scene.
            ValueError: If the seed is not a non-negative integer.
        """
        return self.generate_with_rejections(seed)[0]

    def generate_with_rejections(self, seed: int) -> tuple[Scene, SceneRejections]:
        """Generates the scene of a seed and counts what was rejected on the way.

        Args:
            seed: Seed of the scene; the same seed always gives the same scene.

        Returns:
            The scene of ``generate``, and the numbers of start and goal pairs
            and of boxes that were rejected before it, by reason.

        Raises:
            SceneGenerationError: If the sampling budget of the scene config is
                used up without finding a valid scene; it carries the counts.
            SceneConstructionError: If the direct motion of a scene does not
                collide with its obstacle, which the construction rules out.
            ValueError: If the seed is not a non-negative integer.
        """
        scene, rejections, _ = self.generate_with_placement(seed)
        return scene, rejections

    def generate_with_placement(
        self, seed: int
    ) -> tuple[Scene, SceneRejections, ObstaclePlacement]:
        """Generates the scene of a seed and also tells how its box was placed.

        Args:
            seed: Seed of the scene; the same seed always gives the same scene.

        Returns:
            The scene and the rejection counts of ``generate_with_rejections``,
            and what was drawn to place the box: the fraction of the motion,
            the offset and the yaw relative to facing the base.

        Raises:
            SceneGenerationError: If the sampling budget of the scene config is
                used up without finding a valid scene; it carries the counts.
            SceneConstructionError: If the direct motion of a scene does not
                collide with its obstacle, which the construction rules out.
            ValueError: If the seed is not a non-negative integer.
        """
        if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        rng = np.random.default_rng(seed)
        rejected = _Rejected()
        for _ in range(self._scene_config.max_pair_attempts):
            q_start = rng.uniform(self._robot.start_goal_lower, self._robot.start_goal_upper)
            q_goal = rng.uniform(self._robot.start_goal_lower, self._robot.start_goal_upper)
            if not (
                self._empty_checker.is_segment_free(q_start, q_goal)
                and self._empty_endpoint_checker.is_free(q_start)
                and self._empty_endpoint_checker.is_free(q_goal)
            ):
                rejected.pairs_blocked_without_obstacle += 1
                continue
            placed = self._place_obstacle(rng, q_start, q_goal, rejected)
            if placed is None:
                rejected.pairs_without_obstacle += 1
                continue
            obstacle, placement, model, robot, checker = placed
            margin = self._collision_config.safety_margin
            if not any(
                checker.obstacle_clearance(q) < margin
                for q in checker.segment_configurations(q_start, q_goal)
            ):
                raise SceneConstructionError(
                    f"seed {seed}: the direct motion does not collide with the obstacle "
                    "that was placed on it"
                )
            if self._scene_config.reject_unreachable_goal:
                reachability = self._robot_config.reachability
                regions = PrefixRegions(
                    model,
                    robot,
                    joint_count=reachability.joint_count,
                    max_cell_size=reachability.max_cell_size,
                )
                if not regions.connected(q_start, q_goal):
                    rejected.pairs_unreachable_goal += 1
                    continue
            scene = Scene(
                q_start=tuple(float(value) for value in q_start),
                q_goal=tuple(float(value) for value in q_goal),
                obstacles=(obstacle,),
                seed=seed,
            )
            return scene, rejected.frozen(), placement
        raise SceneGenerationError(
            f"seed {seed}: no valid scene within {self._scene_config.max_pair_attempts} "
            "start and goal pairs",
            rejected.frozen(),
        )

    def _place_obstacle(
        self,
        rng: np.random.Generator,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        rejected: _Rejected,
    ) -> tuple[Obstacle, ObstaclePlacement, mujoco.MjModel, RobotModel, CollisionChecker] | None:
        """Places a box on the direct motion of a pair that leaves start and goal clear.

        Where on the motion, the offset and the yaw are drawn once per pair;
        the size is drawn again while a box touches the start or the goal.

        Returns:
            The obstacle, what was drawn to place it, and the model, the robot
            binding and the checker of its scene; ``None`` if no size of the
            budget fits.
        """
        ranges = self._scene_config.obstacle
        fraction = sample_from_intervals(rng, ranges.path_fraction)
        tool = self._tool_position(q_start + fraction * (q_goal - q_start))
        # Offset of the tool position from the box center along the box axes, as fractions
        # of the half extents: below 1, so the tool position lies inside the box.
        offset = rng.uniform(-ranges.max_center_offset, ranges.max_center_offset, size=3)
        # Facing the base from that tool position, turned by the sampled yaw.
        relative_yaw = sample_from_intervals(rng, ranges.yaw)
        yaw = wrap_angle(self._azimuth(tool) + relative_yaw)
        placement = ObstaclePlacement(
            path_fraction=fraction,
            center_offset=tuple(float(value) for value in offset),
            relative_yaw=relative_yaw,
        )
        for _ in range(self._scene_config.max_size_attempts):
            size = (
                sample_from_intervals(rng, ranges.thickness),
                sample_from_intervals(rng, ranges.width),
                sample_from_intervals(rng, ranges.height),
            )
            along_x, along_y, along_z = offset * np.array(size) / 2.0
            placed = Obstacle(
                position=(
                    float(tool[0] - (math.cos(yaw) * along_x - math.sin(yaw) * along_y)),
                    float(tool[1] - (math.sin(yaw) * along_x + math.cos(yaw) * along_y)),
                    float(tool[2] - along_z),
                ),
                size=size,
                yaw=yaw,
            )
            obstacle = Obstacle(
                position=placed.position,
                size=size,
                yaw=canonical_yaw(placed, self._base_position),
            )
            model = build_scene_model(self._robot_config, (obstacle,), self._root)
            robot = RobotModel.from_model(model, self._robot_config)
            checker = CollisionChecker(model, robot, self._collision_config)
            endpoint_checker = CollisionChecker(model, robot, self._endpoint_config)
            if endpoint_checker.is_free(q_start) and endpoint_checker.is_free(q_goal):
                return obstacle, placement, model, robot, checker
            rejected.obstacles_at_start_or_goal += 1
        return None

    def _tool_position(self, q: np.ndarray) -> np.ndarray:
        """Position of the tool center point at a configuration, in the world frame [m]."""
        self._robot.set_configuration(self._empty_data, q)
        mujoco.mj_kinematics(self._empty_model, self._empty_data)
        return self._empty_data.site_xpos[self._robot.end_effector_site_id].copy()

    def _azimuth(self, position: Sequence[float]) -> float:
        """Direction of a world position around the vertical axis of the base [rad]."""
        return math.atan2(
            position[1] - self._base_position[1], position[0] - self._base_position[0]
        )
