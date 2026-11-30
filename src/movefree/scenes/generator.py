"""Random scene generator.

A scene is built obstacle first:

1. Every obstacle is a box that stands on the floor, at a random direction and
   distance from the robot base, facing the base and turned by a random yaw.
   Layouts whose obstacles overlap each other or the robot mount are rejected.
2. Start and goal configurations are sampled uniformly from the start and goal
   ranges of the robot config. Both must be collision-free, and their tool
   center points must lie on opposite sides of the vertical plane through the
   base axis and the nearest obstacle.
3. The straight joint-space motion from start to goal is filtered by the scene
   config: it must be blocked by an obstacle (the scene needs avoidance), be
   collision-free (an easy scene), or is not filtered.
4. If the scene config asks for it, a pair whose goal is proven unreachable
   from the start is rejected (``movefree.collision.reachability``).

A rejected pair is replaced by another one for the same obstacles; only when
the sampling budget of a layout is used up are new obstacles drawn. Every
scene is a pure function of its seed and the three configs.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import collections
import math
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np

from movefree.collision import CollisionChecker, PrefixRegions
from movefree.config import CollisionConfig, Interval, RobotConfig, SceneConfig
from movefree.robots import RobotModel
from movefree.scenes.encoding import canonical_yaw, sort_obstacles, wrap_angle
from movefree.scenes.model import build_scene_model
from movefree.scenes.scene import Obstacle, Scene, SceneRejections


class SceneGenerationError(RuntimeError):
    """Raised when no valid scene is found within the sampling budget."""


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
        """
        self._robot_config = robot
        self._scene_config = scene
        self._collision_config = collision
        self._root = Path(root)

        model = build_scene_model(robot, (), self._root)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        binding = RobotModel.from_model(model, robot)
        self._base_position = tuple(float(value) for value in data.xpos[binding.base_body_id])

    @property
    def base_position(self) -> tuple[float, float, float]:
        """Origin of the robot base in the world frame [m]."""
        return self._base_position

    def generate(self, seed: int) -> Scene:
        """Generates the scene that belongs to a seed.

        Args:
            seed: Seed of the scene; the same seed always gives the same scene.

        Returns:
            A valid scene with its obstacles sorted by distance from the base.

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
            The scene of ``generate``, and the numbers of obstacle layouts and
            of start and goal pairs that were rejected before it, by reason.

        Raises:
            SceneGenerationError: If the sampling budget of the scene config is
                used up without finding a valid scene.
            ValueError: If the seed is not a non-negative integer.
        """
        if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        rng = np.random.default_rng(seed)
        rejected: collections.Counter[str] = collections.Counter()
        # The count is drawn once and kept over all retries. Drawing it per layout would
        # favour small counts, because crowded layouts are rejected more often.
        count_range = self._scene_config.obstacle_count
        count = int(rng.integers(count_range.min, count_range.max + 1))
        for _ in range(self._scene_config.max_layout_attempts):
            obstacles = self._sample_layout(rng, count)
            model = build_scene_model(self._robot_config, obstacles, self._root)
            robot = RobotModel.from_model(model, self._robot_config)
            checker = CollisionChecker(model, robot, self._collision_config)
            # Obstacles must not overlap each other or the robot mount, which occupies the
            # same space in every configuration and would be blocked for good.
            if checker.layout_clearance() < self._collision_config.safety_margin:
                rejected["layouts_overlapping"] += 1
                continue
            start_goal = self._sample_start_goal(rng, model, robot, checker, obstacles[0], rejected)
            if start_goal is not None:
                scene = Scene(
                    q_start=tuple(float(value) for value in start_goal[0]),
                    q_goal=tuple(float(value) for value in start_goal[1]),
                    obstacles=obstacles,
                    seed=seed,
                )
                return scene, SceneRejections(
                    layouts_overlapping=rejected["layouts_overlapping"],
                    layouts_without_pair=rejected["layouts_without_pair"],
                    pairs_wrong_side=rejected["pairs_wrong_side"],
                    pairs_in_collision=rejected["pairs_in_collision"],
                    pairs_direct_path=rejected["pairs_direct_path"],
                    pairs_unreachable_goal=rejected["pairs_unreachable_goal"],
                )
            rejected["layouts_without_pair"] += 1
        raise SceneGenerationError(
            f"seed {seed}: no valid scene within {self._scene_config.max_layout_attempts} "
            f"layouts of {self._scene_config.max_start_goal_attempts} start and goal pairs each"
        )

    def _sample_layout(self, rng: np.random.Generator, count: int) -> tuple[Obstacle, ...]:
        """Samples ``count`` obstacles, sorted by distance from the base."""
        obstacles = [self._sample_obstacle(rng) for _ in range(count)]
        return sort_obstacles(obstacles, self._base_position)

    def _sample_obstacle(self, rng: np.random.Generator) -> Obstacle:
        """Samples one box that stands on the floor and faces the robot base."""
        ranges = self._scene_config.obstacle
        thickness = sample_from_intervals(rng, ranges.thickness)
        width = sample_from_intervals(rng, ranges.width)
        height = sample_from_intervals(rng, ranges.height)
        distance = sample_from_intervals(rng, ranges.distance_from_base)
        azimuth = sample_from_intervals(rng, ranges.azimuth)
        yaw = sample_from_intervals(rng, ranges.yaw)
        obstacle = Obstacle(
            position=(
                self._base_position[0] + distance * math.cos(azimuth),
                self._base_position[1] + distance * math.sin(azimuth),
                height / 2.0,
            ),
            size=(thickness, width, height),
            yaw=wrap_angle(azimuth + yaw),
        )
        return Obstacle(
            position=obstacle.position,
            size=obstacle.size,
            yaw=canonical_yaw(obstacle, self._base_position),
        )

    def _sample_start_goal(
        self,
        rng: np.random.Generator,
        model: mujoco.MjModel,
        robot: RobotModel,
        checker: CollisionChecker,
        nearest_obstacle: Obstacle,
        rejected: collections.Counter[str],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Searches a valid start and goal pair for a fixed obstacle layout.

        Every rejected pair is counted in ``rejected`` under its reason.
        """
        data = mujoco.MjData(model)
        obstacle_azimuth = self._azimuth(nearest_obstacle.position)
        window = self._scene_config.max_tool_angle_from_obstacle
        # The regions of the reachability test depend on the obstacles only; they are
        # searched once, when the first pair gets as far as that test.
        regions: PrefixRegions | None = None
        for _ in range(self._scene_config.max_start_goal_attempts):
            q_start = rng.uniform(robot.start_goal_lower, robot.start_goal_upper)
            q_goal = rng.uniform(robot.start_goal_lower, robot.start_goal_upper)
            side_start = self._side(model, data, robot, q_start, obstacle_azimuth)
            side_goal = self._side(model, data, robot, q_goal, obstacle_azimuth)
            if side_start * side_goal >= 0.0 or max(abs(side_start), abs(side_goal)) > window:
                rejected["pairs_wrong_side"] += 1
                continue
            if not (checker.is_free(q_start) and checker.is_free(q_goal)):
                rejected["pairs_in_collision"] += 1
                continue
            if not self._direct_path_matches(checker, q_start, q_goal):
                rejected["pairs_direct_path"] += 1
                continue
            if self._scene_config.reject_unreachable_goal:
                if regions is None:
                    reachability = self._robot_config.reachability
                    regions = PrefixRegions(
                        model,
                        robot,
                        joint_count=reachability.joint_count,
                        max_cell_size=reachability.max_cell_size,
                    )
                if not regions.connected(q_start, q_goal):
                    rejected["pairs_unreachable_goal"] += 1
                    continue
            return q_start, q_goal
        return None

    def _direct_path_matches(
        self, checker: CollisionChecker, q_start: np.ndarray, q_goal: np.ndarray
    ) -> bool:
        """Applies the ``direct_path`` filter of the scene config to a start and goal pair."""
        wanted = self._scene_config.direct_path
        if wanted == "free":
            return checker.is_segment_free(q_start, q_goal)
        if wanted == "blocked":
            margin = self._collision_config.safety_margin
            return any(
                checker.obstacle_clearance(q) < margin
                for q in checker.segment_configurations(q_start, q_goal)
            )
        return True

    def _side(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        robot: RobotModel,
        q: np.ndarray,
        obstacle_azimuth: float,
    ) -> float:
        """Signed angle of the tool center point around the base, relative to an obstacle.

        Positive values lie counter-clockwise of the obstacle seen from above.
        """
        robot.set_configuration(data, q)
        mujoco.mj_kinematics(model, data)
        tcp_azimuth = self._azimuth(data.site_xpos[robot.end_effector_site_id])
        return wrap_angle(tcp_azimuth - obstacle_azimuth)

    def _azimuth(self, position: Sequence[float]) -> float:
        """Direction of a world position around the vertical axis of the base [rad]."""
        return math.atan2(
            position[1] - self._base_position[1], position[0] - self._base_position[0]
        )
