"""The shared collision checker.

Collision is decided from exact signed distances between explicit geom pairs,
never from generated contacts. Distances come from ``mj_geomDistance``, with
one exception: a capsule whose axis passes through a box is a penetration,
whatever MuJoCo reports for it (see ``movefree.collision.geometry``). The
checker owns its ``MjData``, so it never disturbs the data of a running
simulation.

The environment is every collision geom on the world body: planes are the
floor, all other geoms are obstacles. Checked pairs:

* robot against obstacles: every robot geom against every obstacle geom;
* robot against the floor: every robot geom except those of the mount bodies;
* robot against itself: geoms of different bodies that are not parent and child.

Only shapes whose distances are verified against independent geometry are
accepted: capsules on the robot and boxes as obstacles. Any other collision
shape is refused when the checker is built.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from movefree.collision.geometry import segments_cross_boxes
from movefree.config import CollisionConfig
from movefree.robots import RobotModel

_WORLD_BODY_ID = 0
# A path is an array of waypoints with two ends.
_PATH_NDIM = 2
_PATH_MIN_WAYPOINTS = 2
_ROBOT_GEOM = "robot geom"


class UnsupportedGeometryError(ValueError):
    """Raised when a model holds a collision shape whose distances are not verified."""


@dataclass(frozen=True)
class ConfigCheck:
    """Result of checking one configuration.

    Attributes:
        in_limits: True if the configuration respects the joint position limits.
        min_distance: Smallest signed distance over all checked pairs [m],
            negative when two geoms penetrate. Capped at the clearance cutoff.
            The depth of a penetration is not exact; for a capsule whose axis
            passes through a box it is reported as minus the capsule radius,
            which is a lower bound of the depth.
        closest_pair: Names of the two closest geoms, or ``None`` if no pair is
            within the clearance cutoff.
        obstacle_clearance: Smallest distance between the robot and the
            obstacles [m], capped at the clearance cutoff.
        free: True if the configuration is within limits and no checked pair is
            closer than the safety margin.
    """

    in_limits: bool
    min_distance: float
    closest_pair: tuple[str, str] | None
    obstacle_clearance: float
    free: bool


@dataclass(frozen=True)
class Clearances:
    """What one configuration is closest to, by the kind of the checked pairs.

    A measurement for reports: it tells why a configuration is not free. The
    verdict itself is ``CollisionChecker.is_free``, which this agrees with.

    Attributes:
        in_limits: True if the configuration respects the joint position limits.
        obstacles: Smallest signed distance between the robot and the
            obstacles [m], as ``CollisionChecker.obstacle_clearance`` gives it.
        floor: Smallest signed distance between the robot and the floor [m].
        robot: Smallest signed distance between two links of the robot that
            are checked against each other [m].
        link_through_obstacle: True if the axis of a link passes through an
            obstacle; the distance to the obstacles is then minus the radius
            of that link, a lower bound of the depth.

    Every distance is capped at the clearance cutoff, which it also has
    without a pair of its kind.
    """

    in_limits: bool
    obstacles: float
    floor: float
    robot: float
    link_through_obstacle: bool


@dataclass(frozen=True)
class SegmentCheck:
    """Result of checking a straight joint-space segment.

    Attributes:
        free: True if every checked configuration is free.
        blocked_at: Position of the first blocked configuration along the
            segment, from 0 (start) to 1 (end), or ``None`` if the segment is free.
        obstacle_clearance: Smallest distance between the robot and the
            obstacles over all checked configurations [m], capped at the
            clearance cutoff.
        checked: Number of configurations that were checked.
    """

    free: bool
    blocked_at: float | None
    obstacle_clearance: float
    checked: int


class _CapsuleBoxPairs:
    """The obstacle pairs: each a robot capsule against an obstacle box.

    Obstacles are static, so the box frames are read once. For every
    configuration the capsule axes are tested against the boxes.
    """

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, obstacle_pairs: list[tuple[int, int]]
    ) -> None:
        """Reads the shapes of the pairs; ``data`` must hold current kinematics.

        The checker refuses other shapes before, so every pair is a capsule
        against a box.
        """
        self._capsules = np.array([robot_geom for robot_geom, _ in obstacle_pairs], dtype=int)
        boxes = np.array([obstacle for _, obstacle in obstacle_pairs], dtype=int)
        self.radius = model.geom_size[self._capsules, 0].copy()
        self._half_length = model.geom_size[self._capsules, 1].copy()
        self._box_center = data.geom_xpos[boxes].copy()
        self._box_rotation = data.geom_xmat[boxes].reshape(-1, 3, 3).copy()
        self._box_half_extents = model.geom_size[boxes].copy()

    def pierced(self, data: mujoco.MjData) -> np.ndarray:
        """Tells for every pair whether the capsule axis passes through the box."""
        if not len(self._capsules):
            return np.zeros(0, dtype=bool)
        center = data.geom_xpos[self._capsules]
        # The axis of a capsule is the z-axis of its frame.
        reach = (
            self._half_length[:, None] * data.geom_xmat[self._capsules].reshape(-1, 3, 3)[:, :, 2]
        )
        start = np.einsum("nji,nj->ni", self._box_rotation, center - reach - self._box_center)
        end = np.einsum("nji,nj->ni", self._box_rotation, center + reach - self._box_center)
        return segments_cross_boxes(start, end, self._box_half_extents)


class CollisionChecker:
    """Checks configurations and segments of one scene for collisions."""

    def __init__(self, model: mujoco.MjModel, robot: RobotModel, config: CollisionConfig) -> None:
        """Prepares the checked geom pairs of a scene model.

        Args:
            model: Model of the robot and its static environment, for example
                from ``build_scene_model``. It is not modified.
            robot: Binding of the robot to this model.
            config: Checker parameters.

        Raises:
            UnsupportedGeometryError: If a collision geom of the robot is not a
                capsule or an obstacle is not a box.
        """
        self._model = model
        self._data = mujoco.MjData(model)
        self._robot = robot
        self._config = config

        collision_geoms = [
            geom
            for geom in range(model.ngeom)
            if model.geom_contype[geom] or model.geom_conaffinity[geom]
        ]
        robot_geoms = [g for g in collision_geoms if model.geom_bodyid[g] != _WORLD_BODY_ID]
        world_geoms = [g for g in collision_geoms if model.geom_bodyid[g] == _WORLD_BODY_ID]
        floor_geoms = [g for g in world_geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        self._obstacle_geoms = [g for g in world_geoms if g not in floor_geoms]
        self._require_shape(robot_geoms, mujoco.mjtGeom.mjGEOM_CAPSULE, _ROBOT_GEOM, "a capsule")
        self._require_shape(self._obstacle_geoms, mujoco.mjtGeom.mjGEOM_BOX, "obstacle", "a box")

        # The obstacle pairs come first in the list of all pairs.
        self._obstacle_pairs = [
            (robot_geom, obstacle)
            for robot_geom in robot_geoms
            for obstacle in self._obstacle_geoms
        ]
        self._floor_pairs = [
            (robot_geom, floor)
            for robot_geom in robot_geoms
            if model.geom_bodyid[robot_geom] not in robot.mount_body_ids
            for floor in floor_geoms
        ]
        self._self_pairs = [
            (first, second)
            for index, first in enumerate(robot_geoms)
            for second in robot_geoms[index + 1 :]
            if not self._same_or_adjacent(first, second)
        ]
        self._all_pairs = self._obstacle_pairs + self._floor_pairs + self._self_pairs
        mujoco.mj_kinematics(model, self._data)
        self._capsule_box = _CapsuleBoxPairs(model, self._data, self._obstacle_pairs)

    @property
    def config(self) -> CollisionConfig:
        """Parameters of the checker."""
        return self._config

    @property
    def pair_count(self) -> int:
        """Number of geom pairs checked per configuration."""
        return len(self._all_pairs)

    def is_free(self, q: np.ndarray) -> bool:
        """Tells whether a configuration is within limits and collision-free.

        Args:
            q: Joint angles of shape ``(dof,)`` [rad].

        Returns:
            True if the configuration respects the joint limits and no checked
            pair is closer than the safety margin.
        """
        q = self._robot.as_configuration(q)
        if not self._robot.within_limits(q):
            return False
        self._update_kinematics(q)
        if self._capsule_box.pierced(self._data).any():
            return False
        margin = self._config.safety_margin
        return all(self._mujoco_distance(pair, margin) >= margin for pair in self._all_pairs)

    def check_config(self, q: np.ndarray) -> ConfigCheck:
        """Measures one configuration: limits, closest pair and obstacle clearance.

        Slower than ``is_free`` because every pair is measured up to the
        clearance cutoff.

        Args:
            q: Joint angles of shape ``(dof,)`` [rad].

        Returns:
            The measurements of the configuration.
        """
        q = self._robot.as_configuration(q)
        in_limits = self._robot.within_limits(q)
        self._update_kinematics(q)
        cutoff = self._config.clearance_cutoff

        obstacle_distances = self._obstacle_distances(cutoff)
        other_pairs = self._all_pairs[len(self._obstacle_pairs) :]
        distances = obstacle_distances + [
            self._mujoco_distance(pair, cutoff) for pair in other_pairs
        ]
        closest = min(range(len(distances)), key=distances.__getitem__, default=None)
        min_distance = cutoff if closest is None else distances[closest]
        closest_pair = None
        if closest is not None and min_distance < cutoff:
            first, second = self._all_pairs[closest]
            closest_pair = (self._geom_label(first), self._geom_label(second))
        return ConfigCheck(
            in_limits=in_limits,
            min_distance=min_distance,
            closest_pair=closest_pair,
            obstacle_clearance=min(obstacle_distances, default=cutoff),
            free=in_limits and min_distance >= self._config.safety_margin,
        )

    def clearances(self, q: np.ndarray) -> Clearances:
        """Measures one configuration by the kind of what it is close to.

        Slower than ``is_free``, like ``check_config``: every pair is measured
        up to the clearance cutoff.

        Args:
            q: Joint angles of shape ``(dof,)`` [rad].

        Returns:
            The smallest distance to the obstacles, to the floor and between
            the links of the robot. The configuration is free exactly if it
            is within the limits and all three are at least the safety margin.
        """
        q = self._robot.as_configuration(q)
        self._update_kinematics(q)
        cutoff = self._config.clearance_cutoff
        return Clearances(
            in_limits=self._robot.within_limits(q),
            obstacles=min(self._obstacle_distances(cutoff), default=cutoff),
            floor=min(
                (self._mujoco_distance(pair, cutoff) for pair in self._floor_pairs), default=cutoff
            ),
            robot=min(
                (self._mujoco_distance(pair, cutoff) for pair in self._self_pairs), default=cutoff
            ),
            link_through_obstacle=bool(self._capsule_box.pierced(self._data).any()),
        )

    def obstacle_clearance(self, q: np.ndarray) -> float:
        """Measures the distance between the robot and the obstacles.

        Args:
            q: Joint angles of shape ``(dof,)`` [rad].

        Returns:
            The smallest robot-to-obstacle distance [m], capped at the
            clearance cutoff; the cutoff if the scene has no obstacle.
        """
        self._update_kinematics(self._robot.as_configuration(q))
        cutoff = self._config.clearance_cutoff
        return min(self._obstacle_distances(cutoff), default=cutoff)

    def segment_configurations(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """Samples a straight joint-space segment densely enough to check it.

        Args:
            q_from: Start of the segment, shape ``(dof,)`` [rad].
            q_to: End of the segment, shape ``(dof,)`` [rad].

        Returns:
            Configurations of shape ``(n, dof)`` from ``q_from`` to ``q_to``,
            both included, in which no joint changes by more than
            ``max_joint_step`` between neighbours.
        """
        q_from = self._robot.as_configuration(q_from)
        q_to = self._robot.as_configuration(q_to)
        largest_change = float(np.max(np.abs(q_to - q_from)))
        steps = max(1, math.ceil(largest_change / self._config.max_joint_step))
        return np.linspace(q_from, q_to, steps + 1)

    def path_configurations(self, waypoints: np.ndarray) -> np.ndarray:
        """Samples a path of straight joint-space segments densely enough to check it.

        Args:
            waypoints: Waypoints of shape ``(n, dof)`` with ``n >= 2`` [rad].

        Returns:
            Configurations of shape ``(m, dof)`` along the path: every waypoint
            once, and between two waypoints the samples of
            ``segment_configurations``.

        Raises:
            ValueError: If the waypoints do not have the shape of a path.
        """
        waypoints = np.asarray(waypoints, dtype=float)
        if waypoints.ndim != _PATH_NDIM or len(waypoints) < _PATH_MIN_WAYPOINTS:
            raise ValueError(
                f"expected a path of shape (n, {self._robot.dof}) with n >= "
                f"{_PATH_MIN_WAYPOINTS}, got {waypoints.shape}"
            )
        pieces = [self._robot.as_configuration(waypoints[0])[None, :]]
        pieces += [
            self.segment_configurations(q_from, q_to)[1:]
            for q_from, q_to in zip(waypoints[:-1], waypoints[1:], strict=True)
        ]
        return np.concatenate(pieces)

    def is_segment_free(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        """Tells whether a straight joint-space segment is collision-free.

        Stops at the first blocked configuration.

        Args:
            q_from: Start of the segment, shape ``(dof,)`` [rad].
            q_to: End of the segment, shape ``(dof,)`` [rad].

        Returns:
            True if every sampled configuration, both ends included, is free.
        """
        return all(self.is_free(q) for q in self.segment_configurations(q_from, q_to))

    def check_segment(self, q_from: np.ndarray, q_to: np.ndarray) -> SegmentCheck:
        """Measures a straight joint-space segment over all its samples.

        Args:
            q_from: Start of the segment, shape ``(dof,)`` [rad].
            q_to: End of the segment, shape ``(dof,)`` [rad].

        Returns:
            Whether the segment is free, where it is first blocked, and the
            smallest obstacle clearance along it.
        """
        configurations = self.segment_configurations(q_from, q_to)
        last = len(configurations) - 1
        blocked_at = None
        clearance = self._config.clearance_cutoff
        for index, q in enumerate(configurations):
            if blocked_at is None and not self.is_free(q):
                blocked_at = index / last
            clearance = min(clearance, self.obstacle_clearance(q))
        return SegmentCheck(
            free=blocked_at is None,
            blocked_at=blocked_at,
            obstacle_clearance=clearance,
            checked=len(configurations),
        )

    def _require_shape(
        self, geoms: list[int], shape: mujoco.mjtGeom, role: str, shape_name: str
    ) -> None:
        """Refuses geoms of a shape whose distances have not been verified."""
        for geom in geoms:
            actual = mujoco.mjtGeom(self._model.geom_type[geom])
            if actual == shape:
                continue
            message = (
                f"{role} {self._geom_label(geom)!r} is {actual.name}, but only {shape_name} is "
                "verified against independent geometry"
            )
            if role == _ROBOT_GEOM and actual == mujoco.mjtGeom.mjGEOM_CYLINDER:
                message += "; set collision.cylinders_as_capsules in the robot config"
            raise UnsupportedGeometryError(message)

    def _update_kinematics(self, q: np.ndarray) -> None:
        """Moves the checker's own data to a configuration."""
        self._robot.set_configuration(self._data, q)
        mujoco.mj_kinematics(self._model, self._data)

    def _obstacle_distances(self, cutoff: float) -> list[float]:
        """Signed distances of all obstacle pairs at the current kinematics.

        A capsule whose axis passes through a box gets minus its radius, a
        lower bound of the penetration depth, whatever MuJoCo reports.
        """
        distances = [self._mujoco_distance(pair, cutoff) for pair in self._obstacle_pairs]
        for index in np.flatnonzero(self._capsule_box.pierced(self._data)):
            distances[index] = -float(self._capsule_box.radius[index])
        return distances

    def _mujoco_distance(self, pair: tuple[int, int], cutoff: float) -> float:
        """MuJoCo's signed distance of a geom pair; ``cutoff`` if the pair is farther apart."""
        return mujoco.mj_geomDistance(self._model, self._data, pair[0], pair[1], cutoff, None)

    def _same_or_adjacent(self, first: int, second: int) -> bool:
        """True if two geoms belong to the same body or to a parent and its child."""
        body_first = self._model.geom_bodyid[first]
        body_second = self._model.geom_bodyid[second]
        return bool(
            body_first == body_second
            or self._model.body_parentid[body_first] == body_second
            or self._model.body_parentid[body_second] == body_first
        )

    def _geom_label(self, geom: int) -> str:
        """Name of a geom, or its body and index when the model leaves it unnamed."""
        name = self._model.geom(geom).name
        return name or f"{self._model.body(self._model.geom_bodyid[geom]).name}/geom{geom}"
