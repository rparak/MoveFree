"""Proof that a goal configuration cannot be reached, from the first joints alone.

The links that only the first ``k`` joints move (for the UR5e and ``k = 2``:
the shoulder and the upper arm) must get from their start pose to their goal
pose whatever the other joints do. Their free space has ``k`` dimensions and
can be searched completely on a grid. If start and goal are not connected in
it, no collision-free path to the goal configuration exists for the whole
robot.

The test errs on one side only. A grid cell counts as blocked only if every
configuration in it is in contact with an obstacle, with a safety margin of
zero; the floor, the other links and collisions of the robot with itself are
ignored. "Not connected" is therefore a proof, up to the exactness of the
distances; "connected" proves nothing.

The proof is about the goal as a vector of joint angles. A joint turned by a
full turn puts the robot in the same pose, and that other goal can lie on the
reachable side when the given one does not, so the result also says whether
such an equivalent goal is connected to the start.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import ndimage

from movefree.collision.checker import UnsupportedGeometryError
from movefree.collision.geometry import segments_cross_boxes
from movefree.robots import RobotModel

_WORLD_BODY_ID = 0
_FULL_TURN = 2.0 * math.pi
# Angles that differ by less than this are the same grid angle after wrapping, and a joint
# range this close to a whole number of turns counts as that many turns.
_ANGLE_RESOLUTION = 1e-9


@dataclass(frozen=True)
class PrefixFreeSpace:
    """The grid over the first joints and where the robot cannot be.

    Attributes:
        centers: For every searched joint the angles of its cell centers
            [rad]; the first and the last are the joint limits.
        blocked: Boolean array with one axis per joint: True where every
            configuration of the cell is in contact with an obstacle.
        slack: Largest distance a point of the links can move between the
            center of a cell and any configuration in it [m].
    """

    centers: tuple[np.ndarray, ...]
    blocked: np.ndarray
    slack: float


@dataclass(frozen=True)
class PrefixReachability:
    """Result of the search in the free space of the first joints.

    Attributes:
        connected: False if the links moved by the first joints cannot get
            from the start to the goal, which proves that no path to the goal
            configuration exists. True proves nothing.
        connected_by_full_turns: True if the start is connected to a
            configuration that differs from the goal by full turns of the
            searched joints, within their limits: the same pose of these
            links at other joint angles. It does not prove that pose
            reachable; False proves that no such equivalent of the goal is.
        joint_count: Number of joints that were searched.
        cells: Number of grid cells within the joint limits.
        blocked_cells: Number of cells in which every configuration is in
            contact with an obstacle.
        slack: Largest distance a point of the links can move between the
            center of a cell and any configuration in it [m].
    """

    connected: bool
    connected_by_full_turns: bool
    joint_count: int
    cells: int
    blocked_cells: int
    slack: float


def prefix_free_space(
    model: mujoco.MjModel, robot: RobotModel, *, joint_count: int, max_cell_size: float
) -> PrefixFreeSpace:
    """Finds the cells of the first joints in which the robot touches an obstacle everywhere.

    Args:
        model: Model of the scene.
        robot: Binding of the robot to this model.
        joint_count: Number of joints to search, counted from the base. The
            number of cells grows with its power.
        max_cell_size: Largest edge of a grid cell [rad].

    Returns:
        The grid and its blocked cells.

    Raises:
        ValueError: If ``joint_count`` or ``max_cell_size`` is out of range.
        UnsupportedGeometryError: If a link moved by the first joints is not a
            capsule or an obstacle is not a box; distances are verified for
            these shapes only, as in the collision checker.
    """
    if not 1 <= joint_count <= robot.dof:
        raise ValueError(f"joint_count must lie within 1 and {robot.dof}, got {joint_count}")
    if not (math.isfinite(max_cell_size) and max_cell_size > 0.0):
        raise ValueError(f"max_cell_size must be positive and finite, got {max_cell_size}")
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    joints = [_joint_id(model, name) for name in robot.config.joint_names[:joint_count]]
    capsules = _prefix_capsules(model, joints)
    boxes = _obstacle_boxes(model)

    # Every joint range is cut into equal cells; a cell reaches half a cell size from its
    # center, so the cells cover the range and a path can only pass between neighbours.
    lower = robot.position_lower[:joint_count]
    upper = robot.position_upper[:joint_count]
    steps = [_steps(high - low, max_cell_size) for low, high in zip(lower, upper, strict=True)]
    cell_sizes = (upper - lower) / steps
    centers = tuple(
        low + size * np.arange(count + 1)
        for low, size, count in zip(lower, cell_sizes, steps, strict=True)
    )
    slack = _slack(model, data, joints, capsules, cell_sizes / 2.0)

    # A joint turned by a full turn puts its links in the same place, so every distinct
    # angle is measured once.
    distinct = [
        np.unique(
            np.round(np.mod(angles, _FULL_TURN) / _ANGLE_RESOLUTION).astype(np.int64),
            return_index=True,
            return_inverse=True,
        )
        for angles in centers
    ]
    blocked_distinct = np.zeros([len(first) for _, first, _ in distinct], dtype=bool)
    qpos_indices = robot.qpos_indices[:joint_count]
    for index in itertools.product(*(range(len(first)) for _, first, _ in distinct)):
        data.qpos[:] = model.qpos0
        for joint, position in enumerate(index):
            data.qpos[qpos_indices[joint]] = centers[joint][distinct[joint][1][position]]
        mujoco.mj_kinematics(model, data)
        blocked_distinct[index] = _in_contact_everywhere(model, data, capsules, boxes, slack)
    blocked = blocked_distinct[np.ix_(*(inverse for _, _, inverse in distinct))]
    return PrefixFreeSpace(centers=centers, blocked=blocked, slack=float(slack))


class PrefixRegions:
    """The connected regions of the free space of the first joints of one scene.

    The grid depends on the obstacles only, so one instance answers for any
    number of start and goal pairs of a scene.
    """

    def __init__(
        self, model: mujoco.MjModel, robot: RobotModel, *, joint_count: int, max_cell_size: float
    ) -> None:
        """Searches the free space of the first joints of a scene.

        Args:
            model: Model of the scene; its robot collision geoms must be
                capsules and its obstacles boxes, as the collision checker
                requires.
            robot: Binding of the robot to this model.
            joint_count: Number of joints to search, counted from the base.
                The number of cells grows with its power.
            max_cell_size: Largest edge of a grid cell [rad].

        Raises:
            ValueError: If ``joint_count`` or ``max_cell_size`` is out of range.
            UnsupportedGeometryError: See ``prefix_free_space``.
        """
        self._robot = robot
        self._joint_count = joint_count
        self.space = prefix_free_space(
            model, robot, joint_count=joint_count, max_cell_size=max_cell_size
        )
        # Cells that touch, also at a corner, are neighbours.
        self._regions, _ = ndimage.label(~self.space.blocked, structure=np.ones((3,) * joint_count))

    def connected(self, q_start: np.ndarray, q_goal: np.ndarray) -> bool:
        """Tells whether the first joints can get from a start to a goal.

        Args:
            q_start: Start configuration of shape ``(dof,)`` [rad].
            q_goal: Goal configuration of shape ``(dof,)`` [rad].

        Returns:
            False if start and goal lie in different regions, which proves
            that no path to the goal configuration exists. True proves nothing.
        """
        start = self._region(self._prefix(q_start))
        return bool(start != 0 and self._region(self._prefix(q_goal)) == start)

    def connected_by_full_turns(self, q_start: np.ndarray, q_goal: np.ndarray) -> bool:
        """Tells whether the start is connected to the goal pose a full turn away.

        Args:
            q_start: Start configuration of shape ``(dof,)`` [rad].
            q_goal: Goal configuration of shape ``(dof,)`` [rad].

        Returns:
            True if the start is connected to a configuration that differs
            from the goal by full turns of the searched joints, within their
            limits. The goal itself does not count.
        """
        start = self._region(self._prefix(q_start))
        goal = self._prefix(q_goal)
        lower = self._robot.position_lower[: self._joint_count]
        upper = self._robot.position_upper[: self._joint_count]
        turns = [
            [turn for turn in (-1, 0, 1) if low <= angle + turn * _FULL_TURN <= high]
            for angle, low, high in zip(goal, lower, upper, strict=True)
        ]
        return bool(
            start != 0
            and any(
                self._region(goal + _FULL_TURN * np.array(shift)) == start
                for shift in itertools.product(*turns)
                if any(shift)
            )
        )

    def _prefix(self, q: np.ndarray) -> np.ndarray:
        """The searched joints of a configuration."""
        return self._robot.as_configuration(q)[: self._joint_count]

    def _region(self, prefix: np.ndarray) -> int:
        """Number of the region that holds a configuration; 0 for a blocked cell."""
        return int(self._regions[_cell(prefix, self.space.centers)])


def prefix_reachability(
    model: mujoco.MjModel,
    robot: RobotModel,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    *,
    joint_count: int,
    max_cell_size: float,
) -> PrefixReachability:
    """Searches the free space of the first joints for a way from start to goal.

    Args:
        model: Model of the scene; its robot collision geoms must be capsules
            and its obstacles boxes, as the collision checker requires.
        robot: Binding of the robot to this model.
        q_start: Start configuration of shape ``(dof,)`` [rad].
        q_goal: Goal configuration of shape ``(dof,)`` [rad].
        joint_count: Number of joints to search, counted from the base. The
            number of cells grows with its power.
        max_cell_size: Largest edge of a grid cell [rad].

    Returns:
        The result of the search.

    Raises:
        ValueError: If ``joint_count`` or ``max_cell_size`` is out of range.
        UnsupportedGeometryError: See ``prefix_free_space``.
    """
    regions = PrefixRegions(model, robot, joint_count=joint_count, max_cell_size=max_cell_size)
    return PrefixReachability(
        connected=regions.connected(q_start, q_goal),
        connected_by_full_turns=regions.connected_by_full_turns(q_start, q_goal),
        joint_count=joint_count,
        cells=int(regions.space.blocked.size),
        blocked_cells=int(regions.space.blocked.sum()),
        slack=regions.space.slack,
    )


def _steps(joint_range: float, max_cell_size: float) -> int:
    """Number of equal cells that a joint range is cut into.

    A range of a whole number of turns gets a whole number of cells per turn, so that
    its cell centers repeat after a full turn and every pose is measured once.
    """
    turns = joint_range / _FULL_TURN
    if round(turns) >= 1 and abs(turns - round(turns)) < _ANGLE_RESOLUTION:
        return round(turns) * math.ceil(_FULL_TURN / max_cell_size)
    return max(1, math.ceil(joint_range / max_cell_size))


def _joint_id(model: mujoco.MjModel, name: str) -> int:
    """Id of a joint of the robot; the binding has checked that it exists."""
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))


def _joints_of(model: mujoco.MjModel, body: int) -> list[int]:
    """Joints between a body and the world, the nearest to the body first."""
    joints = []
    while body != _WORLD_BODY_ID:
        first = int(model.body_jntadr[body])
        joints += list(range(first, first + int(model.body_jntnum[body])))[::-1]
        body = int(model.body_parentid[body])
    return joints


def _prefix_capsules(model: mujoco.MjModel, joints: list[int]) -> list[int]:
    """Collision geoms of the bodies that are moved by the given joints and by no other."""
    capsules = []
    for geom in range(model.ngeom):
        moved_by = _joints_of(model, int(model.geom_bodyid[geom]))
        if not (_is_collision_geom(model, geom) and moved_by and set(moved_by) <= set(joints)):
            continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            raise UnsupportedGeometryError(
                f"robot geom {geom} is not a capsule; distances are verified for capsules only"
            )
        capsules.append(geom)
    return capsules


def _obstacle_boxes(model: mujoco.MjModel) -> list[int]:
    """Collision geoms of the world body other than the floor planes; all must be boxes."""
    boxes = []
    for geom in range(model.ngeom):
        is_world_geom = model.geom_bodyid[geom] == _WORLD_BODY_ID
        if not (is_world_geom and _is_collision_geom(model, geom)):
            continue
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise UnsupportedGeometryError(
                f"obstacle geom {geom} is not a box; distances are verified for boxes only"
            )
        boxes.append(geom)
    return boxes


def _is_collision_geom(model: mujoco.MjModel, geom: int) -> bool:
    """True if a geom takes part in collisions, as the collision checker decides it."""
    return bool(model.geom_contype[geom] or model.geom_conaffinity[geom])


def _capsule_ends(
    model: mujoco.MjModel, data: mujoco.MjData, geom: int
) -> tuple[np.ndarray, np.ndarray]:
    """The two ends of the axis of a capsule in the world frame."""
    reach = model.geom_size[geom, 1] * data.geom_xmat[geom].reshape(3, 3)[:, 2]
    return data.geom_xpos[geom] - reach, data.geom_xpos[geom] + reach


def _slack(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joints: list[int],
    capsules: list[int],
    half_cells: np.ndarray,
) -> float:
    """Largest distance a point of the capsule axes moves within half a cell of every joint.

    A joint that turns by an angle moves a point by at most the angle times the distance
    of the point from the joint. That distance is bounded along the chain: from the joint
    to the next joint and so on to the point, all of them lengths that no joint changes.
    A point of an axis moves at most as far as the farther of its two ends.
    """
    slack = 0.0
    for capsule in capsules:
        # Joints that move this capsule, in the order of the kinematic chain from the base.
        chain = _joints_of(model, int(model.geom_bodyid[capsule]))[::-1]
        anchors = [data.xanchor[joint] for joint in chain]
        for end in _capsule_ends(model, data, capsule):
            lever = float(np.linalg.norm(end - anchors[-1]))
            moved = half_cells[joints.index(chain[-1])] * lever
            for position in range(len(chain) - 2, -1, -1):
                lever += float(np.linalg.norm(anchors[position + 1] - anchors[position]))
                moved += half_cells[joints.index(chain[position])] * lever
            slack = max(slack, moved)
    return slack


def _in_contact_everywhere(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    capsules: list[int],
    boxes: list[int],
    slack: float,
) -> bool:
    """True if a capsule stays in contact with a box wherever its axis moves by the slack.

    That holds if the axis is closer to the box than the radius minus the slack. An axis
    that passes through the box has distance zero; otherwise MuJoCo's signed distance is
    exact and equals the distance of the axis minus the radius.
    """
    for capsule in capsules:
        radius = float(model.geom_size[capsule, 0])
        if radius < slack:
            continue
        start, end = _capsule_ends(model, data, capsule)
        for box in boxes:
            rotation = data.geom_xmat[box].reshape(3, 3)
            center = data.geom_xpos[box]
            pierced = segments_cross_boxes(
                ((start - center) @ rotation)[None, :],
                ((end - center) @ rotation)[None, :],
                model.geom_size[box][None, :],
            )[0]
            if pierced or mujoco.mj_geomDistance(model, data, capsule, box, 0.0, None) <= -slack:
                return True
    return False


def _cell(q: np.ndarray, centers: tuple[np.ndarray, ...]) -> tuple[int, ...]:
    """Index of the cell whose center is nearest to a configuration within the limits."""
    return tuple(
        int(np.clip(round((angle - angles[0]) / (angles[1] - angles[0])), 0, len(angles) - 1))
        for angle, angles in zip(q, centers, strict=True)
    )
