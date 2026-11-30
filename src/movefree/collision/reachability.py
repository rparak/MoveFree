"""Proof that a goal configuration cannot be reached, from the first joints alone.

The links that only the first ``k`` joints move (for the UR5e and ``k = 2``:
the shoulder and the upper arm) must get from their start pose to their goal
pose whatever the other joints do. Their free space has ``k`` dimensions and
is searched on a grid. If start and goal are not connected in it, no
collision-free path to the goal configuration exists for the whole robot.

The test errs on one side only. A grid cell counts as blocked only if every
configuration in it is in contact with an obstacle, with a safety margin of
zero; the floor, the other links and collisions of the robot with itself are
ignored. "Not connected" is therefore a proof, up to the exactness of the
distances; "connected" proves nothing.

The search is lazy: it walks from the cell of the start toward the cell of
the goal and measures a cell only when it gets there. A goal that can be
reached is found after a few hundred to a few thousand cells. A goal that
cannot be reached is proven so when the whole region of the start has been
walked, which costs about as much as measuring the grid.

The proof is about the goal as a vector of joint angles. A joint turned by a
full turn puts the robot in the same pose, and that other goal can lie on the
reachable side when the given one does not, so the result also says whether
such an equivalent goal is connected to the start.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from movefree.collision.checker import UnsupportedGeometryError
from movefree.collision.geometry import segments_cross_boxes
from movefree.robots import RobotModel

_WORLD_BODY_ID = 0
_FULL_TURN = 2.0 * math.pi
# Angles that differ by less than this are the same grid angle after wrapping, and a joint
# range this close to a whole number of turns counts as that many turns.
_ANGLE_RESOLUTION = 1e-9
# States of a pose in the memory of the search.
_UNKNOWN, _FREE, _BLOCKED = -1, 0, 1

Cell = tuple[int, ...]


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
        measured_cells: Number of distinct poses whose contact with the
            obstacles was measured.
        slack: Largest distance a point of the links can move between the
            center of a cell and any configuration in it [m].
    """

    connected: bool
    connected_by_full_turns: bool
    joint_count: int
    cells: int
    measured_cells: int
    slack: float


class PrefixRegions:
    """The free space of the first joints of one scene, searched on demand.

    The grid depends on the obstacles only. One instance remembers every cell
    it has measured and every region it has walked completely, so it answers
    for any number of start and goal pairs of a scene.
    """

    def __init__(
        self, model: mujoco.MjModel, robot: RobotModel, *, joint_count: int, max_cell_size: float
    ) -> None:
        """Prepares the grid over the first joints of a scene; no cell is measured yet.

        Args:
            model: Model of the scene.
            robot: Binding of the robot to this model.
            joint_count: Number of joints to search, counted from the base.
                The number of cells grows with its power.
            max_cell_size: Largest edge of a grid cell [rad].

        Raises:
            ValueError: If ``joint_count`` or ``max_cell_size`` is out of range.
            UnsupportedGeometryError: If a link moved by the first joints is
                not a capsule or an obstacle is not a box; distances are
                verified for these shapes only, as in the collision checker.
        """
        if not 1 <= joint_count <= robot.dof:
            raise ValueError(f"joint_count must lie within 1 and {robot.dof}, got {joint_count}")
        if not (math.isfinite(max_cell_size) and max_cell_size > 0.0):
            raise ValueError(f"max_cell_size must be positive and finite, got {max_cell_size}")
        self._model = model
        self._robot = robot
        self._joint_count = joint_count
        self._data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, self._data)

        joints = [_joint_id(model, name) for name in robot.config.joint_names[:joint_count]]
        self._capsules = _prefix_capsules(model, joints)
        self._boxes = _obstacle_boxes(model)
        self._qpos_indices = robot.qpos_indices[:joint_count]

        # Every joint range is cut into equal cells; a cell reaches half a cell size from
        # its center, so the cells cover the range and a path can only pass between
        # neighbours.
        lower = robot.position_lower[:joint_count]
        upper = robot.position_upper[:joint_count]
        steps = [_steps(high - low, max_cell_size) for low, high in zip(lower, upper, strict=True)]
        cell_sizes = (upper - lower) / steps
        self._centers = tuple(
            low + size * np.arange(count + 1)
            for low, size, count in zip(lower, cell_sizes, steps, strict=True)
        )
        self._shape = tuple(len(angles) for angles in self._centers)
        self._slack = float(_slack(model, self._data, joints, self._capsules, cell_sizes / 2.0))

        # A joint turned by a full turn puts its links in the same place, so every distinct
        # pose is measured once: for every joint, the pose number of each of its cells.
        self._pose_of_cell = []
        self._angle_of_pose = []
        for angles in self._centers:
            # In whole units of the resolution; an angle just below a full turn is the pose 0.
            wrapped = np.round(np.mod(angles, _FULL_TURN) / _ANGLE_RESOLUTION).astype(
                np.int64
            ) % round(_FULL_TURN / _ANGLE_RESOLUTION)
            _, first, pose = np.unique(wrapped, return_index=True, return_inverse=True)
            self._pose_of_cell.append(pose)
            self._angle_of_pose.append(angles[first])
        self._state = np.full([len(angles) for angles in self._angle_of_pose], _UNKNOWN, np.int8)
        # Cells that touch, also at a corner, are neighbours.
        self._steps_to_neighbours = [
            step for step in itertools.product((-1, 0, 1), repeat=joint_count) if any(step)
        ]
        # The number of the region of every cell that lies in a completely walked region;
        # 0 for all other cells.
        self._region = np.zeros(self._shape, dtype=np.int32)
        self._walked_regions = 0

    @property
    def centers(self) -> tuple[np.ndarray, ...]:
        """For every searched joint the angles of its cell centers [rad]."""
        return self._centers

    @property
    def slack(self) -> float:
        """Largest distance a point of the links moves between a cell center and its cell [m]."""
        return self._slack

    @property
    def cells(self) -> int:
        """Number of grid cells within the joint limits."""
        return math.prod(self._shape)

    @property
    def measured_cells(self) -> int:
        """Number of distinct poses whose contact with the obstacles has been measured."""
        return int(np.count_nonzero(self._state != _UNKNOWN))

    def cell_of(self, q: np.ndarray) -> Cell:
        """Index of the cell whose center is nearest to a configuration.

        Args:
            q: Configuration of shape ``(dof,)`` [rad].

        Returns:
            One index per searched joint.
        """
        return _cell(self._robot.as_configuration(q)[: self._joint_count], self._centers)

    def is_blocked(self, cell: Cell) -> bool:
        """Tells whether every configuration of a cell is in contact with an obstacle.

        Args:
            cell: Index of the cell, one per searched joint.

        Returns:
            True if the links moved by the first joints touch an obstacle
            wherever they are within the cell.

        Raises:
            ValueError: If the cell lies outside the grid.
        """
        if len(cell) != self._joint_count or not all(
            0 <= index < size for index, size in zip(cell, self._shape, strict=False)
        ):
            raise ValueError(f"cell {cell} lies outside the grid of shape {self._shape}")
        pose = tuple(
            int(poses[index]) for poses, index in zip(self._pose_of_cell, cell, strict=True)
        )
        if self._state[pose] == _UNKNOWN:
            self._data.qpos[:] = self._model.qpos0
            for qpos_index, angles, number in zip(
                self._qpos_indices, self._angle_of_pose, pose, strict=True
            ):
                self._data.qpos[qpos_index] = angles[number]
            mujoco.mj_kinematics(self._model, self._data)
            in_contact = _in_contact_everywhere(
                self._model, self._data, self._capsules, self._boxes, self._slack
            )
            self._state[pose] = _BLOCKED if in_contact else _FREE
        return bool(self._state[pose] == _BLOCKED)

    def connected(self, q_start: np.ndarray, q_goal: np.ndarray) -> bool:
        """Tells whether the first joints can get from a start to a goal.

        Args:
            q_start: Start configuration of shape ``(dof,)`` [rad].
            q_goal: Goal configuration of shape ``(dof,)`` [rad].

        Returns:
            False if start and goal lie in different regions, which proves
            that no path to the goal configuration exists. True proves nothing.
        """
        return self._cells_connected(self.cell_of(q_start), self.cell_of(q_goal))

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
        start = self.cell_of(q_start)
        goal = self._robot.as_configuration(q_goal)[: self._joint_count]
        lower = self._robot.position_lower[: self._joint_count]
        upper = self._robot.position_upper[: self._joint_count]
        turns = [
            [turn for turn in (-1, 0, 1) if low <= angle + turn * _FULL_TURN <= high]
            for angle, low, high in zip(goal, lower, upper, strict=True)
        ]
        return any(
            self._cells_connected(start, _cell(goal + _FULL_TURN * np.array(shift), self._centers))
            for shift in itertools.product(*turns)
            if any(shift)
        )

    def _cells_connected(self, start: Cell, goal: Cell) -> bool:
        """Walks from a cell toward another one until it is there or nothing is left to try."""
        if self._region[start]:
            return bool(self._region[goal] == self._region[start])
        if self.is_blocked(start) or self.is_blocked(goal):
            return False

        def distance_to_goal(cell: Cell) -> int:
            return max(abs(index - target) for index, target in zip(cell, goal, strict=True))

        # Cells that the walk has looked at, and those of them that are free.
        seen = np.zeros(self._shape, dtype=bool)
        free = np.zeros(self._shape, dtype=bool)
        seen[start] = free[start] = True
        # The cells still to continue from, nearest to the goal first.
        frontier = [(distance_to_goal(start), start)]
        while frontier:
            _, cell = heapq.heappop(frontier)
            if cell == goal:
                return True
            for step in self._steps_to_neighbours:
                neighbour = tuple(index + move for index, move in zip(cell, step, strict=True))
                inside = all(
                    0 <= index < size for index, size in zip(neighbour, self._shape, strict=True)
                )
                if not inside or seen[neighbour]:
                    continue
                seen[neighbour] = True
                if not self.is_blocked(neighbour):
                    free[neighbour] = True
                    heapq.heappush(frontier, (distance_to_goal(neighbour), neighbour))
        # The whole region of the start has been walked, and the goal is not in it.
        self._walked_regions += 1
        self._region[free] = self._walked_regions
        return False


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
        UnsupportedGeometryError: See ``PrefixRegions``.
    """
    regions = PrefixRegions(model, robot, joint_count=joint_count, max_cell_size=max_cell_size)
    connected = regions.connected(q_start, q_goal)
    return PrefixReachability(
        connected=connected,
        connected_by_full_turns=regions.connected_by_full_turns(q_start, q_goal),
        joint_count=joint_count,
        cells=regions.cells,
        measured_cells=regions.measured_cells,
        slack=regions.slack,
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
