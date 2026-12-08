"""RRT-Connect in joint space (Kuffner and LaValle, 2000).

Two trees grow from the start and from the goal. In every iteration one tree
is extended by one step toward a sample, then the other tree is extended
greedily toward the new node; the trees swap roles after each iteration. When
the second tree reaches the new node, the two branches form the path.

Samples are drawn uniformly from the joint position limits. The first sample
is the goal itself, so a free direct motion is found without random sampling.
Every edge is checked by the shared collision checker.

A path that is found is a pure function of the seed. Without a time budget
(``math.inf``) the whole result is: the search then ends by success or at the
iteration limit, at the same point on every machine.

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import enum
import math
import time
from dataclasses import dataclass

import numpy as np

from movefree.collision import CollisionChecker
from movefree.config import RRTConnectConfig
from movefree.robots import RobotModel

# Number of nodes a tree has room for at first; the arrays double when they are full.
_INITIAL_CAPACITY = 256
_NO_PARENT = -1


class PlanStatus(enum.Enum):
    """Outcome of a planning query."""

    SUCCESS = "success"
    TIMEOUT = "timeout"
    ITERATION_LIMIT = "iteration_limit"
    INVALID_START = "invalid_start"
    INVALID_GOAL = "invalid_goal"
    NO_FREE_CANDIDATE = "no_free_candidate"
    """A learned planner checked all its candidates and none was collision-free."""


@dataclass(frozen=True, eq=False)
class RRTConnectResult:
    """Result of one RRT-Connect search.

    Attributes:
        status: Outcome of the search.
        path: Waypoints of shape ``(n, dof)`` from the start to the goal, both
            included, with ``n >= 2`` [rad]; ``None`` unless the search
            succeeded. Consecutive waypoints are at most ``max_extension``
            apart and the straight segments between them are collision-free.
        iterations: Number of samples that were used.
        nodes: Number of nodes in both trees.
        collision_checks: Number of configurations the collision checker was
            asked about.
        planning_time: Wall-clock time of the search [s].
    """

    status: PlanStatus
    path: np.ndarray | None
    iterations: int
    nodes: int
    collision_checks: int
    planning_time: float


class _Tree:
    """Nodes of one tree and their parents, in arrays that grow by doubling."""

    def __init__(self, root: np.ndarray) -> None:
        self._nodes = np.empty((_INITIAL_CAPACITY, root.size))
        self._parents = np.empty(_INITIAL_CAPACITY, dtype=int)
        self._nodes[0] = root
        self._parents[0] = _NO_PARENT
        self.size = 1

    def node(self, index: int) -> np.ndarray:
        """Configuration of a node."""
        return self._nodes[index]

    def nearest(self, q: np.ndarray) -> int:
        """Index of the node closest to a configuration, by Euclidean distance."""
        difference = self._nodes[: self.size] - q
        return int(np.argmin(np.einsum("ij,ij->i", difference, difference)))

    def add(self, q: np.ndarray, parent: int) -> int:
        """Adds a node and returns its index."""
        if self.size == len(self._nodes):
            self._nodes = np.concatenate([self._nodes, np.empty_like(self._nodes)])
            self._parents = np.concatenate([self._parents, np.empty_like(self._parents)])
        self._nodes[self.size] = q
        self._parents[self.size] = parent
        self.size += 1
        return self.size - 1

    def branch(self, index: int) -> np.ndarray:
        """Configurations from the root to a node, shape ``(n, dof)``."""
        indices = []
        while index != _NO_PARENT:
            indices.append(index)
            index = int(self._parents[index])
        return self._nodes[indices[::-1]]


class _Search:
    """State of one search: the checker, the limits and the counters."""

    def __init__(
        self, checker: CollisionChecker, config: RRTConnectConfig, time_budget: float
    ) -> None:
        self._checker = checker
        self._max_extension = config.max_extension
        self._started = time.perf_counter()
        self._deadline = self._started + time_budget
        self.collision_checks = 0
        self.interrupted = False

    def elapsed(self) -> float:
        """Time since the search started [s]."""
        return time.perf_counter() - self._started

    def out_of_time(self) -> bool:
        """True once the time budget is used up."""
        return time.perf_counter() >= self._deadline

    def is_free(self, q: np.ndarray) -> bool:
        """Asks the collision checker about one configuration."""
        self.collision_checks += 1
        return self._checker.is_free(q)

    def extend(self, tree: _Tree, near: int, target: np.ndarray) -> tuple[int | None, bool]:
        """Grows a tree by one step from a node toward a target.

        Returns:
            The index of the node at the end of the step, or ``None`` if the
            step is blocked, and whether that node is the target itself.
        """
        q_near = tree.node(near)
        offset = target - q_near
        distance = float(np.linalg.norm(offset))
        if distance == 0.0:
            return near, True
        reached = distance <= self._max_extension
        q_new = target if reached else q_near + offset * (self._max_extension / distance)
        # The first sample of the segment is a node of the tree, which is known to be free.
        for q in self._checker.segment_configurations(q_near, q_new)[1:]:
            if not self.is_free(q):
                return None, False
        return tree.add(q_new, near), reached

    def connect(self, tree: _Tree, target: np.ndarray) -> int | None:
        """Grows a tree step by step toward a target until it is reached or blocked.

        Returns:
            The index of the node at the target, or ``None`` if the tree was
            blocked or the time ran out before it got there; in the latter case
            ``interrupted`` is set.
        """
        node: int | None = tree.nearest(target)
        reached = False
        while node is not None and not reached:
            if self.out_of_time():
                self.interrupted = True
                return None
            node, reached = self.extend(tree, node, target)
        return node if reached else None


def rrt_connect(
    checker: CollisionChecker,
    robot: RobotModel,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    config: RRTConnectConfig,
    *,
    seed: int,
    time_budget: float,
) -> RRTConnectResult:
    """Searches a collision-free joint-space path between two configurations.

    Args:
        checker: Collision checker of the scene.
        robot: Binding of the robot to the model of the checker; samples are
            drawn from its position limits.
        q_start: Start configuration of shape ``(dof,)`` [rad].
        q_goal: Goal configuration of shape ``(dof,)`` [rad].
        config: Parameters of the search.
        seed: Seed of the random samples.
        time_budget: Wall-clock time after which the search gives up [s]; the
            check of one tree extension can overrun it slightly. ``math.inf``
            means no time limit: the iteration limit alone ends the search.

    Returns:
        The result of the search; ``path`` is set only on success. The status
        is ``TIMEOUT`` whenever the time budget cut the search short, also in
        its last iteration.

    Raises:
        ValueError: If a configuration has the wrong shape or a value that is
            not finite, or if the time budget is negative or not a number.
    """
    if math.isnan(time_budget) or time_budget < 0.0:
        raise ValueError(f"time_budget must not be negative, got {time_budget}")
    search = _Search(checker, config, time_budget)
    q_start = robot.as_configuration(q_start)
    q_goal = robot.as_configuration(q_goal)

    def result(
        status: PlanStatus, iterations: int = 0, nodes: int = 0, path: np.ndarray | None = None
    ) -> RRTConnectResult:
        return RRTConnectResult(
            status=status,
            path=path,
            iterations=iterations,
            nodes=nodes,
            collision_checks=search.collision_checks,
            planning_time=search.elapsed(),
        )

    if not search.is_free(q_start):
        return result(PlanStatus.INVALID_START)
    if not search.is_free(q_goal):
        return result(PlanStatus.INVALID_GOAL)

    rng = np.random.default_rng(seed)
    start_tree, goal_tree = _Tree(q_start), _Tree(q_goal)
    extended, connected = start_tree, goal_tree
    iterations = 0
    while iterations < config.max_iterations:
        if search.out_of_time():
            return result(PlanStatus.TIMEOUT, iterations, start_tree.size + goal_tree.size)
        iterations += 1
        sample = q_goal if iterations == 1 else _sample(rng, robot)
        new, _ = search.extend(extended, extended.nearest(sample), sample)
        if new is not None:
            meeting = search.connect(connected, extended.node(new))
            if meeting is not None:
                start_node, goal_node = (new, meeting) if extended is start_tree else (meeting, new)
                path = _join(start_tree.branch(start_node), goal_tree.branch(goal_node))
                nodes = start_tree.size + goal_tree.size
                return result(PlanStatus.SUCCESS, iterations, nodes, path)
        extended, connected = connected, extended
    # The clock may have cut the last iteration short; that is not a deterministic end.
    status = PlanStatus.TIMEOUT if search.interrupted else PlanStatus.ITERATION_LIMIT
    return result(status, iterations, start_tree.size + goal_tree.size)


def _sample(rng: np.random.Generator, robot: RobotModel) -> np.ndarray:
    """Draws a configuration uniformly from the joint position limits."""
    return rng.uniform(robot.position_lower, robot.position_upper)


def _join(from_start: np.ndarray, from_goal: np.ndarray) -> np.ndarray:
    """Joins the two branches that meet in the same configuration into one path."""
    path = np.concatenate([from_start, from_goal[-2::-1]])
    if len(path) == 1:
        # Start and goal are the same configuration; a path still has two ends.
        path = np.concatenate([path, path])
    return path
