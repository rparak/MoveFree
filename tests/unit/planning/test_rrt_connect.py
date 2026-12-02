"""Tests of RRT-Connect on the analytic test arm.

Geometry of the arm at the zero configuration (see tests/fixtures/arm3/arm3.xml):
all links lie along the world x-axis at z = 0.5; link_1 spans x in [0, 0.4],
link_2 [0.4, 0.7] and link_3 [0.7, 1.0]. joint_1 turns the arm about the
vertical axis, joint_2 and joint_3 pitch the outer links.
"""

from __future__ import annotations

import math
import types
from collections.abc import Callable, Sequence
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig, RRTConnectConfig
from movefree.planning import PlanStatus, RRTConnectResult, rrt, rrt_connect
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, build_scene_model

SAFETY_MARGIN = 0.01
# Fine enough that no point of the arm (reach 1 m, three joints) moves more than 4 mm
# between two checked configurations, well below the safety margin.
MAX_JOINT_STEP = 0.002
# Step of the independent check of a path; not a multiple of the step of the checker.
INDEPENDENT_STEP = 0.003
CONFIG = RRTConnectConfig(max_extension=0.2, max_iterations=5000)
# The tests run without a time limit unless they test the time budget, with a fake clock.
NO_TIME_LIMIT = math.inf

# A plate in the plane y = 0 in front of link_3: x in [0.7, 0.9], z in [0.4, 0.6]. Turning
# joint_1 from one side to the other is blocked; the outer links must pitch around it.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
# A wall in the plane y = 0 from the floor to z = 1.5, for x in [0.2, 1.4]. link_1 is
# horizontal at z = 0.5 and only turns about the vertical axis, so it cannot pass the wall;
# the limits of joint_1 (+-3.0 rad) do not let it go around the back either.
WALL = Obstacle(position=(0.8, 0.0, 0.75), size=(0.01, 1.2, 1.5), yaw=math.pi / 2)
LEFT = np.array([-0.5, 0.0, 0.0])
RIGHT = np.array([0.5, 0.0, 0.0])

Oracle = Callable[[mujoco.MjModel, np.ndarray, Sequence[str]], object]


class Problem:
    """A scene of the test arm with its model, robot binding and checker."""

    def __init__(self, robot: RobotConfig, root: Path, obstacles: Sequence[Obstacle]) -> None:
        self.model = build_scene_model(robot, obstacles, root)
        self.robot = RobotModel.from_model(self.model, robot)
        self.checker = CollisionChecker(
            self.model,
            self.robot,
            CollisionConfig(
                max_joint_step=MAX_JOINT_STEP, safety_margin=SAFETY_MARGIN, clearance_cutoff=1.0
            ),
        )

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        seed: int = 0,
        config: RRTConnectConfig = CONFIG,
        time_budget: float = NO_TIME_LIMIT,
    ) -> RRTConnectResult:
        return rrt_connect(
            self.checker,
            self.robot,
            q_start,
            q_goal,
            config,
            seed=seed,
            time_budget=time_budget,
        )


@pytest.fixture
def make_problem(arm3: RobotConfig, fixtures_root: Path) -> Callable[..., Problem]:
    def _make(*obstacles: Obstacle) -> Problem:
        return Problem(arm3, fixtures_root, obstacles)

    return _make


def dense(path: np.ndarray, max_joint_step: float) -> np.ndarray:
    """Samples a path so that no joint changes by more than a step between neighbours."""
    pieces = []
    for q_from, q_to in zip(path[:-1], path[1:], strict=True):
        steps = max(1, math.ceil(float(np.max(np.abs(q_to - q_from))) / max_joint_step))
        pieces.append(np.linspace(q_from, q_to, steps + 1))
    return np.concatenate(pieces)


def test_path_around_a_plate_is_free_by_independent_geometry(
    make_problem: Callable[..., Problem], oracle: Oracle
) -> None:
    problem = make_problem(PLATE)

    result = problem.plan(LEFT, RIGHT)

    assert result.status is PlanStatus.SUCCESS
    path = result.path
    assert path.shape[1] == 3 and len(path) > 2
    assert path[0].tolist() == LEFT.tolist()
    assert path[-1].tolist() == RIGHT.tolist()
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert np.all(steps <= CONFIG.max_extension + 1e-12)
    assert np.all(path >= problem.robot.position_lower)
    assert np.all(path <= problem.robot.position_upper)
    # The plate is really in the way: the direct motion is blocked.
    assert not problem.checker.is_segment_free(LEFT, RIGHT)
    # Not through the checker, and at other configurations than the planner checked:
    # obstacles, floor and the arm itself stay clear of the path. Between two checked
    # configurations no point of the arm moves more than 4 mm, so 6 mm must remain.
    clearances = [oracle(problem.model, q, ()).smallest for q in dense(path, INDEPENDENT_STEP)]
    assert min(clearances) > SAFETY_MARGIN / 2.0


def test_free_direct_motion_is_found_with_the_first_sample(
    make_problem: Callable[..., Problem],
) -> None:
    result = make_problem().plan(LEFT, RIGHT)

    assert result.status is PlanStatus.SUCCESS
    assert result.iterations == 1
    # All waypoints lie on the straight line, in order.
    along = (result.path - LEFT) / (RIGHT - LEFT)[0]
    assert np.allclose(along[:, 1:], 0.0)
    assert np.all(np.diff(along[:, 0]) > 0.0)
    assert along[0, 0] == 0.0 and along[-1, 0] == 1.0


def test_same_seed_gives_the_same_path_and_another_seed_another_path(
    make_problem: Callable[..., Problem],
) -> None:
    problem = make_problem(PLATE)

    first = problem.plan(LEFT, RIGHT, seed=3)
    again = make_problem(PLATE).plan(LEFT, RIGHT, seed=3)
    other = problem.plan(LEFT, RIGHT, seed=4)

    assert first.status is again.status is other.status is PlanStatus.SUCCESS
    assert np.array_equal(first.path, again.path)
    assert (first.iterations, first.nodes, first.collision_checks) == (
        again.iterations,
        again.nodes,
        again.collision_checks,
    )
    assert first.path.shape != other.path.shape or not np.array_equal(first.path, other.path)


def test_counters_describe_the_search(
    make_problem: Callable[..., Problem], monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = make_problem(PLATE)
    calls = []
    is_free = problem.checker.is_free
    monkeypatch.setattr(problem.checker, "is_free", lambda q: calls.append(1) or is_free(q))

    result = problem.plan(LEFT, RIGHT)

    assert result.collision_checks == len(calls) > 2
    assert 1 < result.iterations <= CONFIG.max_iterations
    # Every waypoint is a node; the node where the trees meet is in both trees.
    assert result.nodes >= len(result.path) + 1
    assert result.planning_time > 0.0


def test_unsolvable_problem_ends_at_the_iteration_limit(
    make_problem: Callable[..., Problem], monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = make_problem(WALL)
    assert problem.checker.is_free(LEFT) and problem.checker.is_free(RIGHT)
    samples = []
    draw = rrt._sample
    monkeypatch.setattr(rrt, "_sample", lambda rng, robot: samples.append(1) or draw(rng, robot))

    result = problem.plan(LEFT, RIGHT, config=RRTConnectConfig(0.2, max_iterations=40))

    assert result.status is PlanStatus.ITERATION_LIMIT
    assert result.path is None
    assert result.iterations == 40
    # The first of the 40 samples is the goal; the others are random.
    assert len(samples) == 39
    assert result.nodes > 2


def test_more_iterations_search_further(make_problem: Callable[..., Problem]) -> None:
    problem = make_problem(WALL)

    short = problem.plan(LEFT, RIGHT, config=RRTConnectConfig(0.2, max_iterations=20))
    long = problem.plan(LEFT, RIGHT, config=RRTConnectConfig(0.2, max_iterations=21))

    assert (short.iterations, long.iterations) == (20, 21)
    assert long.collision_checks > short.collision_checks
    assert long.nodes >= short.nodes


class FakeClock:
    """A clock that advances by one second every time it is read."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        self.now += 1.0
        return self.now


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """Replaces the clock of the search, so that time budgets are exact and repeatable."""
    clock = FakeClock()
    monkeypatch.setattr(rrt, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    return clock


def test_time_budget_ends_an_unsolvable_search(
    make_problem: Callable[..., Problem], fake_clock: FakeClock
) -> None:
    budget = 200.0

    result = make_problem(WALL).plan(
        LEFT, RIGHT, config=RRTConnectConfig(0.2, max_iterations=10**9), time_budget=budget
    )

    assert result.status is PlanStatus.TIMEOUT
    assert result.path is None
    assert result.iterations > 1 and result.nodes > 2
    # The clock is read once per iteration and once per extension of a connect, so the
    # search notices the end of the budget at the first reading after it.
    assert budget <= result.planning_time <= budget + 3.0


def test_search_cut_short_in_its_last_iteration_is_a_timeout(
    make_problem: Callable[..., Problem], fake_clock: FakeClock
) -> None:
    problem = make_problem(WALL)
    config = RRTConnectConfig(0.2, max_iterations=3)

    uncut = problem.plan(LEFT, RIGHT, config=config, time_budget=NO_TIME_LIMIT)
    fake_clock.now = 0.0
    # Five readings of the clock: the budget ends inside the connect of the third iteration.
    cut = problem.plan(LEFT, RIGHT, config=config, time_budget=5.0)

    assert uncut.status is PlanStatus.ITERATION_LIMIT
    assert cut.status is PlanStatus.TIMEOUT
    assert uncut.iterations == cut.iterations == 3
    assert cut.collision_checks < uncut.collision_checks


def test_generous_time_budget_does_not_change_the_search(
    make_problem: Callable[..., Problem], fake_clock: FakeClock
) -> None:
    problem = make_problem(PLATE)

    unlimited = problem.plan(LEFT, RIGHT, time_budget=NO_TIME_LIMIT)
    limited = problem.plan(LEFT, RIGHT, time_budget=1e9)

    assert limited.status is unlimited.status is PlanStatus.SUCCESS
    assert np.array_equal(limited.path, unlimited.path)
    assert limited.collision_checks == unlimited.collision_checks


def test_no_time_means_no_search(make_problem: Callable[..., Problem]) -> None:
    result = make_problem(PLATE).plan(LEFT, RIGHT, time_budget=0.0)

    assert result.status is PlanStatus.TIMEOUT
    assert result.iterations == 0
    assert result.path is None


@pytest.mark.parametrize("time_budget", [-1.0, math.nan])
def test_time_budget_must_be_a_non_negative_number(
    make_problem: Callable[..., Problem], time_budget: float
) -> None:
    with pytest.raises(ValueError, match="time_budget must not be negative"):
        make_problem().plan(LEFT, RIGHT, time_budget=time_budget)


@pytest.mark.parametrize(
    ("q_start", "q_goal", "status"),
    [
        # link_3 lies in the plate at the zero configuration.
        (np.zeros(3), RIGHT, PlanStatus.INVALID_START),
        (LEFT, np.zeros(3), PlanStatus.INVALID_GOAL),
        # joint_1 is limited to +-3.0 rad.
        (np.array([3.1, 0.0, 0.0]), RIGHT, PlanStatus.INVALID_START),
        (LEFT, np.array([-3.1, 0.0, 0.0]), PlanStatus.INVALID_GOAL),
    ],
)
def test_blocked_or_out_of_limits_ends_are_reported(
    make_problem: Callable[..., Problem],
    q_start: np.ndarray,
    q_goal: np.ndarray,
    status: PlanStatus,
) -> None:
    result = make_problem(PLATE).plan(q_start, q_goal)

    assert result.status is status
    assert result.path is None
    assert result.iterations == 0 and result.nodes == 0


def test_equal_start_and_goal_give_a_path_with_two_ends(
    make_problem: Callable[..., Problem],
) -> None:
    result = make_problem(PLATE).plan(LEFT, LEFT)

    assert result.status is PlanStatus.SUCCESS
    assert result.path.tolist() == [LEFT.tolist(), LEFT.tolist()]


def test_goal_within_one_extension_gives_the_two_ends_only(
    make_problem: Callable[..., Problem],
) -> None:
    near = LEFT + np.array([0.05, 0.02, 0.0])

    result = make_problem(PLATE).plan(LEFT, near)

    assert result.status is PlanStatus.SUCCESS
    assert result.path.tolist() == [LEFT.tolist(), near.tolist()]


@pytest.mark.parametrize("q", [np.zeros(2), np.zeros((1, 3)), np.array([0.0, math.nan, 0.0])])
def test_malformed_configurations_are_rejected(
    make_problem: Callable[..., Problem], q: np.ndarray
) -> None:
    problem = make_problem()

    with pytest.raises(ValueError, match="configuration"):
        problem.plan(q, RIGHT)
    with pytest.raises(ValueError, match="configuration"):
        problem.plan(LEFT, q)


def test_samples_cover_the_joint_limits_and_nothing_else(
    make_problem: Callable[..., Problem],
) -> None:
    robot = make_problem().robot
    rng = np.random.default_rng(0)

    samples = np.array([rrt._sample(rng, robot) for _ in range(2000)])

    lower, upper = robot.position_lower, robot.position_upper
    assert samples.shape == (2000, 3)
    assert np.all(samples >= lower) and np.all(samples <= upper)
    # Uniform over the whole range of every joint: both ends are reached within 1 %.
    assert np.all(samples.min(axis=0) < lower + 0.01 * (upper - lower))
    assert np.all(samples.max(axis=0) > upper - 0.01 * (upper - lower))
    assert samples.mean(axis=0) == pytest.approx((lower + upper) / 2.0, abs=0.2)


def test_tree_keeps_nodes_and_parents_when_its_arrays_grow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rrt, "_INITIAL_CAPACITY", 2)
    rng = np.random.default_rng(0)
    nodes = [rng.uniform(-1.0, 1.0, size=3)]
    parents = [-1]
    tree = rrt._Tree(nodes[0])

    for _ in range(70):
        parent = int(rng.integers(len(nodes)))
        nodes.append(rng.uniform(-1.0, 1.0, size=3))
        parents.append(parent)
        assert tree.add(nodes[-1], parent) == len(nodes) - 1

    assert tree.size == 71
    for index in range(len(nodes)):
        assert tree.node(index).tolist() == nodes[index].tolist()
        expected = []
        current = index
        while current != -1:
            expected.append(nodes[current].tolist())
            current = parents[current]
        assert tree.branch(index).tolist() == expected[::-1]


def test_nearest_node_is_found_by_euclidean_distance() -> None:
    tree = rrt._Tree(np.array([0.0, 0.0, 0.0]))
    tree.add(np.array([1.0, 0.0, 0.0]), 0)
    tree.add(np.array([0.0, 2.0, 0.0]), 0)
    tree.add(np.array([0.6, 0.6, 0.6]), 1)

    assert tree.nearest(np.array([0.9, 0.1, 0.0])) == 1
    assert tree.nearest(np.array([0.1, 1.5, 0.2])) == 2
    assert tree.nearest(np.array([0.5, 0.5, 0.5])) == 3
    assert tree.nearest(np.array([-5.0, -5.0, -5.0])) == 0
    # A tie goes to the older node: (0.5, 0, 0) is as far from node 0 as from node 1.
    assert tree.nearest(np.array([0.5, 0.0, 0.0])) == 0
    # Room that the arrays have beyond the nodes is not searched.
    assert tree.size == 4


def test_path_is_right_when_the_trees_outgrow_their_arrays(
    make_problem: Callable[..., Problem], monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = make_problem(PLATE).plan(LEFT, RIGHT, seed=5)
    monkeypatch.setattr(rrt, "_INITIAL_CAPACITY", 1)
    problem = make_problem(PLATE)

    result = problem.plan(LEFT, RIGHT, seed=5)

    assert result.nodes > 4
    assert np.array_equal(result.path, reference.path)
    for q_from, q_to in zip(result.path[:-1], result.path[1:], strict=True):
        assert problem.checker.is_segment_free(q_from, q_to)
