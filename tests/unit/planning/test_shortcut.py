"""Tests of shortcut and prune on the analytic test arm.

Geometry as in test_rrt_connect.py: at the zero configuration the arm lies
along the world x-axis at z = 0.5; a plate in the plane y = 0 in front of
link_3 blocks the turn of joint_1 from one side to the other, and the outer
links must pitch around it.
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
from movefree.config import CollisionConfig, RobotConfig, RRTConnectConfig, ShortcutConfig
from movefree.planning import (
    PlanStatus,
    path_length,
    prune,
    rrt_connect,
    shortcut,
    shortcut_and_prune,
    shorten,
)
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, build_scene_model

SAFETY_MARGIN = 0.01
# No point of the arm moves more than 4 mm between two checked configurations.
MAX_JOINT_STEP = 0.002
# Step of the independent check of a path; not a multiple of the step of the checker.
INDEPENDENT_STEP = 0.003
CONFIG = ShortcutConfig(max_iterations=60)
NO_TIME_LIMIT = math.inf

PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
LEFT = np.array([-0.5, 0.0, 0.0])
RIGHT = np.array([0.5, 0.0, 0.0])
# Over the plate by hand: pitch the outer links up by 0.6 rad (a negative angle), turn,
# and pitch down again. The plate reaches up to z = 0.6 from x = 0.7 on; the links rise
# from (0.4, 0.5) and clear its top edge by 0.3 sin(a) - 0.1 cos(a) - 0.03, which keeps the
# safety margin only for a pitch a of more than 0.45 rad.
RAISED = -0.6
AROUND_THE_PLATE = np.array([LEFT, [-0.5, RAISED, 0.0], [0.5, RAISED, 0.0], RIGHT])

Oracle = Callable[[mujoco.MjModel, np.ndarray, Sequence[str]], object]
MakeChecker = Callable[..., tuple[mujoco.MjModel, RobotModel, CollisionChecker]]


@pytest.fixture
def make_checker(arm3: RobotConfig, fixtures_root: Path) -> MakeChecker:
    def _make(*obstacles: Obstacle) -> tuple[mujoco.MjModel, RobotModel, CollisionChecker]:
        model = build_scene_model(arm3, obstacles, fixtures_root)
        robot = RobotModel.from_model(model, arm3)
        config = CollisionConfig(
            max_joint_step=MAX_JOINT_STEP, safety_margin=SAFETY_MARGIN, clearance_cutoff=1.0
        )
        return model, robot, CollisionChecker(model, robot, config)

    return _make


def with_midpoints(path: np.ndarray, pieces: int) -> np.ndarray:
    """The same path with every segment cut into equal pieces."""
    cut = [np.linspace(a, b, pieces + 1)[:-1] for a, b in zip(path[:-1], path[1:], strict=True)]
    return np.concatenate([*cut, path[-1:]])


def every_segment_is_accepted(checker: CollisionChecker, path: np.ndarray) -> bool:
    return all(checker.is_segment_free(a, b) for a, b in zip(path[:-1], path[1:], strict=True))


def dense(path: np.ndarray, max_joint_step: float) -> np.ndarray:
    pieces = []
    for q_from, q_to in zip(path[:-1], path[1:], strict=True):
        steps = max(1, math.ceil(float(np.max(np.abs(q_to - q_from))) / max_joint_step))
        pieces.append(np.linspace(q_from, q_to, steps + 1))
    return np.concatenate(pieces)


def test_hand_made_path_around_the_plate_is_valid(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker(PLATE)

    assert every_segment_is_accepted(checker, AROUND_THE_PLATE)
    assert not checker.is_segment_free(LEFT, RIGHT)


def test_path_length_is_the_sum_of_the_segment_lengths() -> None:
    path = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 4.0, 2.0]])

    assert path_length(path) == pytest.approx(5.0 + 2.0)
    assert path_length(path[:1]) == 0.0


def test_prune_joins_the_ends_directly_in_free_space(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker()
    detour = np.array([LEFT, [-0.2, 0.6, 0.3], [0.1, -0.4, 0.5], [0.3, 0.2, -0.2], RIGHT])

    assert prune(checker, detour, time_budget=NO_TIME_LIMIT).tolist() == [
        LEFT.tolist(),
        RIGHT.tolist(),
    ]


def test_prune_keeps_a_corner_that_the_plate_makes_necessary(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker(PLATE)

    # Neither corner can be cut: the links would cross the plate half raised.
    assert (
        prune(checker, AROUND_THE_PLATE, time_budget=NO_TIME_LIMIT).tolist()
        == AROUND_THE_PLATE.tolist()
    )


def test_pruned_path_is_a_valid_subset_from_which_nothing_more_can_be_dropped(
    make_checker: MakeChecker,
) -> None:
    _, _, checker = make_checker(PLATE)
    path = with_midpoints(AROUND_THE_PLATE, 4)

    pruned = prune(checker, path, time_budget=NO_TIME_LIMIT)

    assert len(pruned) < len(path)
    assert pruned[0].tolist() == LEFT.tolist() and pruned[-1].tolist() == RIGHT.tolist()
    # A subset of the waypoints, in their order.
    positions = [path.tolist().index(q) for q in pruned.tolist()]
    assert positions == sorted(positions)
    assert every_segment_is_accepted(checker, pruned)
    # From every kept waypoint no later waypoint than the next kept one can be reached, so
    # no waypoint of the result can be dropped.
    for position, following in zip(positions[:-1], positions[1:], strict=True):
        for later in range(following + 1, len(path)):
            assert not checker.is_segment_free(path[position], path[later])


def test_prune_drops_repeated_waypoints_but_keeps_two_ends(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker()

    assert prune(
        checker, np.array([LEFT, LEFT, RIGHT, RIGHT]), time_budget=NO_TIME_LIMIT
    ).tolist() == [
        LEFT.tolist(),
        RIGHT.tolist(),
    ]
    assert prune(checker, np.array([LEFT, LEFT, LEFT]), time_budget=NO_TIME_LIMIT).tolist() == [
        LEFT.tolist(),
        LEFT.tolist(),
    ]


def test_shortcut_shortens_a_detour_and_keeps_the_ends(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker()
    detour = np.array([LEFT, [-0.2, 1.0, 0.3], [0.1, -0.8, 0.5], [0.3, 0.9, -0.2], RIGHT])

    shortened = shortcut(checker, detour, CONFIG, seed=0, time_budget=NO_TIME_LIMIT)

    assert shortened[0].tolist() == LEFT.tolist()
    assert shortened[-1].tolist() == RIGHT.tolist()
    # Nothing is in the way: 60 shortcuts bring the path close to the straight line.
    assert path_length(shortened) < 1.1 * float(np.linalg.norm(RIGHT - LEFT))
    assert path_length(detour) > 4.0


def test_shortcut_of_a_search_result_stays_free_by_independent_geometry(
    make_checker: MakeChecker, oracle: Oracle
) -> None:
    model, robot, checker = make_checker(PLATE)
    found = rrt_connect(
        checker,
        robot,
        LEFT,
        RIGHT,
        RRTConnectConfig(max_extension=0.2, max_iterations=5000),
        seed=0,
        time_budget=NO_TIME_LIMIT,
    )
    assert found.status is PlanStatus.SUCCESS

    shortened = shortcut(checker, found.path, CONFIG, seed=0, time_budget=NO_TIME_LIMIT)
    pruned = prune(checker, shortened, time_budget=NO_TIME_LIMIT)

    assert path_length(shortened) < 0.9 * path_length(found.path)
    assert path_length(pruned) <= path_length(shortened) + 1e-12
    assert len(pruned) < len(found.path)
    for path in (shortened, pruned):
        assert path[0].tolist() == LEFT.tolist() and path[-1].tolist() == RIGHT.tolist()
        assert np.all(path >= robot.position_lower) and np.all(path <= robot.position_upper)
        # Every segment passes the checker as exactly that segment.
        assert every_segment_is_accepted(checker, path)
        # Not through the checker, at other configurations than it tested.
        clearances = [oracle(model, q, ()).smallest for q in dense(path, INDEPENDENT_STEP)]
        assert min(clearances) > SAFETY_MARGIN / 2.0
    # The plate is still in the way: the result is not the straight line.
    assert path_length(pruned) > float(np.linalg.norm(RIGHT - LEFT)) + 0.1


def test_shortcut_never_lengthens_a_path(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker(PLATE)
    path = with_midpoints(AROUND_THE_PLATE, 3)

    lengths = [
        path_length(
            shortcut(checker, path, ShortcutConfig(iterations), seed=2, time_budget=NO_TIME_LIMIT)
        )
        for iterations in (0, 1, 5, 20, 80)
    ]

    assert lengths[0] == pytest.approx(path_length(path))
    assert all(
        later <= earlier + 1e-12 for earlier, later in zip(lengths, lengths[1:], strict=False)
    )
    assert lengths[-1] < lengths[0]


def test_shortcut_is_a_pure_function_of_the_seed(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker(PLATE)
    path = with_midpoints(AROUND_THE_PLATE, 3)

    first = shortcut(checker, path, CONFIG, seed=4, time_budget=NO_TIME_LIMIT)
    again = shortcut(checker, path, CONFIG, seed=4, time_budget=NO_TIME_LIMIT)
    other = shortcut(checker, path, CONFIG, seed=5, time_budget=NO_TIME_LIMIT)

    assert np.array_equal(first, again)
    assert first.shape != other.shape or not np.array_equal(first, other)


def test_shortcut_does_not_change_its_input(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker(PLATE)
    path = with_midpoints(AROUND_THE_PLATE, 3)
    before = path.copy()

    shortcut(checker, path, CONFIG, seed=0, time_budget=NO_TIME_LIMIT)
    prune(checker, path, time_budget=NO_TIME_LIMIT)

    assert np.array_equal(path, before)


def test_shortcut_without_iterations_or_time_returns_the_path(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker(PLATE)

    unchanged = shortcut(checker, AROUND_THE_PLATE, ShortcutConfig(0), seed=0, time_budget=1.0)
    no_time = shortcut(checker, AROUND_THE_PLATE, CONFIG, seed=0, time_budget=0.0)

    assert np.array_equal(unchanged, AROUND_THE_PLATE)
    assert np.array_equal(no_time, AROUND_THE_PLATE)


def test_time_budget_stops_the_shortcut_early(
    make_checker: MakeChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, checker = make_checker(PLATE)
    path = with_midpoints(AROUND_THE_PLATE, 3)
    ticks = iter(range(10**6))
    # A clock that advances by one second every time it is read: once at the start and
    # once per iteration.
    fake = types.SimpleNamespace(perf_counter=lambda: float(next(ticks)))
    monkeypatch.setattr(shorten, "time", fake)

    three = shortcut(checker, path, ShortcutConfig(1000), seed=0, time_budget=3.5)

    monkeypatch.undo()
    expected = shortcut(checker, path, ShortcutConfig(3), seed=0, time_budget=NO_TIME_LIMIT)
    assert np.array_equal(three, expected)


@pytest.mark.parametrize("time_budget", [-1.0, math.nan])
def test_time_budget_must_be_a_non_negative_number(
    make_checker: MakeChecker, time_budget: float
) -> None:
    _, _, checker = make_checker()

    with pytest.raises(ValueError, match="time_budget must not be negative"):
        shortcut(checker, AROUND_THE_PLATE, CONFIG, seed=0, time_budget=time_budget)


@pytest.mark.parametrize("path", [np.zeros((1, 3)), np.zeros(3), np.zeros((2, 2, 3))])
def test_malformed_path_is_rejected(make_checker: MakeChecker, path: np.ndarray) -> None:
    _, _, checker = make_checker()

    with pytest.raises(ValueError, match="expected a path of shape"):
        shortcut(checker, path, CONFIG, seed=0, time_budget=NO_TIME_LIMIT)
    with pytest.raises(ValueError, match="expected a path of shape"):
        prune(checker, path, time_budget=NO_TIME_LIMIT)


def test_time_budget_stops_the_pruning_early(
    make_checker: MakeChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, checker = make_checker()
    path = np.linspace(LEFT, RIGHT, 6)
    ticks = iter(range(10**6))
    # The clock is read once at the start and once before every segment that is tried.
    fake = types.SimpleNamespace(perf_counter=lambda: float(next(ticks)))
    monkeypatch.setattr(shorten, "time", fake)

    # No time: nothing is tried, the path stays as it is.
    assert np.array_equal(prune(checker, path, time_budget=0.0), path)
    # Time for one segment: the first waypoint reaches the last one directly.
    ticks = iter(range(10**6))
    assert prune(checker, path, time_budget=1.5).tolist() == [LEFT.tolist(), RIGHT.tolist()]


def test_shortcut_and_prune_is_prune_shortcut_prune(make_checker: MakeChecker) -> None:
    _, robot, checker = make_checker(PLATE)
    found = rrt_connect(
        checker,
        robot,
        LEFT,
        RIGHT,
        RRTConnectConfig(max_extension=0.2, max_iterations=5000),
        seed=1,
        time_budget=NO_TIME_LIMIT,
    )

    result = shortcut_and_prune(checker, found.path, CONFIG, seed=3, time_budget=NO_TIME_LIMIT)

    pruned = prune(checker, found.path, time_budget=NO_TIME_LIMIT)
    by_hand = prune(
        checker,
        shortcut(checker, pruned, CONFIG, seed=3, time_budget=NO_TIME_LIMIT),
        time_budget=NO_TIME_LIMIT,
    )
    assert np.array_equal(result, by_hand)
    assert path_length(result) <= path_length(pruned) + 1e-12 < path_length(found.path)
    assert every_segment_is_accepted(checker, result)


def test_shortcut_and_prune_without_time_returns_the_path(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker()
    path = np.linspace(LEFT, RIGHT, 6)

    assert np.array_equal(shortcut_and_prune(checker, path, CONFIG, seed=0, time_budget=0.0), path)
    with pytest.raises(ValueError, match="time_budget must not be negative"):
        shortcut_and_prune(checker, path, CONFIG, seed=0, time_budget=-1.0)
