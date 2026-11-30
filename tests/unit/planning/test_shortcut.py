"""Tests of shortcut and prune on the analytic test arm.

Geometry as in test_rrt_connect.py: at the zero configuration the arm lies
along the world x-axis at z = 0.5; a plate in the plane y = 0 in front of
link_3 blocks the turn of joint_1 from one side to the other, and the outer
links must pitch around it.
"""

from __future__ import annotations

import math
import types
import zlib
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


class RecordingChecker:
    """Accepts a segment by a hash of its two ends and remembers what it accepted.

    A piece of an accepted segment is a different segment for this checker, as it can be
    for the real one, which samples every segment anew.
    """

    def __init__(self) -> None:
        self.accepted: set[tuple[bytes, bytes]] = set()

    def is_segment_free(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        ends = (np.asarray(q_from).tobytes(), np.asarray(q_to).tobytes())
        free = zlib.crc32(ends[0] + ends[1]) % 4 != 0
        if free:
            self.accepted.add(ends)
        return free


def test_every_segment_of_a_result_was_accepted_as_exactly_that_segment() -> None:
    rng = np.random.default_rng(0)
    shortcuts = 0
    for trial in range(200):
        path = rng.uniform(-1.0, 1.0, size=(int(rng.integers(3, 9)), 3))
        given = {(a.tobytes(), b.tobytes()) for a, b in zip(path[:-1], path[1:], strict=True)}
        for shorten_path in (shortcut, shortcut_and_prune):
            checker = RecordingChecker()

            result = shorten_path(checker, path, CONFIG, seed=trial, time_budget=NO_TIME_LIMIT)

            assert result[0].tolist() == path[0].tolist()
            assert result[-1].tolist() == path[-1].tolist()
            assert path_length(result) <= path_length(path) + 1e-12
            segments = {
                (a.tobytes(), b.tobytes()) for a, b in zip(result[:-1], result[1:], strict=True)
            }
            # A segment of the input, or one the checker accepted with these two ends.
            assert segments <= given | checker.accepted
            shortcuts += len(segments - given)
    assert shortcuts > 200


def test_shortcut_of_one_segment_and_of_repeated_waypoints(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker(PLATE)
    doubled = np.repeat(with_midpoints(AROUND_THE_PLATE, 3), 2, axis=0)

    same_place = shortcut(
        checker, np.array([LEFT, LEFT]), CONFIG, seed=0, time_budget=NO_TIME_LIMIT
    )
    one_segment = shortcut(
        checker, np.array([LEFT, LEFT + 0.1]), CONFIG, seed=0, time_budget=NO_TIME_LIMIT
    )
    shortened = shortcut(checker, doubled, CONFIG, seed=0, time_budget=NO_TIME_LIMIT)

    assert same_place.tolist() == [LEFT.tolist(), LEFT.tolist()]
    assert one_segment.tolist() == [LEFT.tolist(), (LEFT + 0.1).tolist()]
    # No waypoint repeats its predecessor, and the path is as valid as without the repeats.
    assert np.all(np.any(np.diff(shortened, axis=0) != 0.0, axis=1))
    assert every_segment_is_accepted(checker, shortened)
    assert path_length(shortened) < path_length(doubled)


def test_one_segment_is_returned_without_asking_the_checker() -> None:
    checker = RecordingChecker()
    path = np.array([LEFT, RIGHT])

    result = shortcut(checker, path, ShortcutConfig(1000), seed=0, time_budget=NO_TIME_LIMIT)

    assert np.array_equal(result, path)
    assert checker.accepted == set()


def test_point_on_a_path_by_its_distance_from_the_start() -> None:
    path = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 6.0], [3.0, 6.0 + 1e-200]])
    # The last segment is too short to change the sum.
    cumulative = np.array([0.0, 5.0, 7.0, 7.0])

    def point(distance: float) -> list[float]:
        segment = shorten._segment_at(cumulative, distance)
        return shorten._point_at(path, cumulative, segment, distance).tolist()

    assert shorten._segment_at(cumulative, 0.0) == 0
    assert shorten._segment_at(cumulative, 4.999) == 0
    # A point at a waypoint belongs to the segment that starts there.
    assert shorten._segment_at(cumulative, 5.0) == 1
    # The end of the path belongs to the last segment, also when that is very short.
    assert shorten._segment_at(cumulative, 7.0) == 2
    assert point(0.0) == [0.0, 0.0]
    assert point(2.5) == [1.5, 2.0]
    assert point(5.0) == [3.0, 4.0]
    assert point(6.0) == [3.0, 5.0]
    assert point(7.0) == [3.0, 6.0]


def test_time_budget_stops_the_pruning_midway(
    make_checker: MakeChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, checker = make_checker(PLATE)
    path = with_midpoints(AROUND_THE_PLATE, 4)
    complete = prune(checker, path, time_budget=NO_TIME_LIMIT)
    ticks = iter(range(10**6))
    monkeypatch.setattr(
        shorten, "time", types.SimpleNamespace(perf_counter=lambda: float(next(ticks)))
    )

    # The clock advances by one second per reading, and it is read before every segment
    # that is tried. From the start six waypoints are tried in vain before the middle of
    # the raised stretch is reached with the seventh; then the time is over.
    partial = prune(checker, path, time_budget=7.5)

    assert len(complete) < len(partial) < len(path)
    assert partial[0].tolist() == LEFT.tolist() and partial[-1].tolist() == RIGHT.tolist()
    positions = [path.tolist().index(q) for q in partial.tolist()]
    assert positions == sorted(positions)
    # Waypoints are dropped at the start only; from where the time ran out all are kept.
    gaps = np.diff(positions)
    first_kept_run = int(np.argmax(gaps == 1))
    assert np.any(gaps > 1)
    assert np.all(gaps[first_kept_run:] == 1)
    assert every_segment_is_accepted(checker, partial)


def test_shortcut_and_prune_shares_one_time_budget(
    make_checker: MakeChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, checker = make_checker(PLATE)
    path = with_midpoints(AROUND_THE_PLATE, 4)
    reads = []

    def perf_counter() -> float:
        reads.append(1)
        return float(len(reads))

    monkeypatch.setattr(shorten, "time", types.SimpleNamespace(perf_counter=perf_counter))
    budget = 200.0

    result = shortcut_and_prune(checker, path, ShortcutConfig(10**6), seed=0, time_budget=budget)

    # The clock advances by one second per reading. The first prune finishes within the
    # budget, the shortcut uses up the rest, and the last prune finds no time left: it
    # reads the clock once per waypoint and tries nothing. Three budgets of 200 s, one
    # per step, would take more than 400 readings.
    assert len(reads) <= budget + len(path) + 10
    assert result[0].tolist() == LEFT.tolist() and result[-1].tolist() == RIGHT.tolist()
    assert every_segment_is_accepted(checker, result)


def test_path_with_a_value_that_is_not_finite_is_rejected(make_checker: MakeChecker) -> None:
    _, _, checker = make_checker()
    path = np.array([LEFT, [0.0, math.nan, 0.0], RIGHT])

    with pytest.raises(ValueError, match="expected a path of finite values"):
        shortcut(checker, path, CONFIG, seed=0, time_budget=NO_TIME_LIMIT)
    with pytest.raises(ValueError, match="expected a path of finite values"):
        prune(checker, path[[0, 1]], time_budget=NO_TIME_LIMIT)
