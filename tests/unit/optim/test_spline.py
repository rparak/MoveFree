"""Tests of the cubic spline with its recheck, on the analytic test arm."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig, SplineConfig
from movefree.optim import PathSpline, fit_spline, spline_configurations
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, build_scene_model

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
ROUNDS = SplineConfig(max_refit_rounds=12, min_waypoint_distance=1e-4)
# joint_2 may pitch the outer links up to -2.5 rad. The path rises steeply to just below
# that limit and stays there: a spline through these four waypoints swings beyond the
# limit between the two upper ones.
AT_THE_LIMIT = np.array([[0.0, 0.0, 0.0], [0.2, -2.49, 0.0], [2.0, -2.44, 0.0], [2.2, 0.0, 0.0]])
LIMIT = -2.5
# A plate in front of link_3 (tests/unit/planning/test_rrt_connect.py), and a path that
# pitches the outer links over it.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
OVER_THE_PLATE = np.array([[-0.5, 0.0, 0.0], [0.0, -0.6, -0.6], [0.5, 0.0, 0.0]])


def checker_of(
    arm3: RobotConfig, fixtures_root: Path, obstacles: tuple[Obstacle, ...] = ()
) -> CollisionChecker:
    model = build_scene_model(arm3, obstacles, fixtures_root)
    return CollisionChecker(model, RobotModel.from_model(model, arm3), COLLISION)


def test_spline_passes_through_its_knots_without_curvature_at_its_ends() -> None:
    parameters = np.array([0.0, 1.0, 2.5, 3.0])
    knots = np.array([[0.0, 0.0], [1.0, 0.5], [1.5, -1.0], [2.0, 0.0]])

    spline = PathSpline(parameters=parameters, knots=knots)

    assert spline.length == 3.0
    assert spline(parameters) == pytest.approx(knots)
    assert spline(2.5) == pytest.approx([1.5, -1.0])
    # A natural spline: the second derivative vanishes at both ends.
    assert spline(np.array([0.0, 3.0]), 2) == pytest.approx(np.zeros((2, 2)), abs=1e-12)
    # The first derivative is that of the curve: compared with a difference quotient.
    quotient = (spline(1.2 + 1e-6) - spline(1.2 - 1e-6)) / 2e-6
    assert spline(1.2, 1) == pytest.approx(quotient, abs=1e-6)
    # Velocity and acceleration are continuous across a knot.
    for order in (1, 2):
        assert spline(1.0 - 1e-9, order) == pytest.approx(spline(1.0 + 1e-9, order), abs=1e-6)


@pytest.mark.parametrize(
    ("parameters", "knots", "message"),
    [
        (np.array([0.0, 1.0]), np.zeros((3, 2)), "expected knots of shape"),
        (np.array([0.0]), np.zeros((1, 2)), "expected knots of shape"),
        (np.array([0.5, 1.0]), np.zeros((2, 2)), "must start at 0 and increase strictly"),
        (np.array([0.0, 1.0, 1.0]), np.zeros((3, 2)), "must start at 0 and increase strictly"),
    ],
)
def test_malformed_spline_is_rejected(
    parameters: np.ndarray, knots: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        PathSpline(parameters=parameters, knots=knots)


def test_free_path_gets_a_spline_through_its_waypoints_at_once(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = checker_of(arm3, fixtures_root)
    path = np.array([[-0.5, 0.0, 0.0], [0.0, 0.5, 0.2], [0.0, 0.5, 0.2], [0.5, 0.0, -0.3]])

    fit = fit_spline(path, checker, ROUNDS)

    assert fit.rounds == 0
    # The repeated waypoint is one knot; the parameter is the length along the path.
    assert fit.knot_count == 3
    spline = fit.spline
    assert spline.knots.tolist() == path[[0, 1, 3]].tolist()
    lengths = np.linalg.norm(np.diff(path[[0, 1, 3]], axis=0), axis=1)
    assert spline.parameters == pytest.approx([0.0, lengths[0], lengths.sum()])
    assert spline(0.0).tolist() == path[0].tolist()
    assert spline(spline.length) == pytest.approx(path[-1])


def test_waypoints_that_nearly_repeat_their_predecessor_are_left_out(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = checker_of(arm3, fixtures_root)
    start, middle, goal = np.array([[-0.5, 0.0, 0.0], [0.0, 0.5, 0.2], [0.5, 0.0, -0.3]])
    shift = np.array([1e-12, 0.0, 0.0])
    plain = fit_spline(np.array([start, middle, goal]), checker, ROUNDS).spline

    # A stretch of almost no length would be a knot interval on which the curvature of
    # the spline is rounding noise.
    doubled = fit_spline(np.array([start, middle, middle + shift, goal]), checker, ROUNDS)
    near_the_ends = fit_spline(
        np.array([start, start + shift, middle, goal - shift, goal]), checker, ROUNDS
    )

    for fit in (doubled, near_the_ends):
        assert fit.knot_count == 3
        assert fit.spline.knots.tolist() == plain.knots.tolist()
        assert fit.spline.parameters.tolist() == plain.parameters.tolist()
    # The start and the goal are kept exactly, also when a waypoint before the goal
    # nearly repeats it.
    assert near_the_ends.spline.knots[0].tolist() == start.tolist()
    assert near_the_ends.spline.knots[-1].tolist() == goal.tolist()
    # Waypoints just further apart than the smallest distance stay.
    apart = fit_spline(np.array([start, middle, middle + 2e-4, goal]), checker, ROUNDS)
    assert apart.knot_count == 4


class CheckerWithRecord:
    """A collision checker that notes every configuration it is asked about."""

    def __init__(self, checker: CollisionChecker) -> None:
        self._checker = checker
        self.config = checker.config
        self.asked: list[np.ndarray] = []

    def is_free(self, q: np.ndarray) -> bool:
        self.asked.append(np.array(q))
        return self._checker.is_free(q)

    def segment_configurations(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        return self._checker.segment_configurations(q_from, q_to)


def test_spline_is_rechecked_in_the_joint_steps_of_the_checker(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = CheckerWithRecord(checker_of(arm3, fixtures_root))
    path = np.array([[-0.5, 0.0, 0.0], [0.0, 0.5, 0.2], [0.5, 0.0, -0.3]])

    fit = fit_spline(path, checker, ROUNDS)

    assert fit.rounds == 0
    # First the three knots, then the samples of the spline from its start to its end.
    asked = np.array(checker.asked)
    assert asked[:3].tolist() == path.tolist()
    samples = asked[3:]
    assert samples[0].tolist() == path[0].tolist()
    assert samples[-1] == pytest.approx(path[-1])
    steps = np.abs(np.diff(samples, axis=0)).max(axis=1)
    # No joint moves more than the joint step of the checker between two samples, and
    # the samples are not coarser than they have to be.
    assert steps.max() <= COLLISION.max_joint_step
    assert len(samples) > 100


@pytest.mark.parametrize("path", [OVER_THE_PLATE, AT_THE_LIMIT], ids=["at_once", "refitted"])
def test_samples_of_a_spline_are_those_its_recheck_checked_in_the_last_round(
    arm3: RobotConfig, fixtures_root: Path, path: np.ndarray
) -> None:
    # The judge of the benchmark checks a timed trajectory at spline_configurations of its
    # spline (movefree.bench.evaluation.judge); these must be the configurations at which
    # the recheck accepted that spline, bit for bit.
    checker = CheckerWithRecord(checker_of(arm3, fixtures_root))

    fit = fit_spline(path, checker, ROUNDS)

    assert fit.spline is not None
    samples = spline_configurations(fit.spline, COLLISION.max_joint_step)
    knots = fit.spline.knots
    # The last round asks for every knot, then for every stretch from knot to knot with
    # both of its ends: a knot between two stretches is asked twice.
    last_round = np.array(checker.asked[-(len(knots) + len(samples) + len(knots) - 2) :])
    assert np.array_equal(last_round[: len(knots)], knots)
    stretches = last_round[len(knots) :]
    repeated = np.all(stretches[1:] == stretches[:-1], axis=1)
    checked = np.concatenate([stretches[:1], stretches[1:][~repeated]])
    assert len(checked) == len(samples)
    assert np.array_equal(checked[:-1], samples[:-1])
    # The end of the last stretch is the spline evaluated at its length, which equals
    # its last knot up to rounding; that knot is checked exactly among the knots.
    assert checked[-1] == pytest.approx(samples[-1], abs=1e-12)
    assert np.array_equal(samples[-1], knots[-1])


def test_added_knots_are_configurations_that_the_check_of_the_path_found_free(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = checker_of(arm3, fixtures_root)
    on_the_path = checker.path_configurations(AT_THE_LIMIT)

    fit = fit_spline(AT_THE_LIMIT, checker, ROUNDS)

    assert fit.rounds >= 1
    added = [
        knot
        for knot in fit.spline.knots
        if not np.any(np.all(np.isclose(AT_THE_LIMIT, knot, atol=1e-12), axis=1))
    ]
    assert added
    for knot in added:
        assert np.abs(on_the_path - knot).max(axis=1).min() < 1e-9


def test_stretch_that_is_too_short_for_another_knot_ends_the_fit(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = checker_of(arm3, fixtures_root)
    # Knots may not come closer together than 1 rad here. The waypoints are further
    # apart than that, but the stretch between the two upper ones, on which the spline
    # swings beyond the limit, is 1.8 rad long: no knot fits into it.
    far_apart = SplineConfig(max_refit_rounds=12, min_waypoint_distance=1.0)

    fit = fit_spline(AT_THE_LIMIT, checker, far_apart)

    assert fit.spline is None
    assert (fit.rounds, fit.knot_count) == (0, 4)


def test_spline_that_leaves_the_joint_limits_is_refitted_with_more_waypoints(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = checker_of(arm3, fixtures_root)
    # The spline through the four waypoints alone swings beyond the limit of joint_2.
    alone = PathSpline(
        parameters=np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(AT_THE_LIMIT, axis=0), axis=1))]
        ),
        knots=AT_THE_LIMIT,
    )
    assert spline_configurations(alone, COLLISION.max_joint_step)[:, 1].min() < LIMIT

    fit = fit_spline(AT_THE_LIMIT, checker, ROUNDS)

    assert fit.spline is not None
    assert 1 <= fit.rounds <= ROUNDS.max_refit_rounds
    assert fit.knot_count == len(fit.spline.knots) > len(AT_THE_LIMIT)
    # Every waypoint of the path is still a knot, and the added knots lie on the path:
    # joint_3 stays at zero, and between the two upper waypoints joint_2 between theirs.
    for waypoint in AT_THE_LIMIT:
        assert np.any(np.all(np.isclose(fit.spline.knots, waypoint, atol=1e-12), axis=1))
    assert np.all(fit.spline.knots[:, 2] == 0.0)
    upper = (fit.spline.knots[:, 0] > 0.2) & (fit.spline.knots[:, 0] < 2.0)
    assert upper.any()
    assert np.all((fit.spline.knots[upper, 1] > -2.49) & (fit.spline.knots[upper, 1] < -2.44))
    # The spline is within the limits wherever it is sampled, also at a finer step
    # than that of its recheck.
    samples = spline_configurations(fit.spline, COLLISION.max_joint_step / 7.0)
    assert samples[:, 1].min() >= LIMIT
    assert all(checker.is_free(q) for q in samples)


def test_spline_that_still_fails_after_the_last_round_is_not_returned(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = checker_of(arm3, fixtures_root)

    at_once = fit_spline(
        AT_THE_LIMIT, checker, SplineConfig(max_refit_rounds=0, min_waypoint_distance=1e-4)
    )
    one_round = fit_spline(
        AT_THE_LIMIT, checker, SplineConfig(max_refit_rounds=1, min_waypoint_distance=1e-4)
    )

    assert at_once.spline is None
    assert (at_once.rounds, at_once.knot_count) == (0, 4)
    # One round adds a waypoint where the spline failed, which is not enough here.
    assert one_round.spline is None
    assert one_round.rounds == 1 and one_round.knot_count > 4


def test_path_that_is_not_free_itself_gets_no_spline_and_no_more_knots(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    # Pitched straight down the outer links, 0.6 m long, reach below the floor, which is
    # 0.5 m under them: no spline through this waypoint can be free, however many knots
    # are added.
    checker = checker_of(arm3, fixtures_root)
    below_the_floor = np.array([[0.0, 0.0, 0.0], [0.5, math.pi / 2, 0.0], [1.0, 0.0, 0.0]])
    assert not checker.is_free(below_the_floor[1])

    fit = fit_spline(below_the_floor, checker, ROUNDS)

    assert fit.spline is None
    assert (fit.rounds, fit.knot_count) == (0, 3)


def test_spline_keeps_the_safety_margin_to_an_obstacle(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    checker = checker_of(arm3, fixtures_root, (PLATE,))
    assert all(
        checker.is_segment_free(start, end)
        for start, end in zip(OVER_THE_PLATE[:-1], OVER_THE_PLATE[1:], strict=True)
    )

    fit = fit_spline(OVER_THE_PLATE, checker, ROUNDS)

    assert fit.spline is not None
    samples = spline_configurations(fit.spline, COLLISION.max_joint_step / 5.0)
    assert min(checker.obstacle_clearance(q) for q in samples) >= COLLISION.safety_margin
    # Not the straight line from start to goal, which the plate blocks.
    assert samples[:, 1].min() < -0.3


def test_samples_of_a_spline_are_close_enough_to_check_it() -> None:
    spline = PathSpline(
        parameters=np.array([0.0, 1.0, 3.0]),
        knots=np.array([[0.0, 0.0], [1.0, 0.2], [1.2, 2.0]]),
    )

    samples = spline_configurations(spline, 0.01)

    assert samples[0].tolist() == [0.0, 0.0]
    assert samples[-1].tolist() == [1.2, 2.0]
    steps = np.abs(np.diff(samples, axis=0)).max(axis=1)
    assert steps.max() <= 0.01
    # Not wastefully dense either: the largest step uses most of what is allowed.
    assert steps.max() > 0.004
    # Each knot occurs once.
    assert np.sum(np.all(samples == spline.knots[1], axis=1)) == 1


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (np.zeros(3), "expected a path of shape"),
        (np.zeros((1, 3)), "expected a path of shape"),
        (np.array([[0.0, 0.0, np.nan], [0.1, 0.0, 0.0]]), "not finite"),
        (np.zeros((3, 3)), "the path has no length"),
    ],
)
def test_malformed_path_is_rejected(
    arm3: RobotConfig, fixtures_root: Path, path: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        fit_spline(path, checker_of(arm3, fixtures_root), ROUNDS)
