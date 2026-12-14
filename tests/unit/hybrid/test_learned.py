"""Tests of MoveFree-IL on the analytic test arm, with a stand-in for the trained model.

A trained model is read from a run of the training script in
tests/integration/test_train.py.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.evaluation import judge
from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    ILPlannerConfig,
    PostProcessingConfig,
    RobotConfig,
    SplineConfig,
    TimeParametrizationConfig,
)
from movefree.hybrid import (
    CANDIDATE_STREAM,
    CHECK_STEP,
    SAMPLING_STEP,
    ILPlanner,
    candidate_is_free,
    shortest_first,
)
from movefree.learning import base_position_of, stream_seed
from movefree.planning import PlanStatus, build_planning_scene, path_length
from movefree.scenes import Obstacle, Scene, encode_scene

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
POSTPROCESSING = PostProcessingConfig(
    spline=SplineConfig(max_refit_rounds=12, min_waypoint_distance=1e-4),
    time_parametrization=TimeParametrizationConfig(
        discretization="interpolation",
        gridpoints=300,
        limit_margin=0.02,
        check_time_step=0.001,
        max_slow_downs=5,
    ),
)
CANDIDATES = 4
CONFIG = ILPlannerConfig(
    time_limit=5.0,
    training_run=Path("runs/stand_in"),
    checkpoint="selected",
    candidates=CANDIDATES,
    torch_threads=1,
)
# A plate in front of link_3 (tests/unit/planning/test_rrt_connect.py). The straight
# motion from START to GOAL passes through it; pitching the outer links passes over it.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
START, GOAL = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
# The scene has a start and a goal of its own, which the planner must not use.
SCENE = Scene(q_start=(0.1, 0.1, 0.1), q_goal=(0.2, 0.2, 0.2), obstacles=(PLATE,))
# Inner waypoints of the candidates, each between START and GOAL.
THROUGH = np.array([[0.0, 0.0, 0.0]])
# On the straight motion too, but near the start: both waypoints are free, the segment
# to the goal passes through the plate.
NEAR_THE_START = np.array([[-0.45, 0.0, 0.0]])
OVER = np.array([[0.0, -0.6, -0.6]])
FURTHER_OVER = np.array([[0.0, -1.0, -1.0]])
# Beyond the limit of joint_2, -2.5 rad.
BEYOND_THE_LIMIT = np.array([[0.0, -3.0, 0.0]])


class StandInModel:
    """Returns given inner waypoints as candidates, framed by the start and goal of the query."""

    def __init__(self, inner: list[np.ndarray], dof: int = 3) -> None:
        self._inner = inner
        self._dof = dof
        self.calls: list[tuple[np.ndarray, int, int]] = []

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        self.calls.append((np.array(x), n, seed))
        start, goal = x[None, : self._dof], x[None, self._dof : 2 * self._dof]
        return np.array([np.concatenate([start, inner, goal]) for inner in self._inner[:n]])


class FixedModel:
    """Returns the same candidates whatever it is asked."""

    def __init__(self, candidates: np.ndarray) -> None:
        self._candidates = candidates

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        return self._candidates


class Clock:
    """A stand-in for the module ``time`` whose clock advances by 1 s at every reading."""

    def __init__(self) -> None:
        self.now = -1.0

    def perf_counter(self) -> float:
        self.now += 1.0
        return self.now


class CheckerWithCount:
    """A collision checker that counts the configurations it is asked about."""

    def __init__(self, checker: CollisionChecker) -> None:
        self._checker = checker
        self.asked = 0

    def is_free(self, q: np.ndarray) -> bool:
        self.asked += 1
        return self._checker.is_free(q)

    def is_segment_free(self, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        return all(self.is_free(q) for q in self._checker.segment_configurations(q_from, q_to))


def planner_with(
    arm3: RobotConfig,
    fixtures_root: Path,
    model: StandInModel | FixedModel,
    *,
    postprocessing: PostProcessingConfig | None = None,
    candidates: int = CANDIDATES,
) -> ILPlanner:
    config = dataclasses.replace(CONFIG, candidates=candidates)
    return ILPlanner(arm3, COLLISION, config, fixtures_root, model, postprocessing)


def path_of(inner: np.ndarray) -> np.ndarray:
    return np.concatenate([START[None, :], inner, GOAL[None, :]])


@pytest.fixture(scope="module")
def checker(arm3: RobotConfig, fixtures_root: Path) -> CollisionChecker:
    return build_planning_scene(arm3, COLLISION, (PLATE,), fixtures_root).checker


def test_candidates_are_the_paths_the_fixture_needs(checker: CollisionChecker) -> None:
    assert not candidate_is_free(path_of(THROUGH), checker)
    # Refused by its segment alone.
    assert all(checker.is_free(q) for q in path_of(NEAR_THE_START))
    assert not candidate_is_free(path_of(NEAR_THE_START), checker)
    assert candidate_is_free(path_of(OVER), checker)
    assert candidate_is_free(path_of(FURTHER_OVER), checker)
    lengths = [path_length(path_of(inner)) for inner in (THROUGH, OVER, FURTHER_OVER)]
    assert lengths == sorted(lengths)
    assert path_length(path_of(NEAR_THE_START)) < path_length(path_of(OVER))


def test_shortest_collision_free_candidate_is_the_path(
    arm3: RobotConfig, fixtures_root: Path, checker: CollisionChecker
) -> None:
    # In the order of the model the longest candidate comes first.
    model = StandInModel([FURTHER_OVER, OVER, THROUGH])
    planner = planner_with(arm3, fixtures_root, model)

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=7)

    assert result.status is PlanStatus.SUCCESS
    assert np.array_equal(result.path, path_of(OVER))
    # The colliding candidate is the shortest and is checked first, then the one over
    # the plate; the longest is never checked.
    assert result.iterations == 2
    assert result.raw_path is None and result.details == {}
    assert list(result.step_times) == [SAMPLING_STEP, CHECK_STEP]
    assert result.planning_time == pytest.approx(sum(result.step_times.values()))
    assert result.scene_model_time > 0.0
    samples = checker.path_configurations(result.path)
    assert result.min_clearance == min(checker.obstacle_clearance(q) for q in samples)
    assert result.min_clearance >= COLLISION.safety_margin
    # Without post-processing there is nothing timed.
    assert result.trajectory is None and result.postprocessing is None
    # The model is asked once, for N candidates of the query, not of the scene, with
    # the stream of the candidates of the seed of the query.
    ((x, n, seed),) = model.calls
    query = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(PLATE,))
    assert np.array_equal(x, encode_scene(query, base_position_of(arm3, fixtures_root)))
    assert (n, seed) == (CANDIDATES, stream_seed(7, CANDIDATE_STREAM))


def test_query_without_a_free_candidate_fails_after_checking_them_all(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planner = planner_with(arm3, fixtures_root, StandInModel([THROUGH, BEYOND_THE_LIMIT]))

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.NO_FREE_CANDIDATE
    assert result.path is None and result.min_clearance is None
    assert result.trajectory is None
    assert result.iterations == 2
    assert result.planning_time == pytest.approx(sum(result.step_times.values()))


def test_candidate_with_free_waypoints_and_a_colliding_segment_is_not_the_path(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planner = planner_with(arm3, fixtures_root, StandInModel([OVER, NEAR_THE_START]))

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert np.array_equal(result.path, path_of(OVER)) and result.iterations == 2


def test_encoding_is_relative_to_the_base_of_the_robot(
    arm3: RobotConfig, arm3_offset_root: Path
) -> None:
    model = StandInModel([OVER])
    planner = planner_with(arm3, arm3_offset_root, model)

    planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    ((x, _, _),) = model.calls
    base = base_position_of(arm3, arm3_offset_root)
    assert base == pytest.approx((3.0, -2.0, 0.5))
    query = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(PLATE,))
    assert np.array_equal(x, encode_scene(query, base))
    assert not np.array_equal(x, encode_scene(query, (0.0, 0.0, 0.0)))


def test_model_may_return_fewer_candidates_than_asked_for(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    # A deterministic model, such as the MSE baseline, returns one path.
    planner = planner_with(arm3, fixtures_root, StandInModel([OVER]))

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.SUCCESS and result.iterations == 1


def test_used_time_budget_ends_the_check(arm3: RobotConfig, fixtures_root: Path) -> None:
    planner = planner_with(arm3, fixtures_root, StandInModel([OVER, FURTHER_OVER]))

    result = planner.plan(START, GOAL, SCENE, 0.0, seed=0)

    assert result.status is PlanStatus.TIMEOUT
    assert result.path is None and result.iterations == 0 and result.clock_cut
    # The same query with time for it succeeds, and nothing is cut.
    with_time = planner.plan(START, GOAL, SCENE, math.inf, seed=0)
    assert with_time.status is PlanStatus.SUCCESS and not with_time.clock_cut


def test_time_budget_is_checked_before_every_candidate(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = planner_with(arm3, fixtures_root, StandInModel([OVER, NEAR_THE_START]))
    monkeypatch.setattr("movefree.hybrid.learned.time", Clock())

    # The clock reads 0 and 1 around the scene model, 2 at the start of the planning
    # and 3 after the sampling; the first candidate is checked at 4, 2 s in, and the
    # second would be at 5, 3 s in.
    result = planner.plan(START, GOAL, SCENE, 2.5, seed=0)

    assert result.status is PlanStatus.TIMEOUT
    assert result.iterations == 1 and result.path is None
    assert result.scene_model_time == 1.0
    assert result.step_times == {SAMPLING_STEP: 1.0, CHECK_STEP: 3.0}
    assert result.planning_time == 4.0


def test_scene_model_is_not_part_of_the_planning_time(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = planner_with(arm3, fixtures_root, StandInModel([OVER]))
    clock = Clock()
    monkeypatch.setattr("movefree.hybrid.learned.time", clock)

    result = planner.plan(START, GOAL, SCENE, 4.0, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert result.scene_model_time == 1.0
    assert result.step_times == {SAMPLING_STEP: 1.0, CHECK_STEP: 2.0}
    assert result.planning_time == 3.0
    # Within a budget of 4 s nothing was cut; a check that ends at the budget meets the
    # time limit of the judge, so its verdict depends on the clock.
    assert not result.clock_cut
    clock.now = -1.0
    assert planner.plan(START, GOAL, SCENE, 3.0, seed=0).clock_cut


def test_candidate_outside_the_limits_or_not_finite_is_refused_at_its_waypoints(
    checker: CollisionChecker,
) -> None:
    counted = CheckerWithCount(checker)
    beyond = path_of(BEYOND_THE_LIMIT)

    assert not candidate_is_free(beyond, counted)
    # The waypoints are checked before any segment is sampled.
    assert counted.asked <= len(beyond)
    not_finite = path_of(np.array([[0.0, np.nan, 0.0]]))
    assert not candidate_is_free(not_finite, counted)
    # A candidate with a value that is not finite is checked last.
    order = shortest_first(np.array([not_finite, path_of(FURTHER_OVER), path_of(THROUGH)]))
    assert order.tolist() == [2, 1, 0]


def test_path_in_full_mode_gets_a_trajectory_that_the_judge_accepts(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planner = planner_with(
        arm3, fixtures_root, StandInModel([THROUGH, OVER]), postprocessing=POSTPROCESSING
    )

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert result.trajectory is not None and result.duration == result.trajectory.duration
    # Judged by the benchmark with a checker of its own.
    prepared = build_planning_scene(arm3, COLLISION, (PLATE,), fixtures_root)
    verdict = judge(
        result,
        START,
        GOAL,
        prepared.checker,
        prepared.robot,
        time_limit=5.0,
        goal_tolerance=1e-9,
        trajectory_check_time_step=0.00037,
    )
    assert verdict.success and verdict.trajectory_valid


def test_query_or_candidates_that_do_not_fit_are_refused(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planner = planner_with(arm3, fixtures_root, StandInModel([OVER]))
    with pytest.raises(ValueError, match="q_start must be 3 finite joint angles"):
        planner.plan(START[:2], GOAL, SCENE, 5.0, seed=0)
    with pytest.raises(ValueError, match="q_goal must be 3 finite joint angles"):
        planner.plan(START, np.array([0.5, np.inf, 0.0]), SCENE, 5.0, seed=0)
    for budget in (-1.0, math.nan):
        with pytest.raises(ValueError, match="time_budget must not be negative"):
            planner.plan(START, GOAL, SCENE, budget, seed=0)

    # More candidates than asked for, candidates of another robot, and candidates
    # that do not start at the start of the query.
    refused = {
        "expected \\(m, K, 3\\) with 1 <= m <= 1": FixedModel(np.array([path_of(OVER)] * 2)),
        "candidates of shape \\(1, 3, 2\\)": FixedModel(path_of(OVER)[None, :, :2]),
        "candidates of shape \\(3, 3\\)": FixedModel(path_of(OVER)),
        "do not start and end at the query": FixedModel(np.array([path_of(OVER) + 0.1])),
    }
    for message, model in refused.items():
        with pytest.raises(ValueError, match=message):
            planner_with(arm3, fixtures_root, model, candidates=1).plan(
                START, GOAL, SCENE, 5.0, seed=0
            )
