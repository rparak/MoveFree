"""Tests of MoveFree-IL-Hybrid and its local repair on the analytic test arm, with stand-in models.

A trained model is read from a run of the training script in
tests/integration/test_train.py.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.evaluation import judge, path_is_valid
from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    ILHybridPlannerConfig,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectConfig,
    ShortcutConfig,
    SplineConfig,
    TimeParametrizationConfig,
)
from movefree.hybrid import (
    CHECK_STEP,
    FALLBACK_ITERATIONS,
    FALLBACK_STEP,
    FALLBACK_STREAM,
    NO_FREE_END,
    REPAIR_ITERATIONS,
    REPAIR_STEP,
    REPAIRED,
    REPAIRED_FRACTION,
    REPAIRED_STRETCHES,
    SAMPLING_STEP,
    STAGE,
    ILHybridPlanner,
    Repair,
    il_hybrid,
    repair_path,
)
from movefree.learning import stream_seed
from movefree.planning import (
    PlanningScene,
    PlanResult,
    PlanStatus,
    build_planning_scene,
    path_length,
    prune,
)
from movefree.planning.rrt import RRTConnectResult
from movefree.scenes import Obstacle, Scene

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
SEARCH = RRTConnectConfig(max_extension=0.2, max_iterations=3000)
CONFIG = ILHybridPlannerConfig(
    time_limit=5.0,
    training_run=Path("runs/stand_in"),
    checkpoint="selected",
    candidates=4,
    torch_threads=1,
    repair_budget=1.0,
    rrt_connect=SEARCH,
    shortcut=ShortcutConfig(max_iterations=30),
)
# A plate in front of link_3 (tests/unit/planning/test_rrt_connect.py). The straight
# motion from START to GOAL passes through it; pitching the outer links passes over it.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
START, GOAL = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
SCENE = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(PLATE,))
# Inner waypoints of the candidates.
OVER = np.array([[0.0, -0.6, -0.6]])
THROUGH = np.array([[0.0, 0.0, 0.0]])
NEAR_THE_START = np.array([[-0.45, 0.0, 0.0]])
# Two colliding stretches with a free waypoint over the plate between them.
TWICE_THROUGH = np.array([[-0.05, 0.0, 0.0], [0.0, -0.6, -0.6], [0.05, 0.0, 0.0]])
# The straight motion with three inner waypoints, none of them free: one stretch.
STRAIGHT_THROUGH = np.array([[-0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.0]])


class StandInModel:
    """Returns given inner waypoints as candidates, framed by the start and goal of the query."""

    def __init__(self, inner: list[np.ndarray]) -> None:
        self._inner = inner

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        start, goal = x[None, :3], x[None, 3:6]
        return np.array([np.concatenate([start, inner, goal]) for inner in self._inner[:n]])


class Clock:
    """A stand-in for the module ``time`` whose clock advances by 1 s at every reading."""

    def __init__(self) -> None:
        self.now = -1.0

    def perf_counter(self) -> float:
        self.now += 1.0
        return self.now


def path_of(inner: np.ndarray) -> np.ndarray:
    return np.concatenate([START[None, :], inner, GOAL[None, :]])


def planner_with(
    arm3: RobotConfig,
    fixtures_root: Path,
    inner: list[np.ndarray],
    *,
    postprocessing: PostProcessingConfig | None = None,
    **changes: object,
) -> ILHybridPlanner:
    config = dataclasses.replace(CONFIG, **changes)
    return ILHybridPlanner(
        arm3, COLLISION, config, fixtures_root, StandInModel(inner), postprocessing
    )


@pytest.fixture(scope="module")
def prepared(arm3: RobotConfig, fixtures_root: Path) -> PlanningScene:
    return build_planning_scene(arm3, COLLISION, (PLATE,), fixtures_root)


def valid(path: np.ndarray, checker: CollisionChecker) -> bool:
    return path_is_valid(path, START, GOAL, checker, 0.0)


def test_waypoints_of_the_fixture_are_free_or_not_as_the_tests_need(
    prepared: PlanningScene,
) -> None:
    checker = prepared.checker
    assert checker.is_free(OVER[0]) and not checker.is_free(THROUGH[0])
    assert checker.is_free(NEAR_THE_START[0])
    assert not checker.is_segment_free(NEAR_THE_START[0], GOAL)
    assert [checker.is_free(q) for q in TWICE_THROUGH] == [False, True, False]
    assert not any(checker.is_free(q) for q in STRAIGHT_THROUGH)
    assert path_length(path_of(STRAIGHT_THROUGH)) < path_length(path_of(TWICE_THROUGH))


def test_free_candidate_is_the_path_without_repair_or_fallback(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planner = planner_with(arm3, fixtures_root, [THROUGH, OVER])

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert np.array_equal(result.path, path_of(OVER))
    assert result.iterations == 2
    assert list(result.step_times) == [SAMPLING_STEP, CHECK_STEP, REPAIR_STEP, FALLBACK_STEP]
    assert result.step_times[REPAIR_STEP] == result.step_times[FALLBACK_STEP] == 0.0
    assert not result.clock_cut
    assert result.details == {
        STAGE: CHECK_STEP,
        REPAIRED_STRETCHES: 0,
        REPAIRED_FRACTION: 0.0,
        REPAIR_ITERATIONS: 0,
        FALLBACK_ITERATIONS: 0,
    }


def test_colliding_segment_between_free_waypoints_is_repaired(
    arm3: RobotConfig, fixtures_root: Path, prepared: PlanningScene
) -> None:
    planner = planner_with(arm3, fixtures_root, [NEAR_THE_START])

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=3)

    assert result.status is PlanStatus.SUCCESS
    assert result.details[STAGE] == REPAIR_STEP
    # The repair ended well inside its budget of 1 s: nothing was cut.
    assert not result.clock_cut
    assert result.details[REPAIRED_STRETCHES] == 1
    assert result.details[REPAIR_ITERATIONS] >= 1
    assert result.details[FALLBACK_ITERATIONS] == 0
    assert result.step_times[REPAIR_STEP] > 0.0 and result.step_times[FALLBACK_STEP] == 0.0
    assert result.planning_time == pytest.approx(sum(result.step_times.values()))
    # The free part of the candidate is kept: the start and the waypoint near it; the
    # way from there to the goal is new and goes around the plate.
    assert np.array_equal(result.path[:2], path_of(NEAR_THE_START)[:2])
    assert np.array_equal(result.path[-1], GOAL)
    assert len(result.path) > 3
    assert valid(result.path, prepared.checker)
    # The way from the waypoint near the start to the goal is all that RRT-Connect planned.
    way = path_length(result.path[1:])
    assert result.details[REPAIRED_FRACTION] == pytest.approx(way / path_length(result.path))
    # The same seed gives the same path.
    again = planner.plan(START, GOAL, SCENE, math.inf, seed=3)
    assert np.array_equal(again.path, result.path)


def test_shortest_candidate_is_repaired_and_its_ways_are_pruned(
    arm3: RobotConfig, fixtures_root: Path, prepared: PlanningScene
) -> None:
    # Both candidates collide; the straight one is shorter and has one stretch, the
    # other has two around a free waypoint over the plate.
    shortest = planner_with(arm3, fixtures_root, [TWICE_THROUGH, STRAIGHT_THROUGH]).plan(
        START, GOAL, SCENE, 5.0, seed=0
    )

    assert shortest.details[STAGE] == REPAIR_STEP
    assert shortest.details[REPAIRED_STRETCHES] == 1
    assert not any(np.array_equal(q, OVER[0]) for q in shortest.path)
    # The way between start and goal is pruned: pruning it again drops nothing.
    pruned = prune(prepared.checker, shortest.path, time_budget=math.inf)
    assert np.array_equal(pruned, shortest.path)

    # A candidate with two colliding stretches is repaired twice, around the waypoint
    # over the plate, and no waypoint repeats its predecessor.
    twice = planner_with(arm3, fixtures_root, [TWICE_THROUGH]).plan(START, GOAL, SCENE, 5.0, seed=0)

    assert twice.details[REPAIRED_STRETCHES] == 2
    assert any(np.array_equal(q, OVER[0]) for q in twice.path)
    assert np.all(np.any(np.diff(twice.path, axis=0) != 0.0, axis=1))
    assert valid(twice.path, prepared.checker)


def test_query_whose_start_is_its_goal_has_nothing_repaired(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    at_rest = OVER[0]
    planner = planner_with(arm3, fixtures_root, [THROUGH])

    result = planner.plan(at_rest, at_rest, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert result.details[REPAIRED_FRACTION] == 0.0


def test_each_colliding_stretch_is_repaired_between_its_free_waypoints(
    arm3: RobotConfig, prepared: PlanningScene
) -> None:
    path = path_of(TWICE_THROUGH)

    repair = repair_path(
        path, prepared.checker, prepared.robot, SEARCH, seed=0, time_budget=math.inf
    )

    assert repair.outcome == REPAIRED and repair.stretches == 2
    # The free waypoint over the plate stays, between the two new ways; the waypoints
    # that are not free are gone.
    assert any(np.array_equal(q, TWICE_THROUGH[1]) for q in repair.path)
    assert not any(np.array_equal(q, TWICE_THROUGH[0]) for q in repair.path)
    assert not any(np.array_equal(q, TWICE_THROUGH[2]) for q in repair.path)
    assert valid(repair.path, prepared.checker)
    assert 0.0 < repair.repaired_length <= path_length(repair.path)


def test_repair_needs_a_free_start_and_goal_and_stops_at_a_failed_stretch(
    prepared: PlanningScene,
) -> None:
    checker, robot = prepared.checker, prepared.robot
    from_inside = np.array([THROUGH[0], OVER[0], GOAL])

    assert repair_path(from_inside, checker, robot, SEARCH, seed=0, time_budget=1.0).outcome == (
        NO_FREE_END
    )
    # A search of one sample tries the straight segment only, which collides.
    one_sample = RRTConnectConfig(max_extension=0.2, max_iterations=1)
    failed = repair_path(
        path_of(NEAR_THE_START), checker, robot, one_sample, seed=0, time_budget=1.0
    )
    assert failed.outcome == PlanStatus.ITERATION_LIMIT.value
    assert failed.path is None and failed.stretches == 0 and failed.iterations == 1
    # Without time the repair does not search.
    late = repair_path(path_of(THROUGH), checker, robot, SEARCH, seed=0, time_budget=0.0)
    assert late.outcome == PlanStatus.TIMEOUT.value and late.iterations == 0


def test_failed_repair_falls_back_to_rrt_connect_from_start_to_goal(
    arm3: RobotConfig, fixtures_root: Path, prepared: PlanningScene
) -> None:
    # No time for the repair: the fallback plans the whole path.
    planner = planner_with(arm3, fixtures_root, [THROUGH], repair_budget=1e-12)

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert result.details[STAGE] == FALLBACK_STEP
    # The repair was cut by its budget, so its path could differ in a repeat.
    assert result.clock_cut
    assert result.details[REPAIRED_FRACTION] == 1.0
    assert result.details[REPAIR_ITERATIONS] == 0
    assert result.details[FALLBACK_ITERATIONS] >= 1
    assert result.step_times[FALLBACK_STEP] > 0.0
    assert valid(result.path, prepared.checker)


def test_fallback_that_finds_no_path_ends_the_query_with_its_status(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    one_sample = RRTConnectConfig(max_extension=0.2, max_iterations=1)
    planner = planner_with(arm3, fixtures_root, [THROUGH], rrt_connect=one_sample)

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.status is PlanStatus.ITERATION_LIMIT
    assert result.path is None and result.trajectory is None
    # Both searches ended at their iteration limit, not by the clock.
    assert not result.clock_cut
    assert result.details[STAGE] == FALLBACK_STEP
    assert result.details[REPAIRED_FRACTION] is None
    assert result.details[REPAIR_ITERATIONS] == result.details[FALLBACK_ITERATIONS] == 1


def test_query_without_time_left_after_a_stage_ends_there(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = planner_with(arm3, fixtures_root, [THROUGH], repair_budget=0.1)
    clock = Clock()
    monkeypatch.setattr("movefree.hybrid.learned.time", clock)
    monkeypatch.setattr("movefree.hybrid.il_hybrid.time", clock)

    # The clock reads 0 and 1 around the scene model and 2 at the start of the
    # planning; the sampling ends at 3, the one candidate is checked at 4 and the check
    # ends at 5. The time left is read at 6, so the repair gets 0.1 s from 7 on, which
    # are over at its first stretch, read at 8; it ends at 9. The time left is read at
    # 10, 8 s after the start of a query of 6.5 s: the fallback does not run.
    result = planner.plan(START, GOAL, SCENE, 6.5, seed=0)

    assert result.status is PlanStatus.TIMEOUT and result.clock_cut
    assert result.details[STAGE] == REPAIR_STEP
    assert result.details[REPAIR_ITERATIONS] == result.details[FALLBACK_ITERATIONS] == 0
    assert result.step_times == {
        SAMPLING_STEP: 1.0,
        CHECK_STEP: 2.0,
        REPAIR_STEP: 4.0,
        FALLBACK_STEP: 0.0,
    }
    assert result.planning_time == sum(result.step_times.values()) == 7.0

    # In a query of 3.5 s the time left is read at 6, 4 s after the start: the repair
    # does not run either.
    clock.now = -1.0
    early = planner.plan(START, GOAL, SCENE, 3.5, seed=0)

    assert early.status is PlanStatus.TIMEOUT and early.clock_cut
    assert early.details[STAGE] == CHECK_STEP
    assert early.step_times[REPAIR_STEP] == early.step_times[FALLBACK_STEP] == 0.0
    assert early.planning_time == sum(early.step_times.values()) == 3.0


class Recorder:
    """Wraps a function of the planner and notes the keyword arguments of every call."""

    def __init__(self, function: object) -> None:
        self._function = function
        self.calls: list[dict[str, object]] = []

    def __call__(self, *arguments: object, **keywords: object) -> object:
        self.calls.append(keywords | {"arguments": arguments})
        return self._function(*arguments, **keywords)


def test_repair_and_fallback_draw_from_their_own_streams_within_their_time(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    searches = Recorder(il_hybrid.rrt_connect)
    shortcuts = Recorder(il_hybrid.shortcut_and_prune)
    monkeypatch.setattr(il_hybrid, "rrt_connect", searches)
    monkeypatch.setattr(il_hybrid, "shortcut_and_prune", shortcuts)

    # Two colliding stretches, repaired one after the other.
    repaired = planner_with(arm3, fixtures_root, [TWICE_THROUGH], repair_budget=0.5).plan(
        START, GOAL, SCENE, 5.0, seed=9
    )

    assert repaired.details[STAGE] == REPAIR_STEP
    assert [call["seed"] for call in searches.calls] == [
        stream_seed(9, "repair:0"),
        stream_seed(9, "repair:1"),
    ]
    assert all(0.0 < call["time_budget"] <= 0.5 for call in searches.calls)
    assert searches.calls[1]["time_budget"] < searches.calls[0]["time_budget"]
    assert not shortcuts.calls

    # No time for the repair: the fallback searches and shortens with the stream of the
    # fallback, within what is left of the 5 s.
    searches.calls.clear()
    fallback = planner_with(arm3, fixtures_root, [THROUGH], repair_budget=1e-12).plan(
        START, GOAL, SCENE, 5.0, seed=9
    )

    assert fallback.details[STAGE] == FALLBACK_STEP
    ((search,),) = (searches.calls,)
    ((shortened,),) = (shortcuts.calls,)
    assert search["seed"] == shortened["seed"] == stream_seed(9, FALLBACK_STREAM)
    assert 0.0 < shortened["time_budget"] < search["time_budget"] < 5.0
    assert shortened["arguments"][2] == CONFIG.shortcut
    assert search["arguments"][4] == CONFIG.rrt_connect


def test_used_time_budget_ends_the_query_in_the_check(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    planner = planner_with(arm3, fixtures_root, [THROUGH, OVER])

    result = planner.plan(START, GOAL, SCENE, 0.0, seed=0)

    assert result.status is PlanStatus.TIMEOUT and result.clock_cut
    assert result.details[STAGE] == CHECK_STEP and result.iterations == 0


def test_repaired_path_gets_a_trajectory_that_the_judge_accepts(
    arm3: RobotConfig, fixtures_root: Path, prepared: PlanningScene
) -> None:
    planner = planner_with(arm3, fixtures_root, [NEAR_THE_START], postprocessing=POSTPROCESSING)

    result = planner.plan(START, GOAL, SCENE, 5.0, seed=0)

    assert result.details[STAGE] == REPAIR_STEP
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


def test_clock_cut_marks_each_stage_whose_budget_ran_out(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr("movefree.hybrid.learned.time", clock)
    monkeypatch.setattr("movefree.hybrid.il_hybrid.time", clock)

    def repair_taking(seconds: float, *, repaired: bool) -> None:
        def stand_in(*_: object, **__: object) -> Repair:
            clock.now += seconds
            if repaired:
                return Repair(REPAIRED, path_of(OVER), 1, 1.0, 5)
            return Repair(PlanStatus.TIMEOUT.value, None, 0, 0.0, 5)

        monkeypatch.setattr(il_hybrid, "repair_path", stand_in)

    def fallback(status: PlanStatus) -> None:
        found = status is PlanStatus.SUCCESS
        result = RRTConnectResult(status, path_of(OVER) if found else None, 3, 4, 5, 0.0)
        monkeypatch.setattr(il_hybrid, "rrt_connect", lambda *_, **__: result)
        monkeypatch.setattr(il_hybrid, "shortcut_and_prune", lambda _, path, *__, **___: path)

    def plan(inner: np.ndarray, budget: float) -> PlanResult:
        clock.now = -1.0
        planner = planner_with(arm3, fixtures_root, [inner], repair_budget=2.0)
        return planner.plan(START, GOAL, SCENE, budget, seed=0)

    # The clock reads 0 and 1 around the scene model, 2 at the start, 3 after the
    # sampling, 4 before the candidate and 5 after the check; the time left is read at 6.
    # A free candidate within its budget, and one whose check reaches the budget of 3 s,
    # where the time limit of the judge makes the verdict depend on the clock.
    assert not plan(OVER, 4.0).clock_cut
    at_limit = plan(OVER, 3.0)
    assert at_limit.status is PlanStatus.SUCCESS and at_limit.clock_cut
    # A repair read at 7, inside its budget of 2 s, and one that took 1 s more, so that it
    # reached its budget exactly.
    repair_taking(0.0, repaired=True)
    assert not plan(THROUGH, 100.0).clock_cut
    repair_taking(1.0, repaired=True)
    reached = plan(THROUGH, 100.0)
    assert reached.status is PlanStatus.SUCCESS and reached.clock_cut
    # A failed repair inside its budget, then a fallback whose search ran out of time,
    # one that found its path, and one that ended at the budget of the query.
    repair_taking(0.0, repaired=False)
    fallback(PlanStatus.TIMEOUT)
    timed_out = plan(THROUGH, 100.0)
    assert timed_out.status is PlanStatus.TIMEOUT and timed_out.clock_cut
    fallback(PlanStatus.SUCCESS)
    assert not plan(THROUGH, 100.0).clock_cut
    # The fallback ends at the reading of 9, 7 s after the start of a query of 7 s.
    assert plan(THROUGH, 7.0).clock_cut
