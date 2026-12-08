"""Tests of the planner with the shared interface, on the analytic test arm."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    ShortcutConfig,
)
from movefree.planning import (
    PlanStatus,
    RRTConnectPlanner,
    RRTConnectResult,
    path_length,
    shortcut_and_prune,
)
from movefree.planning import planner as planner_module
from movefree.scenes import Obstacle, Scene

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
CONFIG = RRTConnectPlannerConfig(
    time_limit=5.0,
    rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=3000),
    shortcut=ShortcutConfig(max_iterations=30),
)
# A plate in front of link_3 (tests/unit/planning/test_rrt_connect.py): turning joint_1
# from one side to the other is blocked, the outer links must pitch around it.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
# A wall that link_1 cannot pass.
WALL = Obstacle(position=(0.8, 0.0, 0.75), size=(0.01, 1.2, 1.5), yaw=math.pi / 2)
START, GOAL = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
SCENE = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(PLATE,))


@pytest.fixture
def planner(arm3: RobotConfig, fixtures_root: Path) -> RRTConnectPlanner:
    return RRTConnectPlanner(arm3, COLLISION, CONFIG, fixtures_root)


def test_plan_is_a_shortened_collision_free_path(planner: RRTConnectPlanner) -> None:
    result = planner.plan(START, GOAL, SCENE, math.inf, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert result.path[0].tolist() == START.tolist()
    assert result.path[-1].tolist() == GOAL.tolist()
    assert result.raw_path[0].tolist() == START.tolist()
    # Shortened: not longer and with fewer waypoints than the search result, but longer
    # than the straight line, which the plate blocks.
    assert 1.0 < path_length(result.path) <= path_length(result.raw_path)
    assert len(result.path) < len(result.raw_path)
    # Every segment is accepted by the checker of the scene, with the safety margin.
    checker = planner.prepare(SCENE).checker
    for start, end in zip(result.path[:-1], result.path[1:], strict=True):
        assert checker.is_segment_free(start, end)
    assert result.min_clearance == pytest.approx(
        min(checker.obstacle_clearance(q) for q in checker.path_configurations(result.path))
    )
    assert COLLISION.safety_margin <= result.min_clearance < 0.3
    assert result.planning_time > 0.0
    assert result.iterations >= 1
    # No timed trajectory yet.
    assert result.trajectory is None and result.duration is None


def test_plan_without_time_limit_is_a_pure_function_of_the_seed(
    planner: RRTConnectPlanner, arm3: RobotConfig, fixtures_root: Path
) -> None:
    first = planner.plan(START, GOAL, SCENE, math.inf, seed=3)
    again = RRTConnectPlanner(arm3, COLLISION, CONFIG, fixtures_root).plan(
        START, GOAL, SCENE, math.inf, seed=3
    )
    other = planner.plan(START, GOAL, SCENE, math.inf, seed=4)

    assert np.array_equal(first.path, again.path)
    assert np.array_equal(first.raw_path, again.raw_path)
    assert first.min_clearance == again.min_clearance
    assert not np.array_equal(first.raw_path, other.raw_path)


def test_start_and_goal_are_those_of_the_call_not_of_the_scene(
    planner: RRTConnectPlanner,
) -> None:
    other_goal = np.array([0.6, 0.3, -0.2])

    result = planner.plan(START, other_goal, SCENE, math.inf, seed=0)

    assert result.path[-1].tolist() == other_goal.tolist()


def test_unsolved_query_has_no_path(arm3: RobotConfig, fixtures_root: Path) -> None:
    config = RRTConnectPlannerConfig(
        time_limit=5.0,
        rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=40),
        shortcut=ShortcutConfig(max_iterations=30),
    )
    blocked = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(WALL,))

    result = RRTConnectPlanner(arm3, COLLISION, config, fixtures_root).plan(
        START, GOAL, blocked, math.inf, seed=0
    )

    assert result.status is PlanStatus.ITERATION_LIMIT
    assert result.iterations == 40
    assert result.path is None and result.raw_path is None
    assert result.min_clearance is None
    # The search ended at its iteration limit, not by the clock.
    assert not result.clock_cut


def test_time_budget_ends_the_search(planner: RRTConnectPlanner) -> None:
    blocked = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(WALL,))

    result = planner.plan(START, GOAL, blocked, 0.0, seed=0)

    assert result.status is PlanStatus.TIMEOUT
    assert result.path is None and result.clock_cut
    assert not planner.plan(START, GOAL, SCENE, math.inf, seed=0).clock_cut
    with pytest.raises(ValueError, match="time_budget must not be negative"):
        planner.plan(START, GOAL, SCENE, -1.0, seed=0)


def test_start_in_collision_is_reported(planner: RRTConnectPlanner) -> None:
    # link_3 through the plate.
    result = planner.plan(np.zeros(3), GOAL, SCENE, math.inf, seed=0)

    assert result.status is PlanStatus.INVALID_START
    assert result.path is None


def test_scene_is_prepared_once_for_several_queries(planner: RRTConnectPlanner) -> None:
    first = planner.prepare(SCENE)
    same_obstacles = Scene(q_start=(0.1, 0.0, 0.0), q_goal=tuple(GOAL), obstacles=(PLATE,))
    other = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(WALL,))

    assert planner.prepare(same_obstacles) is first
    assert planner.prepare(other) is not first
    assert planner.prepare(other).model.ngeom == first.model.ngeom


def test_path_is_the_raw_path_shortened_with_the_same_seed(planner: RRTConnectPlanner) -> None:
    result = planner.plan(START, GOAL, SCENE, math.inf, seed=5)

    checker = planner.prepare(SCENE).checker
    expected = shortcut_and_prune(
        checker, result.raw_path, CONFIG.shortcut, seed=5, time_budget=math.inf
    )
    other_seed = shortcut_and_prune(
        checker, result.raw_path, CONFIG.shortcut, seed=0, time_budget=math.inf
    )
    assert np.array_equal(result.path, expected)
    assert not np.array_equal(expected, other_seed)


class FakeSteps:
    """Stands in for the clock, the search and the shortcut: each step takes a fixed time."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, planner: RRTConnectPlanner) -> None:
        self.now = 0.0
        self.shortcut_budget: float | None = None
        raw = np.array([START, [0.0, 1.0, 0.0], GOAL])
        prepare = planner.prepare

        def slow_prepare(scene: Scene) -> object:
            self.now += 100.0
            return prepare(scene)

        def search(*_: object, time_budget: float, **__: object) -> RRTConnectResult:
            self.now += 3.0
            return RRTConnectResult(PlanStatus.SUCCESS, raw, 7, 9, 11, 3.0)

        def shorten(
            _: object, path: np.ndarray, *__: object, time_budget: float, **___: object
        ) -> np.ndarray:
            self.shortcut_budget = time_budget
            self.now += 2.0
            return path[[0, 2]]

        monkeypatch.setattr(planner, "prepare", slow_prepare)
        monkeypatch.setattr(planner_module.time, "perf_counter", lambda: self.now)
        monkeypatch.setattr(planner_module, "rrt_connect", search)
        monkeypatch.setattr(planner_module, "shortcut_and_prune", shorten)


def test_shortcut_gets_what_the_search_left_of_the_time_budget(
    planner: RRTConnectPlanner, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = FakeSteps(monkeypatch, planner)

    result = planner.plan(START, GOAL, SCENE, 10.0, seed=0)

    # The search took 3 of the 10 seconds, and search and shortcut 5: nothing was cut.
    assert steps.shortcut_budget == pytest.approx(7.0)
    assert not result.clock_cut
    # Search and shortcut, without the 100 s in which the model of the scene was built.
    assert result.planning_time == pytest.approx(5.0)
    assert result.iterations == 7
    assert result.path.tolist() == [START.tolist(), GOAL.tolist()]


def test_shortcut_gets_no_time_when_the_search_used_the_budget(
    planner: RRTConnectPlanner, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = FakeSteps(monkeypatch, planner)

    result = planner.plan(START, GOAL, SCENE, 2.5, seed=0)

    assert steps.shortcut_budget == 0.0
    # The search found its path, the shortcut had no time: the clock cut the query short.
    assert result.clock_cut


def test_query_that_reaches_its_time_budget_exactly_is_marked_as_cut(
    planner: RRTConnectPlanner, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeSteps(monkeypatch, planner)

    # Search 3 s and shortcut 2 s: the budget of 5 s is used up.
    assert planner.plan(START, GOAL, SCENE, 5.0, seed=0).clock_cut


def test_scene_whose_obstacles_change_in_place_is_prepared_again(
    planner: RRTConnectPlanner,
) -> None:
    scene = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=[PLATE])
    first = planner.prepare(scene)

    scene.obstacles.append(WALL)

    assert planner.prepare(scene) is not first
    assert planner.prepare(scene).model.ngeom == first.model.ngeom + 1
