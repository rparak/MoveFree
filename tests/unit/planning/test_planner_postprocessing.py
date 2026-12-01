"""Tests of the planner in full mode: the path with its timed trajectory, on the test arm."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from movefree.config import (
    CollisionConfig,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    ShortcutConfig,
    SplineConfig,
    TimeParametrizationConfig,
)
from movefree.optim import PostProcessStatus, limit_usage
from movefree.planning import SEARCH_STEP, SHORTCUT_STEP, PlanStatus, RRTConnectPlanner
from movefree.planning import planner as planner_module
from movefree.scenes import Obstacle, Scene

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
CONFIG = RRTConnectPlannerConfig(
    time_limit=5.0,
    rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=3000),
    shortcut=ShortcutConfig(max_iterations=30),
)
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
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
WALL = Obstacle(position=(0.8, 0.0, 0.75), size=(0.01, 1.2, 1.5), yaw=math.pi / 2)
START, GOAL = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
SCENE = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(PLATE,))
SEEDS = range(6)


@pytest.fixture
def full(arm3: RobotConfig, fixtures_root: Path) -> RRTConnectPlanner:
    return RRTConnectPlanner(arm3, COLLISION, CONFIG, fixtures_root, POSTPROCESSING)


@pytest.fixture
def dataset_mode(arm3: RobotConfig, fixtures_root: Path) -> RRTConnectPlanner:
    return RRTConnectPlanner(arm3, COLLISION, CONFIG, fixtures_root)


def test_full_mode_adds_a_trajectory_to_the_same_path(
    full: RRTConnectPlanner, dataset_mode: RRTConnectPlanner
) -> None:
    timed = 0
    for seed in SEEDS:
        result = full.plan(START, GOAL, SCENE, math.inf, seed=seed)
        plain = dataset_mode.plan(START, GOAL, SCENE, math.inf, seed=seed)

        # The geometric path does not depend on the mode.
        assert result.status is plain.status is PlanStatus.SUCCESS
        assert np.array_equal(result.path, plain.path)
        assert np.array_equal(result.raw_path, plain.raw_path)
        assert result.min_clearance == plain.min_clearance
        assert plain.trajectory is None and plain.duration is None
        assert plain.postprocessing is None
        assert result.postprocessing is not None
        if result.postprocessing.status is not PostProcessStatus.SUCCESS:
            # The path is kept; there is no trajectory.
            assert result.trajectory is None and result.duration is None
            continue
        timed += 1
        trajectory = result.trajectory
        assert result.duration == trajectory.duration > 0.3
        assert trajectory.position(0.0) == pytest.approx(START, abs=1e-9)
        assert trajectory.position(trajectory.duration) == pytest.approx(GOAL, abs=1e-6)
        prepared = full.prepare(SCENE)
        positions = trajectory.position(trajectory.sample_times(0.002))
        assert all(prepared.checker.is_free(q) for q in positions)
        assert limit_usage(trajectory, prepared.robot, 0.00037).within_limits
    assert timed >= len(SEEDS) - 1


def test_planning_time_is_the_time_to_the_geometric_path(
    full: RRTConnectPlanner, dataset_mode: RRTConnectPlanner
) -> None:
    result = full.plan(START, GOAL, SCENE, math.inf, seed=1)
    plain = dataset_mode.plan(START, GOAL, SCENE, math.inf, seed=1)

    times = result.step_times
    # The steps on the way to the geometric path, by name: the search and shortcut and
    # prune. The post-processing is reported apart from them.
    assert list(times) == [SEARCH_STEP, SHORTCUT_STEP] == ["search", "shortcut_and_prune"]
    assert result.planning_time == pytest.approx(sum(times.values()))
    assert min(times.values()) > 0.0
    assert result.postprocessing.spline_time > 0.0
    assert result.postprocessing.time_parametrization_time > 0.0
    # In dataset mode the post-processing does not run; the steps are the same.
    assert plain.postprocessing is None
    assert list(plain.step_times) == [SEARCH_STEP, SHORTCUT_STEP]
    assert plain.planning_time == pytest.approx(sum(plain.step_times.values()))


def test_scene_model_is_built_once_per_scene_and_its_time_is_reported_apart(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = RRTConnectPlanner(arm3, COLLISION, CONFIG, fixtures_root)
    other = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=())
    # A clock that only the build of a model and the search move: 7 s and 3 s. No real
    # time is compared, so a slow machine cannot change the outcome.
    build_time, search_time = 7.0, 3.0
    clock, built = [0.0], []
    build, search = planner_module.build_scene_model, planner_module.rrt_connect

    def timed_build(robot: object, obstacles: object, root: object) -> object:
        built.append(obstacles)
        clock[0] += build_time
        return build(robot, obstacles, root)

    def timed_search(*arguments: object, **keywords: object) -> object:
        clock[0] += search_time
        return search(*arguments, **keywords)

    monkeypatch.setattr(planner_module.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(planner_module, "build_scene_model", timed_build)
    monkeypatch.setattr(planner_module, "rrt_connect", timed_search)

    first = planner.plan(START, GOAL, SCENE, math.inf, seed=0)

    # The first query of a scene builds its model. The time of the build is the scene
    # model time, all of it and nothing else, and no part of the planning time.
    assert built == [SCENE.obstacles]
    assert first.scene_model_time == build_time
    assert first.planning_time == search_time
    assert first.step_times == {SEARCH_STEP: search_time, SHORTCUT_STEP: 0.0}
    prepared = planner.prepare(SCENE)
    # A second query in the same scene gets the model that is there: nothing is built,
    # and the time of the build is not reported a second time.
    again = planner.plan(START, GOAL, SCENE, math.inf, seed=1)
    assert built == [SCENE.obstacles]
    assert planner.prepare(SCENE) is prepared
    assert again.scene_model_time == 0.0
    assert again.planning_time == search_time
    # A query in another scene builds the model of that scene, and reports its time.
    moved = planner.plan(START, GOAL, other, math.inf, seed=0)
    assert built == [SCENE.obstacles, ()]
    assert moved.scene_model_time == build_time
    assert planner.prepare(other) is not prepared


def test_query_whose_start_is_its_goal_has_a_path_and_nothing_to_time(
    full: RRTConnectPlanner,
) -> None:
    result = full.plan(START, START, SCENE, math.inf, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert result.path.tolist() == [START.tolist(), START.tolist()]
    assert result.postprocessing.status is PostProcessStatus.NO_MOTION
    assert result.trajectory is None and result.duration is None


def test_time_of_the_post_processing_does_not_count_as_planning_time(
    full: RRTConnectPlanner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pause = 0.3
    real_postprocess = planner_module.postprocess

    def slow_postprocess(*arguments: object) -> object:
        time.sleep(pause)
        return real_postprocess(*arguments)

    monkeypatch.setattr(planner_module, "postprocess", slow_postprocess)
    started = time.perf_counter()

    result = full.plan(START, GOAL, SCENE, math.inf, seed=0)

    elapsed = time.perf_counter() - started
    # The whole query took the planning and at least the pause; the pause is not in the
    # planning time, nor in the times of the two steps of the post-processing.
    assert result.planning_time <= elapsed - pause
    processed = result.postprocessing
    assert (
        sum(result.step_times.values())
        + processed.spline_time
        + processed.time_parametrization_time
        <= elapsed - pause
    )


def test_query_without_a_path_has_no_post_processing(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    config = RRTConnectPlannerConfig(
        time_limit=5.0,
        rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=40),
        shortcut=ShortcutConfig(max_iterations=30),
    )
    blocked = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(WALL,))
    planner = RRTConnectPlanner(arm3, COLLISION, config, fixtures_root, POSTPROCESSING)

    result = planner.plan(START, GOAL, blocked, math.inf, seed=0)

    assert result.status is PlanStatus.ITERATION_LIMIT
    assert result.path is None and result.trajectory is None and result.duration is None
    assert result.postprocessing is None
    assert result.step_times == {SEARCH_STEP: result.planning_time, SHORTCUT_STEP: 0.0}


def test_failed_post_processing_keeps_the_path_and_the_status(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A spline that may not be refitted is given up as soon as its recheck fails; whether
    # it fails depends on the path, so the recheck is made to refuse every spline.
    planner = RRTConnectPlanner(arm3, COLLISION, CONFIG, fixtures_root, POSTPROCESSING)
    monkeypatch.setattr(
        "movefree.optim.spline._failed_stretches",
        lambda spline, checker, step: np.ones(len(spline.parameters) - 1, dtype=bool),
    )

    result = planner.plan(START, GOAL, SCENE, math.inf, seed=0)

    assert result.status is PlanStatus.SUCCESS
    assert result.path is not None
    assert result.postprocessing.status is PostProcessStatus.NO_SPLINE
    assert result.trajectory is None and result.duration is None
    assert result.postprocessing.spline_time > 0.0
    assert result.postprocessing.time_parametrization_time == 0.0
