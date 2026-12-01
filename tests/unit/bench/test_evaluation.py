"""Tests of the judgement and the metrics of the benchmark, on the analytic test arm."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.evaluation import (
    EvaluationRecord,
    no_scene_record,
    path_is_valid,
    record_of,
    summarize_evaluation,
    trajectory_is_valid,
)
from movefree.collision import CollisionChecker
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
from movefree.planning import PlanStatus, RRTConnectPlanner
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, Scene, build_scene_model

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
PLANNER = RRTConnectPlannerConfig(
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
# A plate in front of link_3: turning joint_1 from one side to the other is blocked.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
START, GOAL = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
SCENE = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(PLATE,))
OVER_THE_PLATE = np.array([START, [0.0, -0.6, -0.6], GOAL])
TOLERANCE = 1e-9
CHECK_STEP = 0.001


@pytest.fixture(scope="module")
def checker(arm3: RobotConfig, fixtures_root: Path) -> CollisionChecker:
    """The checker of the evaluation, built apart from any planner."""
    model = build_scene_model(arm3, (PLATE,), fixtures_root)
    return CollisionChecker(model, RobotModel.from_model(model, arm3), COLLISION)


@pytest.fixture(scope="module")
def robot(arm3: RobotConfig, fixtures_root: Path) -> RobotModel:
    return RobotModel.from_model(build_scene_model(arm3, (PLATE,), fixtures_root), arm3)


@pytest.fixture(scope="module")
def planned(arm3: RobotConfig, fixtures_root: Path) -> object:
    """A result of the planner in full mode, with a timed trajectory."""
    planner = RRTConnectPlanner(arm3, COLLISION, PLANNER, fixtures_root, POSTPROCESSING)
    for seed in range(5):
        result = planner.plan(START, GOAL, SCENE, math.inf, seed=seed)
        if result.trajectory is not None:
            return result
    raise AssertionError("no query of the fixture got a trajectory")


def test_collision_free_path_from_start_to_goal_is_accepted(checker: CollisionChecker) -> None:
    assert path_is_valid(OVER_THE_PLATE, START, GOAL, checker, TOLERANCE)


def test_path_is_judged_whatever_the_planner_claims(checker: CollisionChecker) -> None:
    through_the_plate = np.array([START, GOAL])
    stops_short = OVER_THE_PLATE[:2]
    wrong_start = OVER_THE_PLATE.copy()
    wrong_start[0, 1] += 1e-6
    off_goal = OVER_THE_PLATE.copy()
    off_goal[-1, 2] -= 1e-6

    assert not path_is_valid(None, START, GOAL, checker, TOLERANCE)
    # The straight motion is blocked by the plate.
    assert not path_is_valid(through_the_plate, START, GOAL, checker, TOLERANCE)
    assert not path_is_valid(stops_short, START, GOAL, checker, TOLERANCE)
    assert not path_is_valid(wrong_start, START, GOAL, checker, TOLERANCE)
    assert not path_is_valid(off_goal, START, GOAL, checker, TOLERANCE)
    # A looser tolerance accepts the ends that are a millionth of a radian off.
    assert path_is_valid(off_goal, START, GOAL, checker, 1e-5)
    assert path_is_valid(wrong_start, START, GOAL, checker, 1e-5)


@pytest.mark.parametrize(
    "path",
    [
        np.array([START]),
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        np.array([START, [np.nan, 0.0, 0.0], GOAL]),
        START,
    ],
)
def test_malformed_path_is_not_a_success(checker: CollisionChecker, path: np.ndarray) -> None:
    assert not path_is_valid(path, START, GOAL, checker, TOLERANCE)


def test_trajectory_of_the_planner_is_accepted(
    planned: object, checker: CollisionChecker, robot: RobotModel
) -> None:
    assert path_is_valid(planned.path, START, GOAL, checker, TOLERANCE)
    assert trajectory_is_valid(planned, START, GOAL, checker, robot, 1e-6, CHECK_STEP) is True


def test_trajectory_is_judged_by_collisions_limits_and_its_ends(
    planned: object, checker: CollisionChecker, robot: RobotModel, arm3: RobotConfig
) -> None:
    def judged(result: object, used_checker: CollisionChecker, used_robot: RobotModel) -> object:
        return trajectory_is_valid(result, START, GOAL, used_checker, used_robot, 1e-6, CHECK_STEP)

    # A query without a trajectory has nothing to judge.
    without = dataclasses.replace(planned, trajectory=None, duration=None)
    assert judged(without, checker, robot) is None
    # Another goal than the one the motion ends at.
    assert trajectory_is_valid(planned, START, GOAL + 0.01, checker, robot, 1e-6, CHECK_STEP) is (
        False
    )
    # A checker with a margin of 30 cm refuses the spline, which passes the plate closer.
    wide = CollisionChecker(
        checker._model, robot, dataclasses.replace(COLLISION, safety_margin=0.3)
    )
    assert judged(planned, wide, robot) is False
    # A robot with a third of the acceleration limit: the motion is too fast for it.
    slow_config = dataclasses.replace(
        arm3,
        joints=tuple(
            dataclasses.replace(joint, acceleration_max=joint.acceleration_max / 3.0)
            for joint in arm3.joints
        ),
    )
    slow_robot = RobotModel.from_model(checker._model, slow_config)
    assert judged(planned, checker, slow_robot) is False


def test_record_holds_the_outcome_and_the_time_of_every_step(planned: object) -> None:
    record = record_of(
        planned,
        scene_seed=7,
        planner_seed=3,
        method="rrt_connect",
        warmup=False,
        success=True,
        trajectory_valid=True,
    )

    assert (record.scene_seed, record.planner_seed, record.method) == (7, 3, "rrt_connect")
    assert record.status == "success" and record.success and not record.warmup
    assert record.planning_time == planned.planning_time
    assert record.search_time + record.shortcut_time == pytest.approx(record.planning_time)
    assert record.spline_time == planned.step_times.spline > 0.0
    assert record.time_parametrization_time == planned.step_times.time_parametrization > 0.0
    assert record.waypoints == len(planned.path)
    assert record.path_length == pytest.approx(
        np.linalg.norm(np.diff(planned.path, axis=0), axis=1).sum()
    )
    assert record.min_clearance == planned.min_clearance
    assert record.postprocessing_status == "success"
    assert record.duration == planned.duration
    assert record.time_scale == planned.trajectory.time_scale
    assert 0.9 < record.acceleration_usage <= 1.0 + 1e-9
    assert record.trajectory_valid is True
    json.dumps(dataclasses.asdict(record), allow_nan=False)


def query(
    scene_seed: int,
    *,
    success: bool = True,
    warmup: bool = False,
    planning_time: float = 0.2,
    duration: float | None = 2.0,
    status: str = "success",
    time_scale: float | None = 1.0,
    postprocessing_status: str | None = "success",
) -> EvaluationRecord:
    """A hand-made record; a query without a path has no path metrics."""
    solved = status == "success"
    return EvaluationRecord(
        scene_seed=scene_seed,
        planner_seed=0,
        method="rrt_connect",
        warmup=warmup,
        status=status,
        success=success,
        planning_time=planning_time,
        search_time=planning_time / 4.0,
        shortcut_time=3.0 * planning_time / 4.0,
        spline_time=0.03 if solved else 0.0,
        time_parametrization_time=0.01 if solved else 0.0,
        iterations=10,
        waypoints=4 if solved else None,
        path_length=3.0 if solved else None,
        min_clearance=0.01 + 0.001 * scene_seed if solved else None,
        postprocessing_status=postprocessing_status if solved else None,
        trajectory_valid=(duration is not None) if solved and duration is not None else None,
        duration=duration if solved else None,
        spline_refits=0 if solved else None,
        time_scale=time_scale if solved and duration is not None else None,
        velocity_usage=0.98 if solved and duration is not None else None,
        acceleration_usage=0.99 if solved and duration is not None else None,
    )


# Scene 0 is a warm-up query that took long. Scene 3 ran into the time limit. Scene 4
# was claimed by the planner and refused by the evaluation. Scene 5 has a path without a
# trajectory. Scene 6 was slowed down. Scene 9 gave no scene.
RECORDS = [
    query(0, warmup=True, planning_time=4.0),
    query(1, planning_time=0.1, duration=1.0),
    query(2, planning_time=0.3, duration=3.0),
    query(3, success=False, status="timeout", planning_time=5.0),
    query(4, success=False, planning_time=0.2),
    query(5, planning_time=0.2, duration=None, postprocessing_status="no_spline"),
    query(6, planning_time=0.4, duration=2.0, time_scale=1.01),
    no_scene_record(scene_seed=9, planner_seed=0, method="rrt_connect", warmup=False),
]


def test_metrics_follow_the_evaluation_protocol() -> None:
    metrics = summarize_evaluation(reversed(RECORDS))

    # Five of the seven scenes with a scene are solved; the warm-up query counts here.
    assert metrics["queries"] == {
        "count": 8,
        "no_scene": 1,
        "by_status": {"success": 6, "timeout": 1},
        "successes": 5,
        "success_rate": 5 / 7,
    }
    assert metrics["claimed_but_rejected"] == 1
    # The timing statistics leave the warm-up query out.
    assert metrics["timed_queries"] == {"count": 6, "successes": 4}
    assert metrics["planning_time_s"]["median"] == pytest.approx(0.25)
    assert metrics["planning_time_s"]["mean"] == pytest.approx(
        (0.1 + 0.3 + 5.0 + 0.2 + 0.2 + 0.4) / 6
    )
    assert metrics["planning_time_solved_s"]["mean"] == pytest.approx(0.25)
    assert metrics["planning_time_solved_s"]["p95"] == pytest.approx(0.385)
    # A quarter of the planning time is the search, three quarters shortcut and prune.
    steps = metrics["step_time_s"]
    assert steps["search"]["mean"] == pytest.approx(0.0625)
    assert steps["shortcut_and_prune"]["mean"] == pytest.approx(0.1875)
    assert steps["spline"]["median"] == pytest.approx(0.03)
    assert steps["time_parametrization"]["median"] == pytest.approx(0.01)
    assert metrics["postprocessing_time_s"]["median"] == pytest.approx(0.04)
    # Path metrics over the five solved queries, the warm-up one included.
    assert metrics["path_length_rad"]["mean"] == pytest.approx(3.0)
    assert metrics["waypoints"]["median"] == 4.0
    assert metrics["min_clearance_m"]["min"] == pytest.approx(0.01)
    assert metrics["min_clearance_m"]["median"] == pytest.approx(0.012)
    # Four solved queries have a trajectory: durations 2, 1, 3 and 2 s.
    assert metrics["trajectory_duration_s"]["mean"] == pytest.approx(2.0)
    assert metrics["trajectories"] == {
        "count": 4,
        "valid": 4,
        "by_postprocessing_status": {"no_spline": 1, "success": 4},
        "slowed_down": 1,
        "max_velocity_usage": 0.98,
        "max_acceleration_usage": 0.99,
    }
    json.dumps(metrics, allow_nan=False)


def test_metrics_of_no_query_are_empty() -> None:
    metrics = summarize_evaluation([])

    assert metrics["queries"]["count"] == 0
    assert metrics["queries"]["success_rate"] is None
    assert metrics["planning_time_s"] is None
    assert metrics["step_time_s"]["search"] is None
    assert metrics["trajectories"]["max_acceleration_usage"] is None
    json.dumps(metrics, allow_nan=False)


def test_unsolved_query_is_recorded_without_path_metrics(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    wall = Obstacle(position=(0.8, 0.0, 0.75), size=(0.01, 1.2, 1.5), yaw=math.pi / 2)
    blocked = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(wall,))
    config = dataclasses.replace(
        PLANNER, rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=40)
    )
    planner = RRTConnectPlanner(arm3, COLLISION, config, fixtures_root, POSTPROCESSING)
    result = planner.plan(START, GOAL, blocked, math.inf, seed=0)
    assert result.status is PlanStatus.ITERATION_LIMIT

    record = record_of(
        result,
        scene_seed=1,
        planner_seed=0,
        method="rrt_connect",
        warmup=True,
        success=False,
        trajectory_valid=None,
    )

    assert record.status == "iteration_limit" and not record.success and record.warmup
    assert record.waypoints is None and record.path_length is None
    assert record.duration is None and record.postprocessing_status is None
    assert record.search_time == pytest.approx(record.planning_time)
    assert (record.shortcut_time, record.spline_time) == (0.0, 0.0)
    json.dumps(dataclasses.asdict(record), allow_nan=False)
