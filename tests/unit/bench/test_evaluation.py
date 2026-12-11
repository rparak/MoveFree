"""Tests of the judgement, the query loop and the metrics of the benchmark, on the test arm."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from movefree import hybrid
from movefree.bench import evaluation
from movefree.bench.evaluation import (
    ERROR,
    EvaluationRecord,
    judge,
    motion_configurations,
    path_is_valid,
    record_of,
    run_benchmark,
    summarize_evaluation,
    unplanned_record,
)
from movefree.bench.stored import PathStore, read_paths
from movefree.bench.survey import NO_SCENE, QueryLog
from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    EvaluationConfig,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    ShortcutConfig,
    SplineConfig,
    TimeParametrizationConfig,
)
from movefree.optim import PathSpline, spline_configurations, time_parametrize
from movefree.planning import PlanResult, PlanStatus, RRTConnectPlanner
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
THROUGH_THE_PLATE = np.array([START, GOAL])
TOLERANCE = 1e-9
# The step of the evaluation: not that of the post-processing, nor a multiple of it.
CHECK_STEP = 0.00037
TIME_LIMIT = 5.0
EVALUATION = EvaluationConfig(
    method="rrt_connect",
    robot=Path("robots/arm3.yaml"),
    scenes=Path("scenes/train.yaml"),
    collision=Path("collision/checker.yaml"),
    planner=Path("planners/rrt_connect.yaml"),
    postprocessing=Path("planners/postprocessing.yaml"),
    first_scene_seed=0,
    scene_count=4,
    planner_seed=3,
    warmup_queries=2,
    goal_tolerance=TOLERANCE,
    trajectory_check_time_step=CHECK_STEP,
)


@pytest.fixture(scope="module")
def checker(arm3: RobotConfig, fixtures_root: Path) -> CollisionChecker:
    """The checker of the evaluation, built apart from any planner."""
    model = build_scene_model(arm3, (PLATE,), fixtures_root)
    return CollisionChecker(model, RobotModel.from_model(model, arm3), COLLISION)


@pytest.fixture(scope="module")
def robot(arm3: RobotConfig, fixtures_root: Path) -> RobotModel:
    return RobotModel.from_model(build_scene_model(arm3, (PLATE,), fixtures_root), arm3)


@pytest.fixture(scope="module")
def planned(arm3: RobotConfig, fixtures_root: Path) -> PlanResult:
    """A result of the planner in full mode, with a timed trajectory."""
    planner = RRTConnectPlanner(arm3, COLLISION, PLANNER, fixtures_root, POSTPROCESSING)
    for seed in range(5):
        result = planner.plan(START, GOAL, SCENE, math.inf, seed=seed)
        if result.trajectory is not None:
            return result
    raise AssertionError("no query of the fixture got a trajectory")


def judged(
    result: PlanResult,
    used_checker: CollisionChecker,
    used_robot: RobotModel,
    *,
    goal: np.ndarray = GOAL,
    time_limit: float = TIME_LIMIT,
) -> object:
    return judge(
        result,
        START,
        goal,
        used_checker,
        used_robot,
        time_limit=time_limit,
        goal_tolerance=1e-6,
        trajectory_check_time_step=CHECK_STEP,
    )


def claimed(path: np.ndarray | None, *, planning_time: float = 0.01) -> PlanResult:
    """A result as a planner without a search hands it in: a path and its own time."""
    return PlanResult(
        status=PlanStatus.SUCCESS,
        path=path,
        raw_path=path,
        planning_time=planning_time,
        iterations=0,
        min_clearance=1.0,
        step_times={"inference": 0.75 * planning_time, "check": 0.25 * planning_time},
    )


def test_collision_free_path_from_start_to_goal_is_accepted(checker: CollisionChecker) -> None:
    assert path_is_valid(OVER_THE_PLATE, START, GOAL, checker, TOLERANCE)


def test_path_is_judged_whatever_the_planner_claims(checker: CollisionChecker) -> None:
    stops_short = OVER_THE_PLATE[:2]
    wrong_start = OVER_THE_PLATE.copy()
    wrong_start[0, 1] += 1e-6
    off_goal = OVER_THE_PLATE.copy()
    off_goal[-1, 2] -= 1e-6

    assert not path_is_valid(None, START, GOAL, checker, TOLERANCE)
    # The straight motion is blocked by the plate.
    assert not path_is_valid(THROUGH_THE_PLATE, START, GOAL, checker, TOLERANCE)
    assert not path_is_valid(stops_short, START, GOAL, checker, TOLERANCE)
    assert not path_is_valid(wrong_start, START, GOAL, checker, TOLERANCE)
    assert not path_is_valid(off_goal, START, GOAL, checker, TOLERANCE)
    # A looser tolerance accepts the ends that are a millionth of a radian off.
    assert path_is_valid(off_goal, START, GOAL, checker, 1e-5)
    assert path_is_valid(wrong_start, START, GOAL, checker, 1e-5)


def segments_only(path: np.ndarray, checker: CollisionChecker) -> bool:
    """The verdict of the dense check of the segments alone, as the judge gave it at first."""
    return all(
        checker.is_segment_free(start, end) for start, end in zip(path[:-1], path[1:], strict=True)
    )


def test_checking_the_waypoints_first_changes_no_verdict(checker: CollisionChecker) -> None:
    rng = np.random.default_rng(11)
    verdicts = []
    for _ in range(300):
        # Paths over, beside and through the plate, some beyond the joint limits of 3 rad.
        middle = rng.uniform(-3.4, 3.4, size=(int(rng.integers(1, 4)), 3))
        middle[:, 0] *= rng.choice([0.05, 1.0])
        path = np.array([START, *middle, GOAL])

        valid = path_is_valid(path, START, GOAL, checker, TOLERANCE)

        assert valid == segments_only(path, checker)
        verdicts.append(valid)
    # Both verdicts occur, or the comparison would mean little.
    assert 10 < sum(verdicts) < 290


def test_waypoint_that_is_not_free_is_refused_before_any_segment_is_sampled(
    checker: CollisionChecker, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampled = []
    is_segment_free = CollisionChecker.is_segment_free

    def record(self: CollisionChecker, q_from: np.ndarray, q_to: np.ndarray) -> bool:
        sampled.append((q_from, q_to))
        return is_segment_free(self, q_from, q_to)

    monkeypatch.setattr(CollisionChecker, "is_segment_free", record)
    # A waypoint far outside the joint limits, as a model that blew up returns it: sampled
    # every 0.01 rad, the way there would be a hundred million configurations.
    far_out = np.array([START, [1e6, 0.0, 0.0], GOAL])
    # A waypoint inside the plate.
    blocked = np.array([START, (START + GOAL) / 2.0, GOAL])

    assert not path_is_valid(far_out, START, GOAL, checker, TOLERANCE)
    assert not path_is_valid(blocked, START, GOAL, checker, TOLERANCE)
    assert sampled == []
    # A path whose waypoints are free is sampled segment by segment, as before.
    assert path_is_valid(OVER_THE_PLATE, START, GOAL, checker, TOLERANCE)
    assert len(sampled) == len(OVER_THE_PLATE) - 1
    # Free waypoints do not make a path valid: the straight motion ends free and is blocked.
    assert not path_is_valid(THROUGH_THE_PLATE, START, GOAL, checker, TOLERANCE)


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


def test_result_of_the_planner_is_accepted_and_measured_by_the_evaluation(
    planned: PlanResult, checker: CollisionChecker, robot: RobotModel
) -> None:
    verdict = judged(planned, checker, robot)

    assert verdict.path_valid and not verdict.over_time_limit and verdict.success
    assert verdict.trajectory_reaches_goal is True
    assert verdict.trajectory_collision_free is True
    assert verdict.trajectory_within_limits is True
    assert verdict.trajectory_valid is True
    # Clearances are those that the checker of the evaluation measures: the path and
    # the motion keep the safety margin, and the motion is not the path.
    samples = checker.path_configurations(planned.path)
    assert verdict.path_min_clearance == min(checker.obstacle_clearance(q) for q in samples)
    assert verdict.path_min_clearance >= COLLISION.safety_margin
    assert verdict.trajectory_min_clearance >= COLLISION.safety_margin
    assert verdict.trajectory_min_clearance != verdict.path_min_clearance
    # The use of the limits at the samples of the evaluation.
    assert 0.9 < verdict.acceleration_usage <= 1.0 + 1e-9
    assert 0.0 < verdict.velocity_usage <= 1.0 + 1e-9


def test_trajectory_is_judged_by_its_ends_by_collisions_and_by_the_limits(
    planned: PlanResult, checker: CollisionChecker, robot: RobotModel, arm3: RobotConfig
) -> None:
    # A query without a trajectory has nothing to judge.
    without = judged(dataclasses.replace(planned, trajectory=None, duration=None), checker, robot)
    assert without.trajectory_valid is None and without.trajectory_reaches_goal is None
    assert without.trajectory_min_clearance is None and without.velocity_usage is None
    assert without.trajectory_free_in_time is None
    assert without.trajectory_min_clearance_in_time is None
    assert without.success
    # Another goal than the one the motion ends at: only that check fails.
    elsewhere = judged(planned, checker, robot, goal=GOAL + 0.01)
    assert elsewhere.trajectory_reaches_goal is False
    assert elsewhere.trajectory_collision_free is True
    assert elsewhere.trajectory_within_limits is True
    assert elsewhere.trajectory_valid is False
    # A checker with a margin of 30 cm refuses the motion, which passes the plate closer.
    wide = CollisionChecker(
        checker._model, robot, dataclasses.replace(COLLISION, safety_margin=0.3)
    )
    crowded = judged(planned, wide, robot)
    assert crowded.trajectory_collision_free is False
    assert (crowded.trajectory_reaches_goal, crowded.trajectory_within_limits) == (True, True)
    assert crowded.trajectory_valid is False
    # A robot with a third of the acceleration limit: the motion is too fast for it.
    slow_config = dataclasses.replace(
        arm3,
        joints=tuple(
            dataclasses.replace(joint, acceleration_max=joint.acceleration_max / 3.0)
            for joint in arm3.joints
        ),
    )
    too_fast = judged(planned, checker, RobotModel.from_model(checker._model, slow_config))
    assert too_fast.trajectory_within_limits is False
    assert too_fast.trajectory_collision_free is True
    assert too_fast.acceleration_usage > 2.5
    assert too_fast.trajectory_valid is False


def test_motion_is_judged_itself_not_the_spline_that_the_planner_reports(
    planned: PlanResult, checker: CollisionChecker, robot: RobotModel
) -> None:
    # A trajectory along the straight line through the plate, handed in with the report
    # of a post-processing whose spline goes over it.
    straight = PathSpline(
        parameters=np.array([0.0, float(np.linalg.norm(GOAL - START))]),
        knots=THROUGH_THE_PLATE,
    )
    through = time_parametrize(straight, robot, POSTPROCESSING.time_parametrization).trajectory
    swapped = dataclasses.replace(planned, trajectory=through, duration=through.duration)

    verdict = judged(swapped, checker, robot)

    assert verdict.trajectory_collision_free is False
    assert verdict.trajectory_min_clearance < 0.0
    assert (verdict.trajectory_reaches_goal, verdict.trajectory_within_limits) == (True, True)
    # A trajectory without any report of a post-processing is judged all the same.
    bare = dataclasses.replace(swapped, postprocessing=None)
    assert judged(bare, checker, robot).trajectory_collision_free is False


def test_motion_is_judged_at_the_samples_of_its_spline_by_the_rule_of_the_recheck(
    planned: PlanResult, checker: CollisionChecker, robot: RobotModel
) -> None:
    trajectory = planned.trajectory
    # The samples that the recheck of the post-processing checks, taken from the spline
    # of the motion, and the samples of the motion in time.
    on_spline = spline_configurations(trajectory.spline, COLLISION.max_joint_step)
    in_time = motion_configurations(trajectory, CHECK_STEP, COLLISION.max_joint_step)
    spline_clearance = min(checker.obstacle_clearance(q) for q in on_spline)
    time_clearance = min(checker.obstacle_clearance(q) for q in in_time)
    assert spline_clearance != time_clearance

    verdict = judged(planned, checker, robot)

    assert verdict.trajectory_min_clearance == spline_clearance
    assert verdict.trajectory_min_clearance_in_time == time_clearance
    assert verdict.trajectory_collision_free is verdict.trajectory_free_in_time is True
    # A margin between the two smallest clearances: the verdict follows the samples of
    # the spline, and the samples in time are reported apart from it.
    between = dataclasses.replace(
        COLLISION, safety_margin=(spline_clearance + time_clearance) / 2.0
    )
    narrow = CollisionChecker(checker._model, robot, between)
    split = judged(planned, narrow, robot)
    assert split.trajectory_collision_free is all(narrow.is_free(q) for q in on_spline)
    assert split.trajectory_free_in_time is all(narrow.is_free(q) for q in in_time)
    assert split.trajectory_collision_free is (spline_clearance > time_clearance)
    assert split.trajectory_free_in_time is (time_clearance > spline_clearance)
    assert split.trajectory_valid is split.trajectory_collision_free


def test_path_that_arrives_after_the_time_limit_is_not_a_success(
    planned: PlanResult, checker: CollisionChecker, robot: RobotModel
) -> None:
    late = judged(planned, checker, robot, time_limit=planned.planning_time / 2.0)
    in_time = judged(planned, checker, robot, time_limit=planned.planning_time)

    assert late.path_valid and late.over_time_limit and not late.success
    assert in_time.success


def test_motion_is_sampled_in_time_as_densely_as_the_checker_checks(
    planned: PlanResult,
) -> None:
    trajectory = planned.trajectory

    samples = motion_configurations(trajectory, CHECK_STEP, COLLISION.max_joint_step)

    assert samples[0] == pytest.approx(START, abs=1e-9)
    assert samples[-1] == pytest.approx(GOAL, abs=1e-6)
    steps = np.abs(np.diff(samples, axis=0)).max(axis=1)
    assert steps.max() <= COLLISION.max_joint_step
    # Samples near the rest at both ends, where the robot hardly moves, are left out.
    in_time = trajectory.position(trajectory.sample_times(CHECK_STEP))
    assert len(samples) < len(in_time) / 2
    assert np.median(steps) > 0.3 * COLLISION.max_joint_step
    # Every sample is a configuration of the motion at a sampled time.
    assert all(np.any(np.all(in_time == sample, axis=1)) for sample in samples[::25])
    # A time step that is too coarse is refined until the samples are close enough.
    coarse = motion_configurations(trajectory, 0.5, COLLISION.max_joint_step)
    assert np.abs(np.diff(coarse, axis=0)).max() <= COLLISION.max_joint_step
    assert len(coarse) > 50


class StubPlanner:
    """A planner that hands in prepared results and notes what it was asked."""

    def __init__(self, results: list[PlanResult | Exception]) -> None:
        self._results = list(results)
        self.asked: list[tuple[list[float], list[float], float, int]] = []

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        scene: Scene,
        time_budget: float,
        *,
        seed: int,
    ) -> PlanResult:
        self.asked.append((q_start.tolist(), q_goal.tolist(), time_budget, seed))
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def benchmark(
    planner: object,
    scenes: list[Scene | None],
    arm3: RobotConfig,
    fixtures_root: Path,
    tmp_path: Path,
    collision: CollisionConfig = COLLISION,
    paths: PathStore | None = None,
) -> list[EvaluationRecord]:
    """Runs the query loop on some scenes and reads the records back from the log."""
    with QueryLog(tmp_path / "queries.jsonl", EvaluationRecord) as log:
        run_benchmark(
            planner,
            list(enumerate(scenes)),
            log,
            evaluation=EVALUATION,
            robot_config=arm3,
            collision=collision,
            root=fixtures_root,
            time_limit=TIME_LIMIT,
            paths=paths,
        )
        return log.read()


def test_query_loop_stores_the_path_of_every_query_once(
    arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    planner = StubPlanner(
        [
            claimed(OVER_THE_PLATE),
            RuntimeError("out of ideas"),
            claimed(None),
            claimed(np.zeros((3, 2))),
        ]
    )
    store = PathStore(dof=3)

    records = benchmark(
        planner, [SCENE, SCENE, None, SCENE, SCENE], arm3, fixtures_root, tmp_path, paths=store
    )
    store.write(tmp_path / "paths.npz")
    stored = read_paths(tmp_path / "paths.npz")

    # The claimed path, the exception, the seed without a scene, the result without a
    # path, and a path of another robot, which fails its query and not the run.
    assert [record.scene_seed for record in records] == sorted(stored) == [0, 1, 2, 3, 4]
    assert np.array_equal(stored[0].path, OVER_THE_PLATE)
    assert all(stored[seed].path is None for seed in (1, 2, 3, 4))
    assert all(stored[seed].trajectory is None for seed in stored)
    assert not records[4].path_valid


def test_query_loop_judges_what_a_planner_claims(
    arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    off_goal = OVER_THE_PLATE.copy()
    off_goal[-1, 0] += 0.01
    planner = StubPlanner(
        [
            claimed(OVER_THE_PLATE),
            claimed(THROUGH_THE_PLATE),
            claimed(off_goal),
            claimed(OVER_THE_PLATE, planning_time=TIME_LIMIT + 0.004),
            RuntimeError("out of ideas"),
            claimed(None),
        ]
    )

    records = benchmark(planner, [SCENE] * 6, arm3, fixtures_root, tmp_path)

    # Every query got the start and the goal of its scene, the time limit and the seed.
    assert planner.asked == [(START.tolist(), GOAL.tolist(), TIME_LIMIT, 3)] * 6
    assert [record.scene_seed for record in records] == [0, 1, 2, 3, 4, 5]
    assert {(record.planner_seed, record.method) for record in records} == {(3, "rrt_connect")}
    honest, collides, misses, late, raised, empty = records
    assert honest.success and honest.path_valid and honest.status == "success"
    # A claim is not a success: the path through the plate and the one that ends beside
    # the goal are refused, and so is a path that has none.
    for record in (collides, misses, empty):
        assert record.status == "success" and not record.path_valid and not record.success
        assert record.path_min_clearance is None
    # A valid path that took longer than the limit.
    assert late.path_valid and late.over_time_limit and not late.success
    # An exception fails its query and does not end the run.
    assert raised.status == ERROR and raised.error == "RuntimeError: out of ideas"
    assert not raised.success and raised.wall_time >= 0.0
    # The times are those the planner reported, by its own steps; the benchmark adds the
    # time of the whole call.
    assert honest.planning_time == 0.01
    assert honest.step_times == (("inference", 0.0075), ("check", 0.0025))
    assert honest.wall_time > 0.0
    # The clearance is the one the evaluation measures, not the 1 m the planner claims.
    assert COLLISION.safety_margin <= honest.path_min_clearance < 0.5

    metrics = summarize_evaluation(records)
    assert metrics["queries"]["successes"] == 1
    assert metrics["queries"]["errors"] == 1
    assert metrics["queries"]["over_time_limit"] == 1
    assert metrics["claimed_but_rejected"] == 3


def test_query_loop_judges_with_the_collision_config_of_the_evaluation(
    arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    # The same path under a safety margin of 30 cm: it passes the plate closer than that.
    wide = dataclasses.replace(COLLISION, safety_margin=0.3)

    (record,) = benchmark(
        StubPlanner([claimed(OVER_THE_PLATE)]), [SCENE], arm3, fixtures_root, tmp_path, wide
    )

    assert not record.path_valid and not record.success


def test_warm_up_queries_are_the_first_that_reach_the_planner(
    arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    planner = StubPlanner([claimed(OVER_THE_PLATE)] * 3)

    records = benchmark(planner, [None, SCENE, SCENE, SCENE], arm3, fixtures_root, tmp_path)

    # The seed without a scene uses up no warm-up query; the config asks for two.
    assert [record.status for record in records] == [NO_SCENE, "success", "success", "success"]
    assert [record.warmup for record in records] == [False, True, True, False]
    assert len(planner.asked) == 3


def test_query_loop_runs_the_planner_of_the_method(
    arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    planner = RRTConnectPlanner(arm3, COLLISION, PLANNER, fixtures_root, POSTPROCESSING)

    (record,) = benchmark(planner, [SCENE], arm3, fixtures_root, tmp_path)

    assert record.status == "success" and record.success
    # The search and shortcut and prune are the planning time; the post-processing and
    # the scene model have times of their own, and all of it lies within the whole call.
    assert [name for name, _ in record.step_times] == ["search", "shortcut_and_prune"]
    assert sum(value for _, value in record.step_times) == pytest.approx(record.planning_time)
    assert record.scene_model_time > 0.0
    assert record.spline_time > 0.0
    parts = record.planning_time + record.scene_model_time + record.spline_time
    assert parts + (record.time_parametrization_time or 0.0) <= record.wall_time
    if record.postprocessing_status == "success":
        assert record.trajectory_valid is True
        assert record.duration > 0.3 and record.time_scale >= 1.0


def test_record_holds_the_outcome_and_the_times_of_a_query(
    planned: PlanResult, checker: CollisionChecker, robot: RobotModel
) -> None:
    verdict = judged(planned, checker, robot)

    record = record_of(
        planned,
        verdict,
        scene_seed=7,
        planner_seed=3,
        method="rrt_connect",
        warmup=False,
        wall_time=1.5,
    )

    assert (record.scene_seed, record.planner_seed, record.method) == (7, 3, "rrt_connect")
    assert record.status == "success" and record.success and not record.warmup
    assert record.error is None and record.wall_time == 1.5
    assert record.planning_time == planned.planning_time
    assert dict(record.step_times) == planned.step_times
    assert record.scene_model_time == planned.scene_model_time
    assert record.spline_time == planned.postprocessing.spline_time > 0.0
    assert record.time_parametrization_time > 0.0
    assert record.waypoints == len(planned.path)
    assert record.path_length == pytest.approx(
        np.linalg.norm(np.diff(planned.path, axis=0), axis=1).sum()
    )
    assert record.path_min_clearance == verdict.path_min_clearance
    assert record.trajectory_min_clearance == verdict.trajectory_min_clearance
    assert record.trajectory_free_in_time is verdict.trajectory_free_in_time is True
    assert record.trajectory_min_clearance_in_time == verdict.trajectory_min_clearance_in_time
    assert record.postprocessing_status == "success"
    assert record.duration == planned.trajectory.duration
    assert record.time_scale == planned.trajectory.time_scale
    assert record.acceleration_usage == verdict.acceleration_usage
    assert (record.trajectory_valid, record.trajectory_within_limits) == (True, True)
    json.dumps(dataclasses.asdict(record), allow_nan=False)


def query(
    scene_seed: int,
    *,
    path_valid: bool = True,
    over_time_limit: bool = False,
    warmup: bool = False,
    planning_time: float = 0.2,
    duration: float | None = 2.0,
    status: str = "success",
    time_scale: float = 1.0,
    postprocessing_status: str | None = "success",
    within_limits: bool = True,
    collision_free: bool = True,
    free_in_time: bool = True,
) -> EvaluationRecord:
    """A hand-made record; every time and clearance differs from scene to scene."""
    has_path = status == "success"
    timed = has_path and duration is not None
    return EvaluationRecord(
        scene_seed=scene_seed,
        planner_seed=0,
        method="rrt_connect",
        warmup=warmup,
        status=status,
        error=None,
        success=path_valid and not over_time_limit and has_path,
        path_valid=path_valid and has_path,
        over_time_limit=over_time_limit,
        planning_time=planning_time,
        step_times=(
            ("search", planning_time / 4.0),
            ("shortcut_and_prune", 3.0 * planning_time / 4.0),
        ),
        scene_model_time=0.001 * (scene_seed + 1),
        wall_time=planning_time + 0.1,
        spline_time=0.01 * (scene_seed + 1) if has_path else None,
        time_parametrization_time=0.002 * (scene_seed + 1) if has_path else None,
        iterations=10,
        waypoints=4 if has_path else None,
        path_length=3.0 if has_path else None,
        path_min_clearance=0.01 + 0.001 * scene_seed if has_path and path_valid else None,
        postprocessing_status=postprocessing_status if has_path else None,
        trajectory_reaches_goal=True if timed else None,
        trajectory_collision_free=collision_free if timed else None,
        trajectory_within_limits=within_limits if timed else None,
        trajectory_valid=(within_limits and collision_free) if timed else None,
        trajectory_min_clearance=0.02 + 0.001 * scene_seed if timed else None,
        trajectory_free_in_time=free_in_time if timed else None,
        trajectory_min_clearance_in_time=0.019 + 0.001 * scene_seed if timed else None,
        duration=duration if has_path else None,
        spline_refits=0 if has_path else None,
        time_scale=time_scale if timed else None,
        velocity_usage=0.9 + 0.01 * scene_seed if timed else None,
        acceleration_usage=0.99 if timed else None,
    )


# Scene 0 is a warm-up query that took long. Scene 3 ran into the time limit. Scene 4
# was claimed by the planner and refused by the evaluation, with a long trajectory.
# Scene 5 has a path without a trajectory. Scene 6 was slowed down and exceeds a limit
# for the evaluation. Scene 7 collides along its motion, also at its samples in time;
# scene 2 keeps the margin at the samples of its spline but not at those in time. Scene
# 8 came in too late. Scene 9 gave no scene, and the planner raised an exception in
# scene 10.
RECORDS = [
    query(0, warmup=True, planning_time=4.0),
    query(1, planning_time=0.1, duration=1.0),
    query(2, planning_time=0.3, duration=3.0, free_in_time=False),
    dataclasses.replace(query(3, status="timeout", planning_time=5.0), clock_cut=True),
    query(4, path_valid=False, planning_time=0.2, duration=50.0),
    query(5, planning_time=0.2, duration=None, postprocessing_status="no_spline"),
    query(6, planning_time=0.4, duration=2.0, time_scale=1.01, within_limits=False),
    query(7, planning_time=0.6, duration=4.0, collision_free=False, free_in_time=False),
    query(8, planning_time=5.2, over_time_limit=True),
    unplanned_record(
        scene_seed=9, planner_seed=0, method="rrt_connect", warmup=False, status=NO_SCENE
    ),
    unplanned_record(
        scene_seed=10,
        planner_seed=0,
        method="rrt_connect",
        warmup=False,
        status=ERROR,
        error="RuntimeError: out of ideas",
        wall_time=0.3,
    ),
]


def test_metrics_follow_the_evaluation_protocol() -> None:
    metrics = summarize_evaluation(reversed(RECORDS))

    # Six of the ten queries with a scene are solved; the warm-up query counts here.
    assert metrics["queries"] == {
        "count": 11,
        "no_scene": 1,
        "by_status": {"error": 1, "success": 8, "timeout": 1},
        "errors": 1,
        "over_time_limit": 1,
        # The query that ran out of time is the one the clock may have cut short.
        "clock_cut": 1,
        "successes": 6,
        "success_rate": 6 / 10,
    }
    assert metrics["claimed_but_rejected"] == 1
    # The timing statistics leave the warm-up query out: scenes 1, 2, 5, 6 and 7 are
    # the solved ones among the other nine.
    assert metrics["timed_queries"] == {"count": 9, "successes": 5}
    assert metrics["planning_time_s"]["mean"] == pytest.approx(
        (0.1 + 0.3 + 5.0 + 0.2 + 0.2 + 0.4 + 0.6 + 5.2 + 0.0) / 9
    )
    assert metrics["planning_time_solved_s"]["mean"] == pytest.approx(0.32)
    assert metrics["planning_time_solved_s"]["median"] == pytest.approx(0.3)
    # A quarter of the planning time is the search, three quarters shortcut and prune.
    steps = metrics["step_time_s"]
    assert list(steps) == ["search", "shortcut_and_prune"]
    assert steps["search"]["mean"] == pytest.approx(0.08)
    assert steps["shortcut_and_prune"]["mean"] == pytest.approx(0.24)
    # The post-processing of the timed solved queries: 0.01 s and 0.002 s times the
    # scene seed plus one, for scenes 1, 2, 5, 6 and 7; the warm-up scene is not in it.
    assert metrics["spline_time_s"]["mean"] == pytest.approx(0.01 * (2 + 3 + 6 + 7 + 8) / 5)
    assert metrics["time_parametrization_time_s"]["median"] == pytest.approx(0.002 * 6)
    assert metrics["postprocessing_time_s"]["mean"] == pytest.approx(0.012 * 26 / 5)
    assert metrics["scene_model_time_s"]["median"] == pytest.approx(0.006)
    assert metrics["wall_time_s"]["mean"] == pytest.approx(0.42)
    # Path metrics over the six solved queries, the warm-up one included.
    assert metrics["path_length_rad"]["mean"] == pytest.approx(3.0)
    assert metrics["waypoints"]["median"] == 4.0
    assert metrics["path_min_clearance_m"]["min"] == pytest.approx(0.01)
    assert metrics["path_min_clearance_m"]["median"] == pytest.approx(0.0135)
    # Five solved queries have a trajectory: durations 2, 1, 3, 2 and 4 s. The long one
    # of the refused query is not among them.
    assert metrics["trajectory_duration_s"]["mean"] == pytest.approx(2.4)
    assert metrics["trajectory_min_clearance_m"]["min"] == pytest.approx(0.02)
    assert metrics["trajectory_min_clearance_in_time_m"]["min"] == pytest.approx(0.019)
    assert metrics["trajectories"] == {
        "count": 5,
        "valid": 3,
        "reach_goal": 5,
        "collision_free": 4,
        "within_limits": 4,
        "not_free_in_time": 2,
        "not_free_in_time_only": 1,
        "by_postprocessing_status": {"no_spline": 1, "success": 5},
        "slowed_down": 1,
        "max_velocity_usage": pytest.approx(0.97),
        "max_acceleration_usage": 0.99,
    }
    json.dumps(metrics, allow_nan=False)


def test_metrics_of_no_query_are_empty() -> None:
    metrics = summarize_evaluation([])

    assert metrics["queries"]["count"] == 0
    assert metrics["queries"]["success_rate"] is None
    assert metrics["planning_time_s"] is None
    assert metrics["step_time_s"] == {}
    assert metrics["postprocessing_time_s"] is None
    assert metrics["trajectories"]["max_acceleration_usage"] is None
    assert metrics["trajectory_min_clearance_in_time_m"] is None
    assert metrics["trajectories"]["not_free_in_time"] == 0
    json.dumps(metrics, allow_nan=False)


def test_unsolved_query_is_recorded_without_path_metrics(
    arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    wall = Obstacle(position=(0.8, 0.0, 0.75), size=(0.01, 1.2, 1.5), yaw=math.pi / 2)
    blocked = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(wall,))
    config = dataclasses.replace(
        PLANNER, rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=40)
    )
    planner = RRTConnectPlanner(arm3, COLLISION, config, fixtures_root, POSTPROCESSING)

    (record,) = benchmark(planner, [blocked], arm3, fixtures_root, tmp_path)

    assert record.status == "iteration_limit" and not record.success and record.warmup
    assert record.waypoints is None and record.path_length is None
    assert record.duration is None and record.postprocessing_status is None
    assert record.spline_time is None and record.path_min_clearance is None
    assert dict(record.step_times)["search"] == pytest.approx(record.planning_time)
    assert dict(record.step_times)["shortcut_and_prune"] == 0.0
    json.dumps(dataclasses.asdict(record), allow_nan=False)


def test_record_carries_what_il_hybrid_reports_of_a_query(
    planned: PlanResult, checker: CollisionChecker, robot: RobotModel
) -> None:
    details = {
        hybrid.STAGE: hybrid.REPAIR_STEP,
        hybrid.REPAIRED_STRETCHES: 2,
        hybrid.REPAIRED_FRACTION: 0.25,
        hybrid.REPAIR_ITERATIONS: 40,
        hybrid.FALLBACK_ITERATIONS: 0,
    }
    reported = dataclasses.replace(planned, details=details)
    arguments = {"scene_seed": 1, "planner_seed": 0, "warmup": False, "wall_time": 1.0}

    record = record_of(reported, judged(reported, checker, robot), method="il_hybrid", **arguments)

    assert (record.stage, record.repaired_stretches, record.repaired_fraction) == (
        "repair",
        2,
        0.25,
    )
    assert (record.repair_iterations, record.fallback_iterations) == (40, 0)
    # Whether the clock may have cut the query short comes from the result of every method.
    assert record.clock_cut is False
    cut = dataclasses.replace(reported, clock_cut=True)
    assert record_of(cut, judged(cut, checker, robot), method="il_hybrid", **arguments).clock_cut
    # The other methods report nothing of the kind.
    plain = record_of(planned, judged(planned, checker, robot), method="rrt_connect", **arguments)
    assert plain.stage is plain.repaired_fraction is plain.repair_iterations is None
    assert (
        unplanned_record(
            scene_seed=1, planner_seed=0, method="il", warmup=False, status=NO_SCENE
        ).clock_cut
        is None
    )
    json.dumps(dataclasses.asdict(record), allow_nan=False)


def test_repairs_and_fallbacks_are_counted_for_a_method_that_reports_its_stages() -> None:
    def staged(scene_seed: int, stage: str, **changes: object) -> EvaluationRecord:
        fraction = {"check": 0.0, "repair": 0.2 * scene_seed, "fallback": 1.0}[stage]
        return dataclasses.replace(
            query(scene_seed, **changes),
            stage=stage,
            repaired_stretches=scene_seed if stage == "repair" else 0,
            repaired_fraction=fraction if changes.get("status", "success") == "success" else None,
        )

    # Two queries with a free candidate, two repaired with one and two stretches, one
    # repair that ran out of time, one fallback that succeeded and one that did not.
    records = [
        staged(0, "check", warmup=True),
        staged(1, "check"),
        staged(2, "repair"),
        staged(3, "repair"),
        staged(4, "repair", status="timeout"),
        staged(5, "fallback"),
        staged(6, "fallback", status="iteration_limit"),
        unplanned_record(
            scene_seed=9, planner_seed=0, method="il_hybrid", warmup=False, status=NO_SCENE
        ),
    ]

    repairs = summarize_evaluation(records)["repairs"]

    assert repairs["queries"] == 7
    assert repairs["by_stage"] == {"check": 2, "repair": 3, "fallback": 2}
    assert (repairs["repair_runs"], repairs["repair_share"]) == (5, pytest.approx(5 / 7))
    assert repairs["repaired"] == 2
    assert (repairs["fallback_runs"], repairs["fallback_share"]) == (2, pytest.approx(2 / 7))
    assert repairs["fallback_successes"] == 1
    # Over the five successes: 0, 0, 0.4, 0.6 and 1.
    assert repairs["repaired_fraction"]["mean"] == pytest.approx(2.0 / 5)
    assert repairs["repaired_fraction_of_repairs"]["mean"] == pytest.approx(0.5)
    assert repairs["repaired_stretches"]["median"] == pytest.approx(2.5)
    # Methods without stages have no such metrics.
    assert summarize_evaluation(RECORDS)["repairs"] is None
    json.dumps(repairs, allow_nan=False)


def test_names_of_what_il_hybrid_reports_are_those_of_the_planner() -> None:
    assert evaluation._STAGE == hybrid.STAGE
    assert evaluation._STAGES == (hybrid.CHECK_STEP, hybrid.REPAIR_STEP, hybrid.FALLBACK_STEP)
    assert (evaluation._REPAIR, evaluation._FALLBACK) == (hybrid.REPAIR_STEP, hybrid.FALLBACK_STEP)
    assert evaluation._REPAIRED_FRACTION == hybrid.REPAIRED_FRACTION
    assert evaluation._REPAIRED_STRETCHES == hybrid.REPAIRED_STRETCHES
    assert evaluation._REPAIR_ITERATIONS == hybrid.REPAIR_ITERATIONS
    assert evaluation._FALLBACK_ITERATIONS == hybrid.FALLBACK_ITERATIONS
