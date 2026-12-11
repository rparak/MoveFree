"""Tests of the paths and trajectories that an evaluation run stores, on the test arm."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from movefree.bench import PathStore, StoredPathsError, read_paths
from movefree.bench.evaluation import judge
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
from movefree.optim import Trajectory, limit_usage
from movefree.planning import PlanResult, RRTConnectPlanner, build_planning_scene
from movefree.scenes import Obstacle, Scene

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
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
START, GOAL = np.array([-0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])
SCENE = Scene(q_start=tuple(START), q_goal=tuple(GOAL), obstacles=(PLATE,))


@pytest.fixture(scope="module")
def planned(arm3: RobotConfig, fixtures_root: Path) -> list[PlanResult]:
    """Two results of RRT-Connect in full mode, with timed trajectories along other splines."""
    planner = RRTConnectPlanner(arm3, COLLISION, PLANNER, fixtures_root, POSTPROCESSING)
    results: list[PlanResult] = []
    for seed in range(10):
        result = planner.plan(START, GOAL, SCENE, math.inf, seed=seed)
        if result.trajectory is not None and not any(
            np.array_equal(result.path, other.path) for other in results
        ):
            results.append(result)
        if len(results) == 2:  # noqa: PLR2004
            return results
    raise AssertionError("the fixture got fewer than two different trajectories")


def same_motion(rebuilt: Trajectory, original: Trajectory) -> bool:
    """Whether two trajectories agree bit for bit in everything the evaluation reads."""
    times = original.sample_times(0.00037)
    return (
        rebuilt.time_scale == original.time_scale
        and rebuilt.duration == original.duration
        and np.array_equal(rebuilt.spline.parameters, original.spline.parameters)
        and np.array_equal(rebuilt.spline.knots, original.spline.knots)
        and np.array_equal(rebuilt.knot_times, original.knot_times)
        and np.array_equal(rebuilt.grid_times, original.grid_times)
        and all(
            np.array_equal(getattr(rebuilt, order)(times), getattr(original, order)(times))
            for order in ("position", "velocity", "acceleration")
        )
    )


def test_stored_paths_and_trajectories_come_back_bit_for_bit(
    planned: list[PlanResult], arm3: RobotConfig, fixtures_root: Path, tmp_path: Path
) -> None:
    first, second = planned
    slowed = dataclasses.replace(second, trajectory=second.trajectory.slowed_down(1.5))
    store = PathStore(dof=3)
    store.add(10, first)
    store.add(11, slowed)
    store.add(12, dataclasses.replace(first, trajectory=None, duration=None))
    store.add(13, None)
    file = tmp_path / "paths.npz"

    store.write(file)
    stored = read_paths(file)

    assert sorted(stored) == [10, 11, 12, 13]
    for seed, original in ((10, first), (11, slowed)):
        assert np.array_equal(stored[seed].path, original.path)
        assert same_motion(stored[seed].trajectory, original.trajectory)
    assert np.array_equal(stored[12].path, first.path) and stored[12].trajectory is None
    assert stored[13].path is None and stored[13].trajectory is None
    # The judge finds the same about the stored path and trajectory as about the result,
    # also for the slowed-down trajectory, and so does the use of the limits.
    prepared = build_planning_scene(arm3, COLLISION, (PLATE,), fixtures_root)
    arguments = {"time_limit": 5.0, "goal_tolerance": 1e-9, "trajectory_check_time_step": 0.00037}
    for seed, original in ((10, first), (11, slowed)):
        again = dataclasses.replace(
            original, path=stored[seed].path, trajectory=stored[seed].trajectory
        )
        assert judge(again, START, GOAL, prepared.checker, prepared.robot, **arguments) == (
            judge(original, START, GOAL, prepared.checker, prepared.robot, **arguments)
        )
        assert limit_usage(stored[seed].trajectory, prepared.robot, 0.00037) == limit_usage(
            original.trajectory, prepared.robot, 0.00037
        )


def test_store_keeps_a_malformed_path_as_none_and_refuses_a_second_entry(
    planned: list[PlanResult], tmp_path: Path
) -> None:
    store = PathStore(dof=3)
    store.add(1, planned[0])
    with pytest.raises(StoredPathsError, match="scene 1 is stored twice"):
        store.add(1, None)
    # A path of another robot, which the judge refuses: a failure of its query.
    store.add(2, dataclasses.replace(planned[0], path=np.zeros((3, 2))))
    file = tmp_path / "paths.npz"
    store.write(file)
    assert read_paths(file)[2].path is None
    # A stored run is never overwritten.
    with pytest.raises(FileExistsError):
        PathStore(dof=3).write(file)
    # An empty run stores an empty file.
    empty = tmp_path / "empty.npz"
    PathStore(dof=3).write(empty)
    assert read_paths(empty) == {}


def test_file_that_is_not_one_of_stored_paths_is_refused(
    planned: list[PlanResult], tmp_path: Path
) -> None:
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"not a zip")
    single = tmp_path / "single.npy"
    np.save(single, np.zeros(3))
    for file in (broken, single):
        with pytest.raises(StoredPathsError, match="cannot read|not a file of stored paths"):
            read_paths(file)
    other = tmp_path / "other.npz"
    np.savez(other, values=np.zeros(3))
    with pytest.raises(StoredPathsError, match="not a file of stored paths"):
        read_paths(other)
    # A file cut short, as by a crash while it was written.
    whole = tmp_path / "whole.npz"
    store = PathStore(dof=3)
    store.add(1, planned[0])
    store.write(whole)
    cut = tmp_path / "cut.npz"
    cut.write_bytes(whole.read_bytes()[: len(whole.read_bytes()) // 2])
    with pytest.raises(StoredPathsError, match="cannot read"):
        read_paths(cut)
    # A compact form that builds no spline names its scene.
    with np.load(whole) as data:
        arrays = {name: data[name] for name in data.files}
    arrays["knot_parameters"] = arrays["knot_parameters"][::-1].copy()
    reversed_file = tmp_path / "reversed.npz"
    np.savez(reversed_file, **arrays)
    with pytest.raises(StoredPathsError, match="scene 1"):
        read_paths(reversed_file)
