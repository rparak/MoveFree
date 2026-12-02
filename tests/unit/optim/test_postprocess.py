"""Tests of the shared post-processing, on the analytic test arm."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    PostProcessingConfig,
    RobotConfig,
    SplineConfig,
    TimeParametrizationConfig,
)
from movefree.optim import PostProcessStatus, limit_usage, postprocess
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, build_scene_model

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
CONFIG = PostProcessingConfig(
    spline=SplineConfig(max_refit_rounds=12, min_waypoint_distance=1e-4),
    time_parametrization=TimeParametrizationConfig(
        discretization="interpolation",
        gridpoints=300,
        limit_margin=0.02,
        check_time_step=0.001,
        max_slow_downs=5,
    ),
)
# A plate in front of link_3, and a path that pitches the outer links over it.
PLATE = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
OVER_THE_PLATE = np.array([[-0.5, 0.0, 0.0], [0.0, -0.6, -0.6], [0.5, 0.0, 0.0]])
# A path just below the upper pitch limit of joint_2 (tests/unit/optim/test_spline.py):
# its spline needs more waypoints to stay within the limit.
AT_THE_LIMIT = np.array([[0.0, 0.0, 0.0], [0.2, -2.49, 0.0], [2.0, -2.44, 0.0], [2.2, 0.0, 0.0]])


def scene_with(
    arm3: RobotConfig, fixtures_root: Path, obstacles: tuple[Obstacle, ...]
) -> tuple[CollisionChecker, RobotModel]:
    model = build_scene_model(arm3, obstacles, fixtures_root)
    robot = RobotModel.from_model(model, arm3)
    return CollisionChecker(model, robot, COLLISION), robot


@pytest.fixture(scope="module")
def scene(arm3: RobotConfig, fixtures_root: Path) -> tuple[CollisionChecker, RobotModel]:
    """The scene with the plate."""
    return scene_with(arm3, fixtures_root, (PLATE,))


@pytest.fixture(scope="module")
def empty_scene(arm3: RobotConfig, fixtures_root: Path) -> tuple[CollisionChecker, RobotModel]:
    """The scene without an obstacle: only the floor and the joint limits are in the way."""
    return scene_with(arm3, fixtures_root, ())


def test_path_becomes_a_collision_free_trajectory_within_the_limits(
    scene: tuple[CollisionChecker, RobotModel],
) -> None:
    checker, robot = scene

    result = postprocess(OVER_THE_PLATE, checker, robot, CONFIG)

    assert result.status is PostProcessStatus.SUCCESS
    trajectory = result.trajectory
    assert result.duration == trajectory.duration > 0.3
    # From the start of the path to its goal, at rest at both ends.
    assert trajectory.position(0.0) == pytest.approx(OVER_THE_PLATE[0], abs=1e-9)
    assert trajectory.position(trajectory.duration) == pytest.approx(OVER_THE_PLATE[-1], abs=1e-6)
    assert trajectory.velocity(0.0) == pytest.approx(np.zeros(3), abs=1e-6)
    # Every configuration of the motion keeps the safety margin, also between the
    # samples of the recheck of the spline.
    positions = trajectory.position(trajectory.sample_times(0.0007))
    assert np.abs(np.diff(positions, axis=0)).max() < COLLISION.max_joint_step
    assert all(checker.is_free(q) for q in positions)
    assert limit_usage(trajectory, robot, 0.00031).within_limits
    assert result.usage.within_limits
    assert result.spline_time > 0.0 and result.time_parametrization_time > 0.0
    assert result.spline_refits == 0


def test_waypoint_that_nearly_repeats_another_does_not_slow_the_trajectory_down(
    empty_scene: tuple[CollisionChecker, RobotModel],
) -> None:
    checker, robot = empty_scene
    start, middle, goal = np.array([[-0.5, 0.0, 0.0], [0.0, 0.5, 0.2], [0.5, 0.0, -0.3]])
    plain = postprocess(np.array([start, middle, goal]), checker, robot, CONFIG)

    for shift in (1e-9, 1e-12, 1e-14):
        doubled = np.array([start, middle, middle + [shift, 0.0, 0.0], goal])

        result = postprocess(doubled, checker, robot, CONFIG)

        assert result.status is PostProcessStatus.SUCCESS
        assert result.trajectory.time_scale == 1.0
        assert result.duration == pytest.approx(plain.duration, rel=1e-6)


def test_path_of_almost_no_length_has_nothing_to_time(
    empty_scene: tuple[CollisionChecker, RobotModel],
) -> None:
    checker, robot = empty_scene
    start = np.array([-0.5, 0.0, 0.0])

    for path in (np.array([start, start]), np.array([start, start + [1e-9, 0.0, 0.0]])):
        result = postprocess(path, checker, robot, CONFIG)

        assert result.status is PostProcessStatus.NO_MOTION
        assert result.spline is None and result.trajectory is None and result.duration is None
        assert result.time_parametrization_time == 0.0 and result.spline_refits == 0
    # A path of the wrong shape is still an error.
    with pytest.raises(ValueError, match="expected a path of shape"):
        postprocess(start, checker, robot, CONFIG)


def test_refits_of_the_spline_are_counted(
    empty_scene: tuple[CollisionChecker, RobotModel],
) -> None:
    checker, robot = empty_scene

    result = postprocess(AT_THE_LIMIT, checker, robot, CONFIG)

    assert result.status is PostProcessStatus.SUCCESS
    assert result.spline_refits >= 1
    assert len(result.spline.knots) > len(AT_THE_LIMIT)
    positions = result.trajectory.position(result.trajectory.sample_times(0.001))
    assert positions[:, 1].min() >= -2.5


def test_path_without_an_accepted_spline_gets_no_trajectory(
    empty_scene: tuple[CollisionChecker, RobotModel],
) -> None:
    checker, robot = empty_scene
    at_once = dataclasses.replace(
        CONFIG, spline=SplineConfig(max_refit_rounds=0, min_waypoint_distance=1e-4)
    )

    result = postprocess(AT_THE_LIMIT, checker, robot, at_once)

    assert result.status is PostProcessStatus.NO_SPLINE
    assert result.spline is None and result.trajectory is None
    assert result.duration is None and result.usage is None
    # The time parametrization did not run.
    assert result.time_parametrization_time == 0.0
    assert result.spline_time > 0.0
