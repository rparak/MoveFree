"""Tests of the time parametrization and of the limit check, on the analytic test arm.

The limits of the test arm are 2 rad/s and 4 rad/s^2 for every joint
(tests/conftest.py).
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from movefree.config import RobotConfig, TimeParametrizationConfig, from_dict
from movefree.optim import (
    LimitUsage,
    PathSpline,
    Trajectory,
    limit_usage,
    time_parametrize,
)
from movefree.robots import RobotModel
from movefree.scenes import build_scene_model

CONFIG = TimeParametrizationConfig(
    discretization="interpolation",
    gridpoints=400,
    limit_margin=0.02,
    check_time_step=0.001,
    max_slow_downs=5,
)
# Without a reserve and with few gridpoints, as TOPP-RA is used by default.
COARSE = TimeParametrizationConfig(
    discretization="interpolation",
    gridpoints=30,
    limit_margin=0.0,
    check_time_step=0.001,
    max_slow_downs=5,
)
# Many gridpoints, but no reserve below the limits.
NO_MARGIN = TimeParametrizationConfig(
    discretization="interpolation",
    gridpoints=400,
    limit_margin=0.0,
    check_time_step=0.001,
    max_slow_downs=5,
)
# The time step of the independent check in the tests: finer than that of the pipeline,
# and not a multiple of it.
FINE_STEP = 0.00023
PATHS = 40
# What difference quotients at the fine step may show above a limit that is kept: at a
# gridpoint, where the acceleration jumps, a quotient mixes the two sides.
QUOTIENT_TOLERANCE = 2e-3


@pytest.fixture(scope="module")
def robot(arm3: RobotConfig, fixtures_root: Path) -> RobotModel:
    return RobotModel.from_model(build_scene_model(arm3, (), fixtures_root), arm3)


@pytest.fixture(scope="module")
def faster_robot(arm3_data: Callable[[], dict], fixtures_root: Path) -> RobotModel:
    """The test arm with limits that are one and a half times as large."""
    data = copy.deepcopy(arm3_data())
    for joint in data["joints"]:
        joint["velocity_max"] *= 1.5
        joint["acceleration_max"] *= 1.5
    config = from_dict(RobotConfig, data)
    return RobotModel.from_model(build_scene_model(config, (), fixtures_root), config)


def random_spline(seed: int) -> PathSpline:
    """A spline through three to six random configurations well inside the joint limits."""
    rng = np.random.default_rng(seed)
    knots = rng.uniform(-1.5, 1.5, size=(int(rng.integers(3, 7)), 3))
    lengths = np.linalg.norm(np.diff(knots, axis=0), axis=1)
    return PathSpline(parameters=np.concatenate([[0.0], np.cumsum(lengths)]), knots=knots)


def measured_usage(trajectory: Trajectory, robot: RobotModel) -> tuple[float, float]:
    """Largest shares of the velocity and acceleration limits, from positions alone.

    Independent of the check of the module: the trajectory is asked for nothing
    but its configuration over time, and velocities and accelerations are
    difference quotients of it.
    """
    times = np.arange(0.0, trajectory.duration, FINE_STEP)
    positions = trajectory.position(times)
    velocities = (positions[2:] - positions[:-2]) / (2.0 * FINE_STEP)
    accelerations = (positions[2:] - 2.0 * positions[1:-1] + positions[:-2]) / FINE_STEP**2
    return (
        float(np.max(np.abs(velocities) / robot.velocity_max)),
        float(np.max(np.abs(accelerations) / robot.acceleration_max)),
    )


@pytest.mark.parametrize("config", [CONFIG, COARSE, NO_MARGIN], ids=["shipped", "coarse", "full"])
def test_no_timed_trajectory_exceeds_a_limit(
    robot: RobotModel, config: TimeParametrizationConfig
) -> None:
    """The check of the phase table: fails if a timed trajectory exceeds a limit."""
    for seed in range(PATHS):
        spline = random_spline(seed)

        timed = time_parametrize(spline, robot, config)

        assert timed.trajectory is not None
        velocity, acceleration = measured_usage(timed.trajectory, robot)
        assert velocity <= 1.0 + QUOTIENT_TOLERANCE, f"seed {seed}: velocity limit exceeded"
        assert acceleration <= 1.0 + QUOTIENT_TOLERANCE, f"seed {seed}: acceleration limit exceeded"
        # The positions are those of the spline, on a dense grid of it.
        positions = spline(np.linspace(0.0, spline.length, 20001))
        assert np.all(positions >= robot.position_lower)
        assert np.all(positions <= robot.position_upper)
        # The check of the module says the same.
        assert timed.usage.within_limits
        assert limit_usage(timed.trajectory, robot, FINE_STEP).within_limits or (
            limit_usage(timed.trajectory, robot, FINE_STEP).acceleration <= 1.0 + 1e-3
        )


def test_acceleration_of_a_curved_motion_is_the_second_derivative_of_its_position(
    robot: RobotModel,
) -> None:
    trajectory = time_parametrize(random_spline(7), robot, COARSE).trajectory
    # In the middle of grid intervals, where the acceleration is smooth.
    grid = trajectory.grid_times
    times = (grid[5:-5:3] + grid[6:-4:3]) / 2.0
    step = 1e-4

    quotient = (
        trajectory.position(times + step)
        - 2.0 * trajectory.position(times)
        + trajectory.position(times - step)
    ) / step**2

    # The path is curved there: the acceleration is not that along a straight line.
    assert np.abs(trajectory.spline(trajectory.spline.length / 2.0, 2)).max() > 0.05
    assert trajectory.acceleration(times) == pytest.approx(quotient, abs=1e-4)


def test_trajectory_that_is_too_fast_is_found_by_the_check(
    robot: RobotModel, faster_robot: RobotModel
) -> None:
    # Timed for limits that are 1.5 times those of the robot, and checked against the robot.
    for seed in range(5):
        too_fast = time_parametrize(random_spline(seed), faster_robot, CONFIG).trajectory

        usage = limit_usage(too_fast, robot, FINE_STEP)

        assert not usage.within_limits
        assert usage.acceleration > 1.4
        assert usage.positions_within_limits


def test_time_optimal_trajectory_uses_a_limit_fully(robot: RobotModel) -> None:
    for seed in range(5):
        timed = time_parametrize(random_spline(seed), robot, CONFIG)

        # At every moment some joint is at a limit: over the whole motion the largest
        # use is the share that the margin leaves, 98 %, up to what happens between two
        # gridpoints.
        assert 0.97 <= max(timed.usage.velocity, timed.usage.acceleration) <= 1.0 + 1e-9
        assert timed.trajectory.time_scale == 1.0
        assert timed.planned_usage == timed.usage


def test_default_use_of_toppra_exceeds_the_acceleration_limit_and_is_slowed_down(
    robot: RobotModel,
) -> None:
    slowed = 0
    for seed in range(PATHS):
        timed = time_parametrize(random_spline(seed), robot, COARSE)

        # Whatever TOPP-RA planned, what is returned keeps the limits.
        assert timed.trajectory is not None
        assert timed.usage.within_limits
        # A check at a finer step finds at most a tenth of a percent more than the check
        # at 1 ms did, between two of its samples.
        assert limit_usage(timed.trajectory, robot, FINE_STEP).acceleration <= 1.0 + 1e-3
        if timed.planned_usage.acceleration > 1.0 + 1e-9:
            slowed += 1
            assert timed.trajectory.time_scale > 1.0
            # Slowed down by just what the check asks for: the limit is used fully, up
            # to what the samples of the slower trajectory, which lie elsewhere, find.
            assert 0.999 <= max(timed.usage.velocity, timed.usage.acceleration) <= 1.0 + 1e-9
        else:
            assert timed.trajectory.time_scale == 1.0
    # The known issue: between two gridpoints TOPP-RA exceeds the acceleration limit.
    assert slowed > PATHS // 2


def test_trajectory_follows_the_spline_from_rest_to_rest(robot: RobotModel) -> None:
    spline = random_spline(3)

    trajectory = time_parametrize(spline, robot, CONFIG).trajectory

    assert trajectory.duration > 0.5
    assert trajectory.position(0.0) == pytest.approx(spline.knots[0], abs=1e-9)
    assert trajectory.position(trajectory.duration) == pytest.approx(spline.knots[-1], abs=1e-6)
    assert trajectory.velocity(0.0) == pytest.approx(np.zeros(3), abs=1e-6)
    assert trajectory.velocity(trajectory.duration) == pytest.approx(np.zeros(3), abs=1e-3)
    # Every sampled configuration lies on the spline: it is the spline at some parameter.
    times = trajectory.sample_times(0.01)
    assert times[0] == 0.0 and times[-1] == pytest.approx(trajectory.duration)
    assert np.diff(times).max() <= 0.01 + 1e-12
    on_spline = spline(np.linspace(0.0, spline.length, 20001))
    for position in trajectory.position(times):
        assert np.linalg.norm(on_spline - position, axis=1).min() < 1e-3
    # Velocity and acceleration are the derivatives of the position.
    middle, step = trajectory.duration / 2.0, 1e-5
    quotient = (trajectory.position(middle + step) - trajectory.position(middle - step)) / (
        2.0 * step
    )
    assert trajectory.velocity(middle) == pytest.approx(quotient, abs=1e-5)
    assert trajectory.acceleration(np.array([0.1, 0.2])).shape == (2, 3)


def test_slowing_a_trajectory_down_stretches_time(robot: RobotModel) -> None:
    timed = time_parametrize(random_spline(1), robot, CONFIG).trajectory
    slowed = timed.slowed_down(2.0)

    assert slowed.time_scale == 2.0
    assert slowed.duration == pytest.approx(2.0 * timed.duration)
    assert slowed.position(1.0) == pytest.approx(timed.position(0.5))
    assert slowed.velocity(1.0) == pytest.approx(timed.velocity(0.5) / 2.0)
    assert slowed.acceleration(1.0) == pytest.approx(timed.acceleration(0.5) / 4.0)
    usage, slowed_usage = (limit_usage(item, robot, FINE_STEP) for item in (timed, slowed))
    assert slowed_usage.velocity == pytest.approx(usage.velocity / 2.0, rel=1e-3)
    assert slowed_usage.acceleration == pytest.approx(usage.acceleration / 4.0, rel=1e-3)
    assert slowed.slowed_down(1.5).time_scale == 3.0
    with pytest.raises(ValueError, match="factor must be finite and at least 1"):
        timed.slowed_down(0.5)
    with pytest.raises(ValueError, match="time_step must be positive"):
        timed.sample_times(0.0)


def test_limit_margin_keeps_a_reserve_and_costs_time(robot: RobotModel) -> None:
    spline = random_spline(2)
    with_reserve = dataclasses.replace(CONFIG, limit_margin=0.2)

    full = time_parametrize(spline, robot, CONFIG)
    reserved = time_parametrize(spline, robot, with_reserve)

    assert max(reserved.usage.velocity, reserved.usage.acceleration) < 0.82
    assert reserved.trajectory.duration > 1.05 * full.trajectory.duration


def test_trajectory_is_slowed_down_to_the_reserve_of_the_margin(robot: RobotModel) -> None:
    coarse_with_reserve = dataclasses.replace(COARSE, limit_margin=0.02)
    slowed = 0
    for seed in range(PATHS):
        timed = time_parametrize(random_spline(seed), robot, coarse_with_reserve)

        assert timed.trajectory is not None and timed.usage.within_limits
        if timed.trajectory.time_scale > 1.0:
            slowed += 1
            # Not to the limit itself: to the 98 % that TOPP-RA plans for, so that what
            # the trajectory needs between two samples of the check stays below the
            # limit. The check of the slower trajectory, at other samples, finds as much.
            largest = max(timed.usage.velocity, timed.usage.acceleration)
            assert largest == pytest.approx(0.98, abs=1e-4)
    assert slowed > 0


def test_trajectory_that_stays_too_fast_is_given_up(robot: RobotModel) -> None:
    # The check of a slower trajectory can find a little more than was slowed down for;
    # it gets as many rounds as the config allows. Here the first check already finds
    # the excess, and one slow-down mends it; with a tolerance of nothing it would not.
    once = dataclasses.replace(COARSE, max_slow_downs=1)

    results = [time_parametrize(random_spline(seed), robot, once) for seed in range(PATHS)]

    for timed in results:
        # Either within the limits, or not returned at all.
        assert timed.trajectory is None or timed.usage.within_limits
        assert timed.planned_usage is not None


def test_path_that_toppra_cannot_time_gets_no_trajectory(robot: RobotModel) -> None:
    # A path of almost no length: TOPP-RA returns nothing for it.
    start = np.array([0.1, 0.2, 0.3])
    tiny = PathSpline(
        parameters=np.array([0.0, 1e-9]), knots=np.array([start, start + [1e-9, 0.0, 0.0]])
    )

    timed = time_parametrize(tiny, robot, CONFIG)

    assert timed.trajectory is None and timed.usage is None and timed.planned_usage is None


def test_position_limit_is_checked_between_the_samples_of_a_trajectory(
    arm3_data: Callable[[], dict], fixtures_root: Path
) -> None:
    spline = random_spline(9)
    lower, upper = spline.bounds()
    # The extremes are those of the curve, which a dense sampling approaches from inside.
    dense = spline(np.linspace(0.0, spline.length, 200001))
    assert np.all(upper >= dense.max(axis=0)) and np.all(lower <= dense.min(axis=0))
    assert upper == pytest.approx(dense.max(axis=0), abs=1e-8)
    assert lower == pytest.approx(dense.min(axis=0), abs=1e-8)
    # Between two knots, not at one.
    assert upper[0] > spline.knots[:, 0].max() + 1e-3

    def robot_with_upper_limit(value: float) -> RobotModel:
        data = copy.deepcopy(arm3_data())
        data["joints"][0]["position_max"] = value
        data["joints"][0]["start_goal_max"] = min(data["joints"][0]["start_goal_max"], 1.0)
        config = from_dict(RobotConfig, data)
        return RobotModel.from_model(build_scene_model(config, (), fixtures_root), config)

    # A limit that the first joint exceeds by 30 nrad, for a moment that samples in time
    # mostly miss: no trajectory, whatever the samples are.
    just_below = time_parametrize(spline, robot_with_upper_limit(upper[0] - 3e-8), COARSE)
    just_above = time_parametrize(spline, robot_with_upper_limit(upper[0] + 3e-8), COARSE)

    assert just_below.trajectory is None
    assert just_below.planned_usage.positions_within_limits is False
    assert just_above.trajectory is not None and just_above.usage.within_limits


def test_spline_outside_the_position_limits_gets_no_trajectory(robot: RobotModel) -> None:
    # joint_2 may not go beyond 2.5 rad.
    outside = PathSpline(
        parameters=np.array([0.0, 1.0, 2.0]),
        knots=np.array([[0.0, 0.0, 0.0], [0.5, 2.8, 0.0], [1.0, 0.0, 0.0]]),
    )

    timed = time_parametrize(outside, robot, CONFIG)

    assert timed.trajectory is None and timed.usage is None
    assert timed.planned_usage.positions_within_limits is False


def test_collocation_is_accepted_as_a_discretization(robot: RobotModel) -> None:
    collocation = dataclasses.replace(CONFIG, discretization="collocation")

    timed = time_parametrize(random_spline(4), robot, collocation)

    assert timed.trajectory is not None and timed.usage.within_limits


def test_usage_is_the_largest_share_of_a_limit() -> None:
    assert LimitUsage(0.5, 1.0, True).within_limits
    assert not LimitUsage(1.01, 0.5, True).within_limits
    assert not LimitUsage(0.5, 1.0001, True).within_limits
    assert not LimitUsage(0.5, 0.5, False).within_limits


def test_knots_of_the_spline_are_gridpoints_of_the_motion(robot: RobotModel) -> None:
    for seed in range(5):
        spline = random_spline(seed)

        trajectory = time_parametrize(spline, robot, CONFIG).trajectory

        # The motion passes every knot at its knot time, and that time is a gridpoint.
        knot_times = trajectory.knot_times
        assert trajectory.position(knot_times) == pytest.approx(spline.knots, abs=1e-9)
        assert knot_times[0] == 0.0
        assert knot_times[-1] == pytest.approx(trajectory.duration)
        nearest = np.abs(trajectory.grid_times[:, None] - knot_times[None, :]).min(axis=0)
        assert nearest.max() < 1e-9
        # About as many gridpoints as the config asks for: none of them crowds a knot.
        assert 400 <= len(trajectory.grid_times) <= 400 + len(spline.knots)
        assert np.diff(trajectory.grid_times).min() > 1e-6


def test_acceleration_jumps_at_a_gridpoint_and_both_sides_are_checked(
    robot: RobotModel,
) -> None:
    trajectory = time_parametrize(random_spline(5), robot, COARSE).trajectory
    grid = trajectory.grid_times[1:-1]

    after = trajectory.acceleration(grid)
    before = trajectory.acceleration(grid, before=True)

    # With 30 gridpoints the path acceleration changes visibly from one interval to the next.
    assert np.abs(after - before).max() > 0.05
    assert before == pytest.approx(trajectory.acceleration(grid - 1e-9), abs=1e-5)
    assert after == pytest.approx(trajectory.acceleration(grid + 1e-9), abs=1e-5)
    # Away from a gridpoint the two are the same.
    between = (trajectory.grid_times[3] + trajectory.grid_times[4]) / 2.0
    assert trajectory.acceleration(between, before=True).tolist() == (
        trajectory.acceleration(between).tolist()
    )
    # The check takes the larger of the two sides: it is never below either of them.
    usage = limit_usage(trajectory, robot, 0.05)
    largest = max(np.abs(after).max(), np.abs(before).max()) / robot.acceleration_max[0]
    assert usage.acceleration >= largest - 1e-12


def test_motion_is_built_from_path_velocities_at_gridpoints() -> None:
    # One joint moves 2 rad; the path velocity rises to 2 rad/s in the middle and falls
    # back: a constant acceleration of 2 rad/s^2, then -2 rad/s^2, 1 s each.
    spline = PathSpline(parameters=np.array([0.0, 2.0]), knots=np.array([[0.0], [2.0]]))

    trajectory = Trajectory(spline, np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 0.0]))

    assert trajectory.duration == pytest.approx(2.0)
    assert trajectory.grid_times == pytest.approx([0.0, 1.0, 2.0])
    assert trajectory.position(np.array([0.0, 0.5, 1.0, 1.5, 2.0]))[:, 0] == pytest.approx(
        [0.0, 0.25, 1.0, 1.75, 2.0]
    )
    assert trajectory.velocity(np.array([0.5, 1.0, 1.5]))[:, 0] == pytest.approx([1.0, 2.0, 1.0])
    assert trajectory.acceleration(0.5)[0] == pytest.approx(2.0)
    assert trajectory.acceleration(1.5)[0] == pytest.approx(-2.0)
    # At the gridpoint in the middle the acceleration jumps from 2 to -2 rad/s^2.
    assert trajectory.acceleration(1.0, before=True)[0] == pytest.approx(2.0)
    assert trajectory.acceleration(1.0)[0] == pytest.approx(-2.0)


@pytest.mark.parametrize(
    ("gridpoints", "velocities", "message"),
    [
        ([0.0], [0.0], "expected at least two gridpoints"),
        ([0.0, 1.0, 2.0], [0.0, 1.0], "expected one path velocity per gridpoint"),
        ([0.5, 1.0, 2.0], [0.0, 1.0, 0.0], "must start at 0 and increase strictly"),
        ([0.0, 1.0, 1.0, 2.0], [0.0, 1.0, 1.0, 0.0], "must start at 0 and increase strictly"),
        ([0.0, 1.0, 1.5], [0.0, 1.0, 0.0], "must end at the end of the spline"),
        ([0.0, 1.0, 2.0], [0.0, -1.0, 0.0], "must be finite and not negative"),
        ([0.0, 1.0, 2.0], [0.0, np.nan, 0.0], "must be finite and not negative"),
        ([0.0, 1.0, 2.0], [0.0, 0.0, 1.0], "must not both be zero"),
    ],
)
def test_malformed_motion_is_rejected(gridpoints: list, velocities: list, message: str) -> None:
    spline = PathSpline(parameters=np.array([0.0, 2.0]), knots=np.array([[0.0], [2.0]]))

    with pytest.raises(ValueError, match=message):
        Trajectory(spline, np.array(gridpoints), np.array(velocities))
