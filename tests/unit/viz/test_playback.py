"""Tests of the playback: at constant joint-space speed, and of a timed trajectory."""

from __future__ import annotations

import numpy as np
import pytest

from movefree.config import PlaybackConfig
from movefree.optim import PathSpline, Trajectory
from movefree.viz import constant_speed_frames, playback_frames, trajectory_frames

# Two segments of lengths 1 and 2 with a repeated waypoint between them.
PATH = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 2.0]])


def test_frames_are_equally_spaced_along_the_path() -> None:
    frames = constant_speed_frames(PATH, joint_speed=1.0, frames_per_second=4)

    # 3 rad at 1 rad/s and 4 frames per second: 12 steps of 0.25 rad.
    assert frames.shape == (13, 2)
    assert np.linalg.norm(np.diff(frames, axis=0), axis=1) == pytest.approx(0.25)
    assert frames[0].tolist() == [0.0, 0.0]
    assert frames[4] == pytest.approx([1.0, 0.0])
    assert frames[8] == pytest.approx([1.0, 1.0])
    assert frames[-1].tolist() == [1.0, 2.0]


def test_speed_is_never_above_the_given_one() -> None:
    # 3 rad at 0.7 rad/s and 10 frames per second are 42.86 frames: 43 steps.
    frames = constant_speed_frames(PATH, joint_speed=0.7, frames_per_second=10)

    steps = np.linalg.norm(np.diff(frames, axis=0), axis=1)
    assert len(steps) == 43
    assert steps.max() <= 0.7 / 10 + 1e-12
    assert steps.max() == pytest.approx(3.0 / 43)
    # Only the step across the corner is shorter in a straight line.
    assert np.sum(steps < 3.0 / 43 - 1e-9) == 1


def test_frames_stay_on_the_path() -> None:
    frames = constant_speed_frames(PATH, joint_speed=0.37, frames_per_second=7)

    on_first = (np.abs(frames[:, 1]) < 1e-12) & (frames[:, 0] >= 0.0) & (frames[:, 0] <= 1.0)
    on_second = (np.abs(frames[:, 0] - 1.0) < 1e-12) & (frames[:, 1] >= 0.0)
    assert np.all(on_first | on_second)
    # Never backward.
    assert np.all(np.diff(frames[:, 0] + frames[:, 1]) > 0.0)


def test_path_without_length_is_one_frame() -> None:
    still = np.array([[0.3, -0.2], [0.3, -0.2]])

    assert constant_speed_frames(still, 1.0, 30).tolist() == [[0.3, -0.2]]
    assert constant_speed_frames(still[:1], 1.0, 30).tolist() == [[0.3, -0.2]]


@pytest.mark.parametrize(
    ("path", "speed", "rate", "message"),
    [
        (np.zeros(3), 1.0, 30, "expected a path of shape"),
        (np.zeros((0, 3)), 1.0, 30, "expected a path of shape"),
        (np.array([[0.0, np.nan]]), 1.0, 30, "not finite"),
        (PATH, 0.0, 30, "joint_speed must be positive"),
        (PATH, np.inf, 30, "joint_speed must be positive"),
        (PATH, 1.0, 0, "frames_per_second must be at least 1"),
    ],
)
def test_invalid_input_is_rejected(path: np.ndarray, speed: float, rate: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        constant_speed_frames(path, speed, rate)


def test_playback_holds_the_start_and_the_goal() -> None:
    playback = PlaybackConfig(joint_speed=1.0, frames_per_second=4, hold_time=0.5)

    frames = playback_frames(PATH, playback)

    # Half a second at 4 frames per second: 2 frames at each end, around the 13 of the motion.
    assert len(frames) == 2 + 13 + 2
    assert frames[:3].tolist() == [[0.0, 0.0]] * 3
    assert frames[-3:].tolist() == [[1.0, 2.0]] * 3
    assert frames[3] == pytest.approx([0.25, 0.0])


def test_hold_time_is_rounded_to_whole_frames_half_a_frame_up() -> None:
    # 0.125 s at 4 frames per second is half a frame: one frame at each end.
    half = PlaybackConfig(joint_speed=1.0, frames_per_second=4, hold_time=0.125)
    less = PlaybackConfig(joint_speed=1.0, frames_per_second=4, hold_time=0.12)

    assert len(playback_frames(PATH, half)) == 1 + 13 + 1
    assert len(playback_frames(PATH, less)) == 13


def test_path_of_one_waypoint_is_held_at_rest() -> None:
    playback = PlaybackConfig(joint_speed=1.0, frames_per_second=4, hold_time=0.5)

    assert playback_frames(PATH[:1], playback).tolist() == [[0.0, 0.0]] * 5


def test_playback_without_hold_is_the_motion() -> None:
    playback = PlaybackConfig(joint_speed=1.0, frames_per_second=4, hold_time=0.0)

    assert np.array_equal(playback_frames(PATH, playback), constant_speed_frames(PATH, 1.0, 4))


def timed_motion() -> Trajectory:
    """One joint moves 2 rad in 2 s: 1 s speeding up at 2 rad/s^2, 1 s slowing down."""
    spline = PathSpline(parameters=np.array([0.0, 2.0]), knots=np.array([[0.0], [2.0]]))
    return Trajectory(spline, np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 0.0]))


def test_trajectory_is_sampled_in_real_time() -> None:
    frames = trajectory_frames(timed_motion(), 4)

    # A frame every quarter of a second, from the start at 0 s to the goal at 2 s: the
    # position is t^2 in the first second and mirrored in the second one.
    times = np.arange(9) / 4.0
    expected = np.where(times <= 1.0, times**2, 2.0 - (2.0 - times) ** 2)
    assert frames[:, 0] == pytest.approx(expected)
    # Slow at both ends and fast in the middle, unlike a playback at constant speed.
    steps = np.diff(frames[:, 0])
    assert steps[0] < steps[3] and steps[-1] < steps[4]


def test_last_frame_of_a_trajectory_is_its_goal() -> None:
    # 2 s at 3 frames per second: the frames at multiples of a third of a second end at
    # 5/3 s, and one more shows the goal.
    frames = trajectory_frames(timed_motion(), 3)

    assert len(frames) == 7
    assert frames[0, 0] == 0.0
    assert frames[-1, 0] == pytest.approx(2.0)
    assert frames[-2, 0] < 2.0
    with pytest.raises(ValueError, match="frames_per_second must be at least 1"):
        trajectory_frames(timed_motion(), 0)


def test_playback_plays_a_trajectory_instead_of_the_path_at_constant_speed() -> None:
    playback = PlaybackConfig(joint_speed=1.0, frames_per_second=4, hold_time=0.5)
    path = np.array([[0.0], [2.0]])

    timed = playback_frames(path, playback, timed_motion())
    untimed = playback_frames(path, playback)

    # Half a second at rest at each end, two frames, around the nine frames of the motion.
    assert len(timed) == 2 + 9 + 2
    assert timed[:3, 0].tolist() == [0.0, 0.0, 0.0]
    assert timed[-3:, 0] == pytest.approx([2.0, 2.0, 2.0])
    assert timed[2:11, 0] == pytest.approx(trajectory_frames(timed_motion(), 4)[:, 0])
    # The same path at a constant 1 rad/s: equal steps.
    assert np.diff(untimed[2:-2, 0]) == pytest.approx(np.full(8, 0.25))
    assert not np.allclose(timed[2:11, 0], untimed[2:11, 0])


def test_trajectory_shorter_than_a_frame_is_its_start_and_its_goal() -> None:
    # The same motion a hundred times as fast: 0.02 s, less than a frame at 30 per second.
    spline = PathSpline(parameters=np.array([0.0, 2.0]), knots=np.array([[0.0], [2.0]]))
    quick = Trajectory(spline, np.array([0.0, 1.0, 2.0]), np.array([0.0, 200.0, 0.0]))
    assert quick.duration == pytest.approx(0.02)

    frames = trajectory_frames(quick, 30)

    assert frames.tolist() == [[0.0], [2.0]]


def test_ends_of_a_trajectory_are_its_start_and_its_goal_exactly() -> None:
    # Knots whose values a time parametrization does not hit exactly at its ends.
    spline = PathSpline(
        parameters=np.array([0.0, 0.7, 1.9]),
        knots=np.array([[0.1, -0.3], [0.45, 0.2], [1.3, 0.77]]),
    )
    trajectory = Trajectory(spline, np.array([0.0, 0.7, 1.9]), np.array([0.0, 1.1, 0.0]))

    frames = trajectory_frames(trajectory, 7)

    assert frames[0].tolist() == [0.1, -0.3]
    assert frames[-1].tolist() == [1.3, 0.77]
