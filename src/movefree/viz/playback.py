"""The frames of a playback: of a timed trajectory, or of a path without one.

A timed trajectory is played as it is: a frame shows the configuration of the
robot at the time of the frame. A path without a timed trajectory is a list
of waypoints joined by straight joint-space segments; it is played back at a
constant speed along them, with the same Euclidean norm of the joint
velocities everywhere. That is not a trajectory the robot could follow, since
the velocity jumps at every waypoint; it only shows the geometry of the path.

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import math

import numpy as np

from movefree.config import PlaybackConfig
from movefree.optim import Trajectory

# A path is an array of shape (n, dof).
_PATH_NDIM = 2
_HALF = 0.5


def constant_speed_frames(
    path: np.ndarray, joint_speed: float, frames_per_second: int
) -> np.ndarray:
    """Samples a path at the frames of a playback with constant joint-space speed.

    Args:
        path: Waypoints of shape ``(n, dof)`` with ``n >= 1`` [rad], joined by
            straight segments.
        joint_speed: Speed along the path, as the Euclidean norm of the joint
            velocities [rad/s].
        frames_per_second: Frames per second of the playback.

    Returns:
        The configuration of every frame, shape ``(frames, dof)`` [rad]. The
        first frame is the first waypoint and the last frame is the last
        waypoint; the frames in between are equally spaced along the path, at
        most ``joint_speed / frames_per_second`` apart.

    Raises:
        ValueError: If the path has the wrong shape or values that are not
            finite, or the speed or the frame rate is not positive.
    """
    waypoints = np.asarray(path, dtype=float)
    if waypoints.ndim != _PATH_NDIM or len(waypoints) < 1:
        raise ValueError(f"expected a path of shape (n, dof), got {waypoints.shape}")
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("the path has values that are not finite")
    if not (math.isfinite(joint_speed) and joint_speed > 0.0):
        raise ValueError(f"joint_speed must be positive and finite, got {joint_speed}")
    if frames_per_second < 1:
        raise ValueError(f"frames_per_second must be at least 1, got {frames_per_second}")

    lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(lengths)])
    total = float(along[-1])
    if total == 0.0:
        return waypoints[:1].copy()
    # The duration is rounded up to whole frames, so the speed is at most the given one.
    steps = math.ceil(total / joint_speed * frames_per_second)
    distances = np.linspace(0.0, total, steps + 1)
    # The segment that holds each distance. Where waypoints repeat, a segment of length
    # zero can be picked; its fraction is zero below, which gives the waypoint itself.
    segments = np.clip(np.searchsorted(along, distances, side="right") - 1, 0, len(lengths) - 1)
    segment_lengths = lengths[segments]
    fractions = np.divide(
        distances - along[segments],
        segment_lengths,
        out=np.zeros_like(distances),
        where=segment_lengths > 0.0,
    )
    frames = waypoints[segments] + fractions[:, None] * (
        waypoints[segments + 1] - waypoints[segments]
    )
    # The ends exactly, free of rounding.
    frames[0], frames[-1] = waypoints[0], waypoints[-1]
    return frames


def trajectory_frames(trajectory: Trajectory, frames_per_second: int) -> np.ndarray:
    """Samples a timed trajectory at the frames of a playback in real time.

    Args:
        trajectory: The timed trajectory.
        frames_per_second: Frames per second of the playback.

    Returns:
        The configuration of every frame, shape ``(frames, dof)`` [rad]: the
        trajectory at the times ``0, 1 / fps, 2 / fps, ...`` up to its
        duration, and, unless the duration is a whole number of frames, at
        its end. The first frame is the start and the last frame the goal of
        its spline, exactly.

    Raises:
        ValueError: If the frame rate is not positive.
    """
    if frames_per_second < 1:
        raise ValueError(f"frames_per_second must be at least 1, got {frames_per_second}")
    duration = trajectory.duration
    times = np.arange(math.floor(duration * frames_per_second) + 1) / frames_per_second
    if times[-1] < duration:
        times = np.append(times, duration)
    frames = trajectory.position(np.minimum(times, duration))
    # The ends exactly, free of rounding.
    frames[0], frames[-1] = trajectory.spline.knots[0], trajectory.spline.knots[-1]
    return frames


def playback_frames(
    path: np.ndarray, playback: PlaybackConfig, trajectory: Trajectory | None = None
) -> np.ndarray:
    """The frames of a playback: the start at rest, the motion, the goal at rest.

    Args:
        path: Waypoints of shape ``(n, dof)`` with ``n >= 1`` [rad]; played
            at a constant speed if there is no trajectory.
        playback: Speed of a path without a trajectory, frame rate and the
            time at rest.
        trajectory: The timed trajectory along the path, or ``None``.

    Returns:
        The configuration of every frame, shape ``(frames, dof)`` [rad]: the
        frames of ``trajectory_frames``, or without a trajectory those of
        ``constant_speed_frames``, with the first and the last one repeated
        for the hold time, rounded to whole frames (half a frame counts as
        one).

    Raises:
        ValueError: If the path has the wrong shape or values that are not finite.
    """
    if trajectory is not None:
        motion = trajectory_frames(trajectory, playback.frames_per_second)
    else:
        motion = constant_speed_frames(path, playback.joint_speed, playback.frames_per_second)
    hold = math.floor(playback.hold_time * playback.frames_per_second + _HALF)
    return np.concatenate(
        [np.repeat(motion[:1], hold, axis=0), motion, np.repeat(motion[-1:], hold, axis=0)]
    )
