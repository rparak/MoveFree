"""Shortcut and prune: removes detours and redundant waypoints from a path.

``prune`` drops every waypoint that the path does not need: from each kept
waypoint it continues to the farthest later waypoint that a collision-free
segment reaches. ``shortcut`` picks two random points on the path and joins
them by a straight joint-space segment if that is collision-free.
``shortcut_and_prune`` is the step of the expert pipeline: prune, shortcut,
prune. Pruning first takes most of the detours of a search result for a few
collision checks, so the random shortcuts are spent on the corners that remain.

All three keep one invariant: every segment of the result has passed the shared
collision checker as exactly that segment, sampled from end to end. A path
that the checker accepts segment by segment therefore stays accepted.

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import math
import time

import numpy as np

from movefree.collision import CollisionChecker
from movefree.config import ShortcutConfig

# A path is an array of waypoints with two ends.
_PATH_NDIM = 2
_PATH_MIN_WAYPOINTS = 2


def path_length(path: np.ndarray) -> float:
    """Length of a path in joint space [rad].

    Args:
        path: Waypoints of shape ``(n, dof)`` [rad].

    Returns:
        The sum of the Euclidean lengths of the segments.
    """
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def shortcut_and_prune(
    checker: CollisionChecker,
    path: np.ndarray,
    config: ShortcutConfig,
    *,
    seed: int,
    time_budget: float,
) -> np.ndarray:
    """Shortens a path: prune, random shortcuts, prune.

    Args:
        checker: Collision checker of the scene.
        path: Waypoints of shape ``(n, dof)`` with ``n >= 2`` [rad], whose
            segments the checker accepts.
        config: Parameters of the shortcut.
        seed: Seed of the random shortcuts.
        time_budget: Wall-clock time for all three steps [s]; ``math.inf``
            means no time limit. When it is used up, the path is returned as
            far as it has been shortened.

    Returns:
        Waypoints of a path with the same ends that is not longer than the
        input. Without a time limit it is a pure function of the seed.

    Raises:
        ValueError: If the path has fewer than two waypoints or a value that
            is not finite, or if the time budget is negative or not a number.
    """
    deadline = _deadline(time_budget)

    def remaining() -> float:
        return max(0.0, deadline - time.perf_counter())

    path = prune(checker, path, time_budget=remaining())
    path = shortcut(checker, path, config, seed=seed, time_budget=remaining())
    return prune(checker, path, time_budget=remaining())


def shortcut(
    checker: CollisionChecker,
    path: np.ndarray,
    config: ShortcutConfig,
    *,
    seed: int,
    time_budget: float,
) -> np.ndarray:
    """Shortens a path by random shortcuts.

    Args:
        checker: Collision checker of the scene.
        path: Waypoints of shape ``(n, dof)`` with ``n >= 2`` [rad], whose
            segments the checker accepts.
        config: Parameters of the shortcut. An iteration whose two points fall
            on the same segment tries nothing.
        seed: Seed of the random choice of the points.
        time_budget: Wall-clock time after which no further shortcut is tried
            [s]; ``math.inf`` means no time limit.

    Returns:
        Waypoints of a path with the same ends that is not longer than the
        input. Without a time limit it is a pure function of the seed.

    Raises:
        ValueError: If the path has fewer than two waypoints or a value that
            is not finite, or if the time budget is negative or not a number.
    """
    path = _without_repeats(_as_path(path))
    deadline = _deadline(time_budget)
    rng = np.random.default_rng(seed)
    for _ in range(config.max_iterations):
        if len(path) == _PATH_MIN_WAYPOINTS or time.perf_counter() >= deadline:
            break  # One straight segment cannot be shortened.
        cumulative = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        )
        first, second = np.sort(rng.uniform(0.0, cumulative[-1], size=2))
        segment_first = _segment_at(cumulative, first)
        segment_second = _segment_at(cumulative, second)
        if segment_first == segment_second:
            continue  # Two points of one straight segment: nothing to gain.
        q_first = _point_at(path, cumulative, segment_first, first)
        q_second = _point_at(path, cumulative, segment_second, second)
        # The new segment, and the two pieces that remain of the segments it starts and
        # ends on: a piece of a checked segment is sampled anew and has to pass by itself.
        if (
            checker.is_segment_free(q_first, q_second)
            and checker.is_segment_free(path[segment_first], q_first)
            and checker.is_segment_free(q_second, path[segment_second + 1])
        ):
            path = _without_repeats(
                np.concatenate(
                    [path[: segment_first + 1], [q_first, q_second], path[segment_second + 1 :]]
                )
            )
    return path


def prune(checker: CollisionChecker, path: np.ndarray, *, time_budget: float) -> np.ndarray:
    """Drops the waypoints that a path does not need.

    From each kept waypoint the path continues to the farthest later waypoint
    that a collision-free straight segment reaches; the next waypoint is
    always reachable, because the path is collision-free.

    Args:
        checker: Collision checker of the scene.
        path: Waypoints of shape ``(n, dof)`` with ``n >= 2`` [rad], whose
            segments the checker accepts.
        time_budget: Wall-clock time after which no further segment is tried
            and the rest of the path is kept as it is [s]; ``math.inf`` means
            no time limit.

    Returns:
        A subset of the waypoints, in order, with the same ends.

    Raises:
        ValueError: If the path has fewer than two waypoints or a value that
            is not finite, or if the time budget is negative or not a number.
    """
    path = _without_repeats(_as_path(path))
    deadline = _deadline(time_budget)
    kept = [0]
    last = len(path) - 1
    while kept[-1] < last:
        current = kept[-1]
        following = current + 1
        for candidate in range(last, current + 1, -1):
            if time.perf_counter() >= deadline:
                break
            if checker.is_segment_free(path[current], path[candidate]):
                following = candidate
                break
        kept.append(following)
    return path[kept]


def _deadline(time_budget: float) -> float:
    """Checks a time budget and returns the time of the clock at which it ends."""
    if math.isnan(time_budget) or time_budget < 0.0:
        raise ValueError(f"time_budget must not be negative, got {time_budget}")
    return time.perf_counter() + time_budget


def _as_path(path: np.ndarray) -> np.ndarray:
    """Checks the shape and the values of a path and returns it as a float array."""
    array = np.asarray(path, dtype=float)
    if array.ndim != _PATH_NDIM or len(array) < _PATH_MIN_WAYPOINTS:
        raise ValueError(
            f"expected a path of shape (n, dof) with n >= {_PATH_MIN_WAYPOINTS}, got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("expected a path of finite values")
    return array


def _segment_at(cumulative: np.ndarray, distance: float) -> int:
    """Index of the segment that holds the point at a distance along the path.

    A point at a waypoint belongs to the segment that starts there; the end of
    the path belongs to the last segment.
    """
    segment = int(np.searchsorted(cumulative, distance, side="right")) - 1
    return min(segment, len(cumulative) - 2)


def _point_at(
    path: np.ndarray, cumulative: np.ndarray, segment: int, distance: float
) -> np.ndarray:
    """Point of a segment at a distance along the path, never beyond the ends of the segment."""
    offset = path[segment + 1] - path[segment]
    length = float(np.linalg.norm(offset))
    if length == 0.0:
        # Shorter than the smallest number whose square is not zero.
        return path[segment].copy()
    fraction = min(max((distance - cumulative[segment]) / length, 0.0), 1.0)
    return path[segment] + fraction * offset


def _without_repeats(path: np.ndarray) -> np.ndarray:
    """Drops waypoints that repeat their predecessor; a path keeps its two ends."""
    keep = np.concatenate([[True], np.any(np.diff(path, axis=0) != 0.0, axis=1)])
    return path[keep] if keep.sum() >= _PATH_MIN_WAYPOINTS else path[[0, -1]]
