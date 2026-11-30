"""Resamples a path of straight joint-space segments to a fixed number of waypoints.

Units: angles in radians.
"""

from __future__ import annotations

import numpy as np

# A path is an array of shape (n, dof).
_PATH_NDIM = 2


def resample_path(path: np.ndarray, count: int) -> np.ndarray:
    """Adds waypoints on the segments of a path until it has a fixed number of them.

    Every waypoint of the path is kept, and the missing ones are placed on its
    segments, so the result is the same curve as the path: it has the same
    corners and passes the same obstacles in the same way. Each segment gets a
    share of the new waypoints in proportion to its length, equally spaced
    along it, which makes the spacing as even as keeping the corners allows.

    Placing the waypoints at equal distances along the whole path instead
    would cut its corners. For paths that were shortened until they pass
    their obstacle closely, most such paths collide (docs/DECISIONS.md).

    Args:
        path: Waypoints of shape ``(n, dof)`` with ``n >= 1`` [rad], joined by
            straight segments.
        count: Number of waypoints of the result, at least ``n``.

    Returns:
        Waypoints of shape ``(count, dof)`` [rad], the waypoints of the path
        among them in their order. A path without length gives ``count``
        copies of its first waypoint.

    Raises:
        ValueError: If the path has the wrong shape or values that are not
            finite, or it has more waypoints than ``count``.
    """
    waypoints = np.asarray(path, dtype=float)
    if waypoints.ndim != _PATH_NDIM or len(waypoints) < 1:
        raise ValueError(f"expected a path of shape (n, dof), got {waypoints.shape}")
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("the path has values that are not finite")
    if count < len(waypoints):
        raise ValueError(
            f"the path has {len(waypoints)} waypoints, which cannot be kept in {count}"
        )

    lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    total = float(lengths.sum())
    if total == 0.0:
        return np.repeat(waypoints[:1], count, axis=0)
    # New waypoints per segment, in proportion to its length: the whole shares first,
    # then one more for the largest remainders, the earlier segment first among equals.
    shares = (count - len(waypoints)) * lengths / total
    added = np.floor(shares).astype(int)
    by_remainder = np.argsort(-(shares - added), kind="stable")
    added[by_remainder[: count - len(waypoints) - int(added.sum())]] += 1
    pieces = []
    for start, end, new in zip(waypoints[:-1], waypoints[1:], added, strict=True):
        fractions = np.arange(new + 1) / (new + 1)
        pieces.append(start + fractions[:, None] * (end - start))
    pieces.append(waypoints[-1:])
    return np.concatenate(pieces)


def fraction_deviation(path: np.ndarray) -> np.ndarray:
    """Tells how far the waypoints of a path are from being equally spaced along it.

    Args:
        path: Waypoints of shape ``(n, dof)`` with ``n >= 1`` [rad].

    Returns:
        For every waypoint the absolute difference between the fraction of the
        length of the path at which it lies and the fraction at which it would
        lie if the waypoints were equally spaced, ``i / (n - 1)``; shape
        ``(n,)``, zero at both ends. A path without length, or with one
        waypoint, gives zeros.

    Raises:
        ValueError: If the path has the wrong shape or values that are not finite.
    """
    waypoints = np.asarray(path, dtype=float)
    if waypoints.ndim != _PATH_NDIM or len(waypoints) < 1:
        raise ValueError(f"expected a path of shape (n, dof), got {waypoints.shape}")
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("the path has values that are not finite")
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))])
    if along[-1] == 0.0:
        return np.zeros(len(waypoints))
    return np.abs(along / along[-1] - np.linspace(0.0, 1.0, len(waypoints)))
