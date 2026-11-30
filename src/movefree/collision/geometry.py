"""Geometric tests that complement MuJoCo's distance queries.

``mj_geomDistance`` is not reliable for one pair of shapes: when the axis of a
capsule passes through a box, as a robot link does when it is skewered through a
thin plate, MuJoCo can report a positive distance and generate no contact. It
is exact whenever the capsule axis stays outside the box. The test below
detects the unreliable case, so the collision checker can treat it as a
penetration.

Units: lengths in meters.
"""

from __future__ import annotations

import numpy as np


def segments_cross_boxes(
    start: np.ndarray, end: np.ndarray, half_extents: np.ndarray
) -> np.ndarray:
    """Tells which segments have at least one point in common with their box.

    Every segment is tested against its own box, given in the frame of that
    box: the box is centered at the origin and aligned with the axes. Touching
    counts as crossing.

    Args:
        start: Start points of the segments in their box frames, shape ``(n, 3)``.
        end: End points of the segments in their box frames, shape ``(n, 3)``.
        half_extents: Half extents of the boxes, shape ``(n, 3)``.

    Returns:
        A boolean array of shape ``(n,)``.
    """
    direction = end - start
    parallel = direction == 0.0
    # Slab method: the range of the segment parameter that lies between the two faces of
    # every axis. A segment parallel to an axis is inside that slab everywhere or nowhere.
    safe_direction = np.where(parallel, 1.0, direction)
    to_lower = (-half_extents - start) / safe_direction
    to_upper = (half_extents - start) / safe_direction
    enters = np.where(parallel, -np.inf, np.minimum(to_lower, to_upper))
    leaves = np.where(parallel, np.inf, np.maximum(to_lower, to_upper))
    beside_slab = parallel & (np.abs(start) > half_extents)

    first = np.maximum(enters.max(axis=1), 0.0)
    last = np.minimum(leaves.min(axis=1), 1.0)
    return (first <= last) & ~beside_slab.any(axis=1)
