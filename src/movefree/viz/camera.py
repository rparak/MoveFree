"""Fits a camera to the content of a scene.

A camera looks at a point (``lookat``) from a distance, along a direction that
is given by an azimuth and an elevation, as a MuJoCo free camera does. Fitting
keeps the direction and the field of view and chooses the point and the
distance so that a set of spheres lies inside the picture.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Positions of shape (n, 3).
_POSITIONS_NDIM = 2
_SPACE = 3
# Rounds in which the point to look at is moved to the middle of the picture. A round
# is exact as long as the same spheres stay the outermost ones and the distance does
# not change; a few rounds settle both.
_CENTERING_ROUNDS = 8
# Centring stops when the nearest sphere is closer to the camera than this share of
# the distance to the point it looks at.
_MIN_DEPTH_SHARE = 0.05
# A sphere is in front of the camera if its depth is more than this share of that
# distance; a smaller depth is the rounding of a camera that stands at the sphere.
_MIN_NEAREST_SHARE = 1e-9


@dataclass(frozen=True)
class CameraPose:
    """Where a camera stands.

    Attributes:
        lookat: Point in the world frame that the camera looks at [m].
        distance: Distance of the camera from that point [m].
    """

    lookat: tuple[float, float, float]
    distance: float


def camera_axes(azimuth: float, elevation: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The axes of a camera with a direction of view, in the world frame.

    Args:
        azimuth: Direction of view around the vertical axis; at 0 the camera
            looks along the world x-axis [rad].
        elevation: Angle of the direction of view above the horizontal plane [rad].

    Returns:
        Unit vectors: forward (the direction of view), right and up in the picture.
    """
    forward = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    right = np.array([math.sin(azimuth), -math.cos(azimuth), 0.0])
    return forward, right, np.cross(right, forward)


def fit_camera(
    centers: np.ndarray,
    radii: np.ndarray,
    *,
    azimuth: float,
    elevation: float,
    field_of_view: float,
    aspect: float,
    margin: float,
) -> CameraPose:
    """Places a camera so that a set of spheres lies inside its picture.

    The camera looks at the point that puts the spheres in the middle of the
    picture, so that they reach as far to the left as to the right and as far
    up as down, from the smallest distance at which every sphere is inside
    the picture, times the margin.

    Args:
        centers: Centers of the spheres in the world frame, shape ``(n, 3)``
            with ``n >= 1`` [m].
        radii: Radii of the spheres, shape ``(n,)`` [m].
        azimuth: Direction of view around the vertical axis [rad].
        elevation: Angle of the direction of view above the horizontal plane [rad].
        field_of_view: Vertical field of view [rad].
        aspect: Width of the picture divided by its height.
        margin: Factor on the distance that just fits the spheres; at least 1.

    Returns:
        The point to look at and the distance.

    Raises:
        ValueError: If the spheres have the wrong shape, are not finite or
            have a negative radius, or a parameter is out of range; or if the
            camera that just fits the spheres would stand at the nearest of
            them: a single point, points on one line of sight, or a point
            without a radius on the line of sight in front of the others. Its
            depth is then zero up to rounding, which counts as zero.
    """
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if (
        centers.ndim != _POSITIONS_NDIM
        or centers.shape[1] != _SPACE
        or len(centers) < 1
        or radii.shape != (len(centers),)
    ):
        raise ValueError(
            f"expected centers of shape (n, 3) and radii of shape (n,), got {centers.shape} "
            f"and {radii.shape}"
        )
    if not (np.all(np.isfinite(centers)) and np.all(np.isfinite(radii)) and np.all(radii >= 0.0)):
        raise ValueError("centers must be finite and radii must be finite and not negative")
    if not (0.0 < field_of_view < math.pi and aspect > 0.0 and margin >= 1.0):
        raise ValueError(
            "field_of_view must lie within (0, pi), aspect must be positive and margin at "
            f"least 1, got {field_of_view}, {aspect} and {margin}"
        )
    forward, right, up = camera_axes(azimuth, elevation)
    axes = np.stack([right, up, forward])
    along = centers @ axes.T
    # Start at the middle of the spheres along each axis of the camera.
    middle = (np.min(along - radii[:, None], axis=0) + np.max(along + radii[:, None], axis=0)) / 2.0
    half_vertical = field_of_view / 2.0
    half_angles = (math.atan(aspect * math.tan(half_vertical)), half_vertical)

    def fitting_distance(offset: np.ndarray) -> float:
        # A sphere is inside the picture if it stays on the inner side of the four planes
        # that bound the view. For the planes above and below, at half the field of view
        # from the direction of view: |up| * cos + radius <= (distance + forward) * sin.
        needed = 0.0
        for axis, half_angle in enumerate(half_angles):
            distances = (np.abs(offset[:, axis]) * math.cos(half_angle) + radii) / math.sin(
                half_angle
            ) - offset[:, 2]
            needed = max(needed, float(distances.max()))
        return needed

    distance = fitting_distance(along - middle)
    # What is near the camera looks larger than what is far, so the middle of the spheres
    # is not the middle of the picture. The point to look at is moved across the view
    # until the spheres reach as far to one side of the picture as to the other.
    for _ in range(_CENTERING_ROUNDS):
        offset = along - middle
        depth = distance + offset[:, 2]
        # The step divides by the depths. Where the camera has come close to the nearest
        # sphere, another round would only walk it onto that sphere.
        if depth.min() <= _MIN_DEPTH_SHARE * distance:
            break
        for axis in range(len(half_angles)):
            # The spheres that reach furthest to either side, as tangents of the angle
            # from the direction of view. Moving the point by a length moves the reach of
            # a sphere by that length over its depth.
            upper = (offset[:, axis] + radii) / depth
            lower = (offset[:, axis] - radii) / depth
            furthest, nearest = int(np.argmax(upper)), int(np.argmin(lower))
            middle[axis] += (upper[furthest] + lower[nearest]) / (
                1.0 / depth[furthest] + 1.0 / depth[nearest]
            )
        distance = fitting_distance(along - middle)
    lookat = middle @ axes
    nearest = distance + float(np.min(along[:, 2] - middle[2]))
    # A camera that stands at the nearest sphere has a depth of zero there up to rounding,
    # which comes out a little above or below zero from one machine to the next.
    in_front = nearest > _MIN_NEAREST_SHARE * distance
    if not (np.all(np.isfinite(lookat)) and math.isfinite(distance) and in_front):
        raise ValueError(
            "the spheres cannot be framed: the camera that just fits them would stand at "
            "the nearest of them"
        )
    return CameraPose(lookat=tuple(float(value) for value in lookat), distance=margin * distance)
