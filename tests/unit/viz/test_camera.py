"""Tests of fitting a camera to spheres."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from movefree.viz import camera_axes, fit_camera

VIEW = {"azimuth": 2.3, "elevation": -0.4, "field_of_view": 0.8, "aspect": 16 / 9}


def inside(center: np.ndarray, radius: float, lookat: np.ndarray, distance: float) -> float:
    """Smallest signed distance of a sphere to the four planes that bound the picture.

    Positive if the sphere is inside the picture, zero if it touches a border.
    """
    forward, right, up = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    seen = center - (lookat - distance * forward)
    half_vertical = VIEW["field_of_view"] / 2.0
    half_horizontal = math.atan(VIEW["aspect"] * math.tan(half_vertical))
    margins = []
    for axis, half_angle in ((up, half_vertical), (right, half_horizontal)):
        for sign in (1.0, -1.0):
            # Inward normal of the plane through the eye.
            normal = math.sin(half_angle) * forward - sign * math.cos(half_angle) * axis
            margins.append(seen @ normal - radius)
    return min(margins)


def test_axes_are_those_of_a_mujoco_free_camera() -> None:
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom size='0.1'/></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.1, 0.2, 0.3]
    camera.distance = 2.0
    camera.azimuth = math.degrees(VIEW["azimuth"])
    camera.elevation = math.degrees(VIEW["elevation"])
    scene = mujoco.MjvScene(model, 10)
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
    )

    forward, right, up = camera_axes(VIEW["azimuth"], VIEW["elevation"])

    assert np.array(scene.camera[0].forward) == pytest.approx(forward, abs=1e-6)
    assert np.array(scene.camera[0].up) == pytest.approx(up, abs=1e-6)
    assert right == pytest.approx(np.cross(forward, up), abs=1e-12)
    # MuJoCo keeps two eyes for stereo; the camera stands in their middle.
    eye = (np.array(scene.camera[0].pos) + np.array(scene.camera[1].pos)) / 2.0
    assert eye == pytest.approx(np.array([0.1, 0.2, 0.3]) - 2.0 * forward, abs=1e-6)


def test_every_sphere_is_inside_the_picture_and_one_touches_its_border() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        centers = rng.uniform(-1.0, 1.0, size=(30, 3))
        radii = rng.uniform(0.0, 0.3, size=30)

        pose = fit_camera(centers, radii, margin=1.0, **VIEW)

        margins = [
            inside(center, radius, np.array(pose.lookat), pose.distance)
            for center, radius in zip(centers, radii, strict=True)
        ]
        assert min(margins) == pytest.approx(0.0, abs=1e-9)


def test_spheres_reach_as_far_to_one_side_of_the_picture_as_to_the_other() -> None:
    rng = np.random.default_rng(1)
    forward, right, up = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    half_vertical = VIEW["field_of_view"] / 2.0
    for _ in range(20):
        # Spheres at very different depths, so that the middle of the spheres is far
        # from the middle of the picture.
        centers = rng.uniform(-1.0, 1.0, size=(12, 3)) + np.outer(rng.uniform(-2, 2, 12), forward)
        radii = rng.uniform(0.0, 0.2, size=12)

        pose = fit_camera(centers, radii, margin=1.0, **VIEW)

        seen = centers - (np.array(pose.lookat) - pose.distance * forward)
        depth = seen @ forward
        assert np.all(depth > 0.0)
        for axis in (up, right):
            highest = np.max((seen @ axis + radii) / depth)
            lowest = np.min((seen @ axis - radii) / depth)
            # To a hundredth of half the height of the picture, also for these spheres
            # that come as close to the camera as a fifth of its distance.
            assert highest == pytest.approx(-lowest, abs=1e-2 * math.tan(half_vertical))


def test_margin_moves_the_camera_back() -> None:
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.8]])
    radii = np.array([0.2, 0.1])

    tight = fit_camera(centers, radii, margin=1.0, **VIEW)
    loose = fit_camera(centers, radii, margin=1.25, **VIEW)

    assert loose.lookat == tight.lookat
    assert loose.distance == pytest.approx(1.25 * tight.distance)


def test_camera_looks_at_the_middle_of_the_spheres() -> None:
    # One sphere: the camera looks at its center, from where it just fills the height.
    pose = fit_camera(np.array([[0.3, -0.2, 0.5]]), np.array([0.25]), margin=1.0, **VIEW)

    assert pose.lookat == pytest.approx((0.3, -0.2, 0.5))
    assert pose.distance == pytest.approx(0.25 / math.sin(0.4))
    # Two equal spheres side by side in the picture: the middle between them.
    _, right, _ = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    pair = np.array([0.5 * right, -0.5 * right])
    assert fit_camera(pair, np.array([0.1, 0.1]), margin=1.0, **VIEW).lookat == pytest.approx(
        (0.0, 0.0, 0.0), abs=1e-12
    )


def test_wider_picture_lets_the_camera_come_closer_to_a_wide_scene() -> None:
    _, right, _ = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    wide = np.array([1.0 * right, -1.0 * right])
    radii = np.zeros(2)
    view = {name: value for name, value in VIEW.items() if name != "aspect"}

    narrow = fit_camera(wide, radii, aspect=1.0, margin=1.0, **view)
    broad = fit_camera(wide, radii, aspect=2.0, margin=1.0, **view)

    assert narrow.distance == pytest.approx(1.0 / math.tan(0.4))
    assert broad.distance == pytest.approx(0.5 / math.tan(0.4))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"centers": np.zeros((0, 3))}, "expected centers of shape"),
        ({"centers": np.zeros(3)}, "expected centers of shape"),
        ({"radii": np.zeros(3)}, "expected centers of shape"),
        ({"centers": np.full((2, 3), np.nan)}, "must be finite"),
        ({"radii": np.array([0.1, -0.1])}, "not negative"),
        ({"margin": 0.9}, "margin at least 1"),
        ({"field_of_view": 0.0}, "field_of_view must lie within"),
        ({"aspect": 0.0}, "aspect must be positive"),
    ],
)
def test_malformed_input_is_rejected(changes: dict, message: str) -> None:
    arguments = {"centers": np.zeros((2, 3)), "radii": np.zeros(2), "margin": 1.0, **VIEW}

    with pytest.raises(ValueError, match=message):
        fit_camera(**{**arguments, **changes})


def test_content_that_puts_the_camera_at_its_nearest_point_cannot_be_framed() -> None:
    forward, right, _ = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    no_radius = {"margin": 1.1, **VIEW}

    # A camera that just fits these would stand at the nearest of them: one point, two
    # points on one line of sight, and a near point straight in front of a far pair. The
    # depth of that nearest point is zero up to rounding, which comes out a little above
    # zero on one machine and at or below it on another; it counts as zero on all of them.
    for centers in (
        np.array([[0.3, 0.2, 0.5]]),
        np.array([np.zeros(3), forward]),
        np.array([-3.0 * forward, right, -right]),
    ):
        with pytest.raises(ValueError, match="would stand at the nearest of them"):
            fit_camera(centers, np.zeros(len(centers)), **no_radius)


def test_depth_of_rounding_size_counts_as_no_depth() -> None:
    forward, right, _ = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    centers = np.array([-3.0 * forward, right, -right])

    def nearest_depth(beside: float) -> float:
        """Depth of the near point when it lies this far beside the line of sight [m]."""
        moved = centers.copy()
        moved[0] += beside * right
        pose = fit_camera(moved, np.zeros(3), margin=1.0, **VIEW)
        eye = np.array(pose.lookat) - pose.distance * forward
        return float(((moved - eye) @ forward).min())

    # Beside the line of sight the near point has a depth by geometry, the same on every
    # machine, of about its offset: 1e-13 m is far above rounding and far below the
    # tolerance of 1e-9 of the distance of 1.5 m, so it is refused. A check against
    # exactly zero would frame it.
    with pytest.raises(ValueError, match="would stand at the nearest of them"):
        nearest_depth(1e-13)
    # Above the tolerance the scene is framed, also where the depth is still tiny.
    assert 1e-8 < nearest_depth(1e-6) < 1e-5
    assert nearest_depth(0.3) > 1e-3


def test_centring_does_not_walk_the_camera_onto_what_is_near_it() -> None:
    forward, right, up = camera_axes(VIEW["azimuth"], VIEW["elevation"])
    # A small sphere far in front of a wide pair, a little off the line of sight.
    centers = np.array([-3.0 * forward + 0.2 * right + 0.1 * up, right, -right])
    radii = np.array([0.05, 0.05, 0.05])

    pose = fit_camera(centers, radii, margin=1.0, **VIEW)

    assert np.all(np.isfinite(pose.lookat)) and math.isfinite(pose.distance)
    eye = np.array(pose.lookat) - pose.distance * forward
    depths = (centers - eye) @ forward
    # Every sphere is in front of the camera and inside the picture.
    assert depths.min() > 0.05
    assert (
        min(
            inside(center, radius, np.array(pose.lookat), pose.distance)
            for center, radius in zip(centers, radii, strict=True)
        )
        >= -1e-9
    )
