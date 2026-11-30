"""Tests of the homotopy labels on hand-made tool paths.

The obstacle of most tests is a plate at the origin whose footprint is
x in [-0.05, 0.05], y in [-0.2, 0.2]. Paths run in the +x direction unless
noted, so the left of the motion is +y.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.bench.homotopy import Passage, classify_passage, homotopy_class, tool_path
from movefree.config import RobotConfig
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, build_scene_model

PLATE = Obstacle(position=(0.0, 0.0, 0.25), size=(0.1, 0.4, 0.5), yaw=0.0)


def polyline(*points: tuple[float, float], height: float = 0.3) -> np.ndarray:
    """A tool path through the given horizontal points, sampled every centimeter."""
    pieces = []
    for start, end in zip(points[:-1], points[1:], strict=True):
        count = max(2, math.ceil(math.dist(start, end) / 0.01) + 1)
        pieces.append(np.linspace(start, end, count))
    horizontal = np.concatenate(pieces)
    return np.column_stack([horizontal, np.full(len(horizontal), height)])


def test_path_on_the_left_of_the_motion_passes_left() -> None:
    path = polyline((-0.5, 0.0), (-0.5, 0.4), (0.5, 0.4), (0.5, 0.0))

    assert classify_passage(path, PLATE) is Passage.LEFT


def test_path_on_the_right_of_the_motion_passes_right() -> None:
    path = polyline((-0.5, 0.0), (-0.5, -0.4), (0.5, -0.4), (0.5, 0.0))

    assert classify_passage(path, PLATE) is Passage.RIGHT


def test_reversing_the_motion_swaps_left_and_right() -> None:
    path = polyline((-0.5, 0.0), (-0.5, 0.4), (0.5, 0.4), (0.5, 0.0))

    assert classify_passage(path[::-1], PLATE) is Passage.RIGHT


def test_path_across_the_footprint_passes_over() -> None:
    path = polyline((-0.5, 0.0), (0.5, 0.0), height=0.8)

    assert classify_passage(path, PLATE) is Passage.OVER


def test_over_wins_when_a_path_also_goes_around() -> None:
    # Around on the left first, then back across the plate and around again.
    path = polyline((-0.5, 0.0), (-0.5, 0.4), (0.5, 0.4), (0.5, 0.1), (-0.3, 0.1), (0.5, -0.4))

    assert classify_passage(path, PLATE) is Passage.OVER


def test_thin_footprint_is_found_between_two_samples() -> None:
    # Two samples only, 1 m apart, on either side of a plate that is 2 cm thick.
    thin = Obstacle(position=(0.0, 0.0, 0.25), size=(0.02, 0.4, 0.5), yaw=0.0)
    path = np.array([[-0.5, 0.1, 0.8], [0.5, 0.1, 0.8]])

    assert classify_passage(path, thin) is Passage.OVER


def test_clipping_a_corner_of_the_footprint_counts_as_over() -> None:
    path = polyline((-0.2, 0.3), (0.2, 0.1))

    assert classify_passage(path, PLATE) is Passage.OVER


def test_footprint_follows_the_yaw_of_the_obstacle() -> None:
    # Turned by 90 deg the footprint is x in [-0.2, 0.2], y in [-0.05, 0.05].
    turned = Obstacle(position=PLATE.position, size=PLATE.size, yaw=math.pi / 2)
    beside_the_long_side = polyline((-0.5, 0.1), (0.5, 0.1))

    assert classify_passage(beside_the_long_side, PLATE) is Passage.OVER
    assert classify_passage(beside_the_long_side, turned) is Passage.LEFT


def test_footprint_turns_counter_clockwise_with_a_positive_yaw() -> None:
    # A long thin plate turned by +30 deg: its long axis points along (-0.5, 0.866).
    turned = Obstacle(position=(0.0, 0.0, 0.25), size=(0.02, 1.0, 0.5), yaw=math.pi / 6)
    on_the_plate = 0.4 * np.array([-0.5, math.sqrt(3) / 2])
    mirrored = 0.4 * np.array([0.5, math.sqrt(3) / 2])
    step = np.array([0.05, 0.0])

    across = np.array([[*(on_the_plate - step), 1.0], [*(on_the_plate + step), 1.0]])
    beside = np.array([[*(mirrored - step), 1.0], [*(mirrored + step), 1.0]])

    assert classify_passage(across, turned) is Passage.OVER
    assert classify_passage(beside, turned) is Passage.LEFT


def test_footprint_is_the_one_of_the_box_in_the_scene_model(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    # The corners of the box as MuJoCo places it: short paths that cut every corner 1 cm
    # inside it cross the footprint, and paths 1 cm outside it miss it. Both run from one
    # side of the corner to the other and end outside the footprint.
    obstacle = Obstacle(position=(0.6, -0.3, 0.2), size=(0.06, 0.5, 0.4), yaw=-0.4)
    model = build_scene_model(arm3, (obstacle,), fixtures_root)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    box = model.geom("obstacle_0")
    rotation = data.geom_xmat[box.id].reshape(3, 3)
    center = data.geom_xpos[box.id]

    for sign_x in (-1.0, 1.0):
        for sign_y in (-1.0, 1.0):
            outward = rotation @ np.array([sign_x, sign_y, 0.0]) * 0.01
            corner = center + rotation @ (np.array([sign_x, sign_y, 0.0]) * box.size)
            along = rotation @ np.array([sign_x, -sign_y, 0.0]) * 0.05
            inside = np.array([corner - outward - along, corner - outward + along])
            outside = np.array([corner + outward - along, corner + outward + along])

            # The corners are at the height of the box center; the paths pass 0.5 m higher.
            assert classify_passage(inside + [0.0, 0.0, 0.5], obstacle) is Passage.OVER
            assert classify_passage(outside + [0.0, 0.0, 0.5], obstacle) in (
                Passage.LEFT,
                Passage.RIGHT,
            )


def test_footprint_follows_the_position_of_the_obstacle() -> None:
    moved = Obstacle(position=(0.0, 1.0, 0.25), size=PLATE.size, yaw=0.0)
    path = polyline((-0.5, 0.9), (0.5, 0.9))

    assert classify_passage(path, PLATE) is Passage.LEFT
    assert classify_passage(path, moved) is Passage.OVER


def test_jagged_path_is_labelled_by_its_total_turn() -> None:
    # Starts toward the right, comes back and passes on the left after all.
    path = polyline(
        (-0.5, 0.0), (-0.3, -0.4), (-0.1, -0.3), (-0.4, -0.2), (-0.3, 0.5), (0.3, 0.3), (0.5, 0.0)
    )

    assert classify_passage(path, PLATE) is Passage.LEFT


def test_full_loop_around_the_obstacle_is_not_lost() -> None:
    # Passes on the right and then circles the obstacle once more, counter-clockwise.
    loop = [(0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.0, -0.5), (0.5, 0.0)]
    path = polyline((-0.5, 0.0), (0.0, -0.5), *loop)

    assert classify_passage(path, PLATE) is Passage.RIGHT


def test_obstacle_beside_the_motion_is_labelled_by_the_side_it_stays_on() -> None:
    # The obstacle does not lie between the ends. It stays on the right of a direct
    # motion; a detour around its far side leaves it on the left.
    beside = Obstacle(position=(0.0, -0.5, 0.25), size=(0.1, 0.1, 0.5), yaw=0.0)
    direct = polyline((-0.5, 0.0), (0.5, 0.0))
    detour = polyline((-0.5, 0.0), (-0.5, -1.0), (0.5, -1.0), (0.5, 0.0))

    assert classify_passage(direct, beside) is Passage.LEFT
    assert classify_passage(detour, beside) is Passage.RIGHT


def test_path_that_does_not_turn_around_the_obstacle_is_labelled_right() -> None:
    # Straight away from the obstacle, and out and back: the total turn is exactly zero.
    away = np.array([[1.0, 0.0, 0.3], [2.0, 0.0, 0.3]])
    out_and_back = np.array([[1.0, 0.0, 0.3], [1.0, 1.0, 0.3], [1.0, 0.0, 0.3]])

    assert classify_passage(away, PLATE) is Passage.RIGHT
    assert classify_passage(out_and_back, PLATE) is Passage.RIGHT


def test_class_has_one_label_per_obstacle_in_scene_order() -> None:
    far = Obstacle(position=(0.0, 1.0, 0.25), size=PLATE.size, yaw=0.0)
    path = polyline((-0.5, 0.0), (-0.5, 0.5), (0.5, 0.5), (0.5, 0.0))

    # Left of the plate at the origin, right of the one at y = 1.
    assert homotopy_class(path, (PLATE, far)) == (Passage.LEFT, Passage.RIGHT)
    assert homotopy_class(path, (far, PLATE)) == (Passage.RIGHT, Passage.LEFT)
    assert homotopy_class(path, ()) == ()


# A box that floats: its footprint is that of the plate, between the heights 0.6 and 0.8.
FLOATING = Obstacle(position=(0.0, 0.0, 0.7), size=(0.1, 0.4, 0.2), yaw=0.0)


def test_path_below_a_floating_box_passes_under() -> None:
    path = polyline((-0.5, 0.0), (0.5, 0.0), height=0.3)

    assert classify_passage(path, FLOATING) is Passage.UNDER
    # Above the box the same motion passes over it.
    above = polyline((-0.5, 0.0), (0.5, 0.0), height=0.9)
    assert classify_passage(above, FLOATING) is Passage.OVER


def test_height_is_taken_where_the_path_crosses_the_footprint() -> None:
    # Starts high, far from the box, and dives below it before the footprint.
    points = np.array(
        [[-0.5, 0.0, 1.2], [-0.2, 0.0, 1.2], [-0.1, 0.0, 0.3], [0.5, 0.0, 0.3], [0.6, 0.0, 1.2]]
    )

    assert classify_passage(points, FLOATING) is Passage.UNDER
    assert classify_passage(points[::-1], FLOATING) is Passage.UNDER


def test_first_crossing_decides_between_over_and_under() -> None:
    # Over the box, back beside it, and then under it; and the same the other way round.
    there = polyline((-0.5, 0.0), (0.5, 0.0), height=0.9)
    around = polyline((0.5, 0.0), (0.5, 0.5), (-0.5, 0.5), (-0.5, 0.0), height=0.9)
    back = polyline((-0.5, 0.0), (0.5, 0.0), height=0.3)
    path = np.concatenate([there, around, back])

    assert classify_passage(path, FLOATING) is Passage.OVER
    assert classify_passage(path[::-1], FLOATING) is Passage.UNDER


def test_start_or_goal_over_the_footprint_is_not_a_crossing() -> None:
    # The tool starts above the box and leaves on the left, or arrives below it from the
    # right: the path does not pass over or under the box.
    leaves = polyline((0.0, 0.0), (0.0, 0.4), (0.5, 0.4), (0.5, 0.0), height=0.9)
    arrives = polyline((-0.5, 0.0), (-0.5, -0.4), (0.0, -0.4), (0.0, 0.1), height=0.3)

    assert classify_passage(leaves, FLOATING) is Passage.LEFT
    assert classify_passage(arrives, FLOATING) is Passage.RIGHT
    # With both ends over the footprint the stretch between them decides.
    both = polyline((0.0, 0.1), (0.0, 0.4), (0.5, 0.4), (0.5, -0.4), (0.0, -0.4), (0.0, -0.1))
    assert classify_passage(both, FLOATING) is Passage.LEFT


def test_crossing_after_a_start_over_the_footprint_still_counts() -> None:
    # Starts above the box, goes away, and then passes below it.
    away = polyline((0.0, 0.0), (0.0, 0.5), (-0.5, 0.5), (-0.5, 0.0), height=0.9)
    below = polyline((-0.5, 0.0), (0.5, 0.0), height=0.3)

    assert classify_passage(np.concatenate([away, below]), FLOATING) is Passage.UNDER


def test_path_that_stays_over_the_footprint_passes_nothing() -> None:
    hovering = polyline((0.0, -0.1), (0.0, 0.1), height=0.9)

    assert classify_passage(hovering, FLOATING) is Passage.RIGHT


def test_passing_beside_a_floating_box_is_left_or_right() -> None:
    left = polyline((-0.5, 0.0), (-0.5, 0.4), (0.5, 0.4), (0.5, 0.0), height=0.7)

    assert classify_passage(left, FLOATING) is Passage.LEFT
    assert classify_passage(left[::-1], FLOATING) is Passage.RIGHT


@pytest.mark.parametrize("shape", [(1, 3), (5,), (5, 1), (5, 2), (5, 4), (2, 2, 3)])
def test_malformed_positions_are_rejected(shape: tuple[int, ...]) -> None:
    # The height is needed to tell over from under: positions have three coordinates.
    with pytest.raises(ValueError, match="at least two tool positions"):
        classify_passage(np.zeros(shape), PLATE)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_positions_that_are_not_finite_are_rejected(value: float) -> None:
    for column in range(3):
        path = np.array([[1.0, 0.0, 0.3], [1.0, 0.5, 0.3], [1.0, 1.0, 0.3]])
        path[1, column] = value

        with pytest.raises(ValueError, match="tool positions must be finite"):
            classify_passage(path, PLATE)


def test_tool_path_of_the_test_arm(arm3: RobotConfig, fixtures_root: Path) -> None:
    model = build_scene_model(arm3, (), fixtures_root)
    robot = RobotModel.from_model(model, arm3)
    # Stretched along x; turned by 90 deg about the vertical axis; outer link pitched
    # 90 deg downward (tests/fixtures/arm3/arm3.xml).
    configurations = np.array([[0.0, 0.0, 0.0], [math.pi / 2, 0.0, 0.0], [0.0, 0.0, math.pi / 2]])

    positions = tool_path(model, robot, configurations)

    assert positions == pytest.approx(
        np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.7, 0.0, 0.2]]), abs=1e-12
    )
