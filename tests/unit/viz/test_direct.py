"""Tests of the measurement of the direct motion of a scene, on the analytic test arm.

The tool of the test arm at ``(q1, 0, 0)`` is at ``(cos q1, sin q1, 0.5)``, at the
end of link_3, which reaches 0.6 m from the vertical axis of joint_1 outwards.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from movefree.config import CollisionConfig, RobotConfig
from movefree.scenes import Obstacle, Scene
from movefree.viz import direct_motion

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
START, GOAL = (-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)


def scene_with(box: Obstacle) -> Scene:
    return Scene(q_start=START, q_goal=GOAL, obstacles=(box,))


def test_box_on_the_tool_position_is_found_there_and_in_collision(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    # Half way from start to goal the tool is at (1, 0, 0.5). The box is 0.1 m thick
    # along x, 0.2 m wide along y and 0.4 m high, with its center 2 cm beside the tool
    # and 5 cm above it.
    box = Obstacle(position=(1.0, 0.02, 0.55), size=(0.1, 0.2, 0.4), yaw=0.0)

    direct = direct_motion(arm3, scene_with(box), 0.5, COLLISION, fixtures_root)

    assert direct.path_fraction == 0.5
    assert direct.configuration == pytest.approx([0.0, 0.0, 0.0])
    assert direct.tool_position == pytest.approx([1.0, 0.0, 0.5])
    assert direct.box_offset == pytest.approx([0.0, 0.02, 0.05])
    # From the center of the box the tool lies a fifth of the half width toward -y and
    # a quarter of the half height down.
    assert direct.offset_in_box == pytest.approx([0.0, -0.2, -0.25])
    assert direct.tool_inside_box
    # The last link passes through the box.
    assert direct.box_distance < 0.0
    assert direct.collides
    # The tool path of the whole motion: an arc of radius 1 at the height of the tool,
    # from the start to the goal, sampled as densely as the checker samples it.
    positions = direct.tool_positions
    assert positions[0] == pytest.approx([math.cos(-0.5), math.sin(-0.5), 0.5])
    assert positions[-1] == pytest.approx([math.cos(0.5), math.sin(0.5), 0.5])
    assert np.linalg.norm(positions[:, :2], axis=1) == pytest.approx(np.ones(len(positions)))
    assert len(positions) == 101


def test_offset_is_measured_along_the_axes_of_a_turned_box(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    # Turned by a quarter turn, the thickness of the box lies along the world y-axis and
    # its width along -x. The tool is 2 cm from its center toward -y: a fifth of the
    # half thickness of 0.1 m, on the negative side.
    box = Obstacle(position=(1.0, 0.02, 0.5), size=(0.2, 0.3, 0.4), yaw=math.pi / 2)

    direct = direct_motion(arm3, scene_with(box), 0.5, COLLISION, fixtures_root)

    assert direct.offset_in_box == pytest.approx([-0.2, 0.0, 0.0], abs=1e-12)
    assert direct.tool_inside_box


def test_box_away_from_the_tool_position_is_reported_as_such(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    # The same box 0.4 m further out: the tool is outside it and the arm does not reach it.
    box = Obstacle(position=(1.4, 0.0, 0.5), size=(0.1, 0.2, 0.4), yaw=0.0)

    direct = direct_motion(arm3, scene_with(box), 0.5, COLLISION, fixtures_root)

    assert direct.offset_in_box == pytest.approx([-8.0, 0.0, 0.0])
    assert not direct.tool_inside_box
    assert direct.box_distance > 0.2
    assert not direct.collides


def test_fraction_picks_the_configuration_on_the_motion(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    box = Obstacle(position=(1.0, 0.0, 0.5), size=(0.1, 0.2, 0.4), yaw=0.0)

    direct = direct_motion(arm3, scene_with(box), 0.25, COLLISION, fixtures_root)

    assert direct.configuration == pytest.approx([-0.25, 0.0, 0.0])
    assert direct.tool_position == pytest.approx([math.cos(-0.25), math.sin(-0.25), 0.5])
    assert not direct.tool_inside_box


def test_scene_without_a_box_and_fraction_off_the_motion_are_errors(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    box = Obstacle(position=(1.0, 0.0, 0.5), size=(0.1, 0.2, 0.4), yaw=0.0)

    with pytest.raises(ValueError, match="no obstacle"):
        direct_motion(
            arm3, Scene(q_start=START, q_goal=GOAL, obstacles=()), 0.5, COLLISION, fixtures_root
        )
    with pytest.raises(ValueError, match="path_fraction must lie within"):
        direct_motion(arm3, scene_with(box), 1.2, COLLISION, fixtures_root)


def test_offset_in_a_box_at_any_yaw_is_measured_along_its_own_axes(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    # The tool at (1, 0, 0.5) lies 3 cm along the thickness axis of the box and 6 cm
    # along its width axis from the center, and 8 cm below it; the box is turned by 0.4 rad.
    yaw = 0.4
    thickness_axis = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    width_axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    tool = np.array([1.0, 0.0, 0.5])
    center = tool - 0.03 * thickness_axis - 0.06 * width_axis + np.array([0.0, 0.0, 0.08])
    box = Obstacle(position=tuple(center), size=(0.1, 0.3, 0.4), yaw=yaw)

    direct = direct_motion(arm3, scene_with(box), 0.5, COLLISION, fixtures_root)

    assert direct.box_offset == pytest.approx(center - tool)
    # As fractions of the half extents 0.05, 0.15 and 0.2 m.
    assert direct.offset_in_box == pytest.approx([0.6, 0.4, -0.4])
    assert direct.tool_inside_box
    # Inside the box, but further from its center than a generator with an offset of
    # at most half of each half extent would put it.
    assert not direct.within_center_offset(0.5)
    assert direct.within_center_offset(0.6)
    assert direct.within_center_offset(0.7)
    # Turned by half a turn the box is the same, and both horizontal signs flip.
    flipped = Obstacle(position=tuple(center), size=(0.1, 0.3, 0.4), yaw=yaw - math.pi)
    same_box = direct_motion(arm3, scene_with(flipped), 0.5, COLLISION, fixtures_root)
    assert same_box.offset_in_box == pytest.approx([-0.6, -0.4, -0.4])
    assert same_box.box_distance == direct.box_distance
