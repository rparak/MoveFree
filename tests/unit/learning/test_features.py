"""Tests of the values derived from a scene encoding: the tool and the obstacles seen from it."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from movefree.config import MAX_OBSTACLES, RobotConfig
from movefree.learning import DERIVED_SIZE, FRAME_SOURCES, ToolFrame, summarize_frame_sources
from movefree.scenes import SLOT_SIZE, encoding_size

DOF = 3


def arm3_tool(q: np.ndarray) -> np.ndarray:
    """The tip of the test arm by hand: its links of 0.4, 0.3 and 0.3 m, its shoulder at 0.5 m."""
    yaw, pitch, elbow = q
    reach = 0.4 + 0.3 * math.cos(pitch) + 0.3 * math.cos(pitch + elbow)
    height = 0.5 - 0.3 * math.sin(pitch) - 0.3 * math.sin(pitch + elbow)
    return np.array([reach * math.cos(yaw), reach * math.sin(yaw), height])


def encoding(start: list[float], goal: list[float], boxes: list[tuple]) -> np.ndarray:
    """A scene encoding of the test arm; a box is (position, size, yaw)."""
    values = np.zeros(encoding_size(DOF))
    values[:DOF], values[DOF : 2 * DOF] = start, goal
    for index, (position, size, yaw) in enumerate(boxes):
        slot = 2 * DOF + index * SLOT_SIZE
        values[slot : slot + SLOT_SIZE] = (*position, *size, math.sin(yaw), math.cos(yaw), 1.0)
    return values


@pytest.fixture(scope="module")
def tool_frame(arm3: RobotConfig, fixtures_root: Path) -> ToolFrame:
    return ToolFrame(arm3, fixtures_root, 0.01)


def test_tool_positions_are_those_of_the_end_effector_relative_to_the_base(
    tool_frame: ToolFrame,
) -> None:
    configurations = np.array([[0.0, 0.0, 0.0], [0.7, -0.4, 1.1], [-2.5, 0.9, -1.6]])

    positions = tool_frame.tool_positions(configurations)

    expected = np.array([arm3_tool(q) for q in configurations])
    assert positions == pytest.approx(expected, abs=1e-12)
    assert positions[0] == pytest.approx([1.0, 0.0, 0.5])


def test_box_is_given_in_a_frame_at_the_middle_tool_position(tool_frame: ToolFrame) -> None:
    start, goal = [0.0, 0.0, 0.0], [math.pi / 2, 0.0, 0.0]
    p_a, p_b = arm3_tool(np.array(start)), arm3_tool(np.array(goal))
    p_m = arm3_tool(np.array([math.pi / 4, 0.0, 0.0]))
    # From A at (1, 0) to B at (0, 1): the x axis of the frame points along (-1, 1) / sqrt 2.
    x_axis = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)
    y_axis = np.cross([0.0, 0.0, 1.0], x_axis)
    centre = p_m + 0.3 * x_axis - 0.2 * y_axis + np.array([0.0, 0.0, 0.1])
    box_yaw = 1.0

    derived = tool_frame.derive(encoding(start, goal, [(centre, (0.1, 0.2, 0.3), box_yaw)]))

    values = derived.values
    assert values.shape == (DERIVED_SIZE,)
    assert values[:9] == pytest.approx(np.concatenate([p_a, p_b, p_m]), abs=1e-12)
    first = values[9:14]
    assert first[:3] == pytest.approx([0.3, -0.2, 0.1], abs=1e-12)
    # The yaw relative to the frame, whose yaw is 3 pi / 4.
    relative = box_yaw - 3.0 * math.pi / 4.0
    assert first[3:] == pytest.approx([math.sin(relative), math.cos(relative)], abs=1e-12)
    # The two empty slots are all zeros.
    assert not values[14:].any()
    assert FRAME_SOURCES[int(derived.frame_sources)] == "start_to_goal"


def test_derived_values_turn_with_the_whole_scene(tool_frame: ToolFrame) -> None:
    boxes = [((0.6, 0.3, 0.4), (0.1, 0.2, 0.3), 0.4), ((-0.2, 0.7, 0.2), (0.3, 0.1, 0.2), -1.2)]
    start, goal = [0.2, -0.3, 0.5], [1.4, 0.4, -0.7]
    turn = 0.9
    rotation = np.array(
        [[math.cos(turn), -math.sin(turn), 0.0], [math.sin(turn), math.cos(turn), 0.0], [0, 0, 1]]
    )
    turned = [(rotation @ np.array(position), size, yaw + turn) for position, size, yaw in boxes]

    before = tool_frame.derive(encoding(start, goal, boxes)).values
    after = tool_frame.derive(
        encoding([start[0] + turn, *start[1:]], [goal[0] + turn, *goal[1:]], turned)
    ).values

    # The tool turns with the first joint, the obstacles in the frame stay where they are.
    for point in range(3):
        position = slice(3 * point, 3 * point + 3)
        assert after[position] == pytest.approx(rotation @ before[position], abs=1e-12)
    assert after[9:] == pytest.approx(before[9:], abs=1e-12)


def test_frame_falls_back_when_the_tool_hardly_moves_sideways(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    tool_frame = ToolFrame(arm3, fixtures_root, 0.05)
    box = [((0.5, 0.5, 0.5), (0.1, 0.1, 0.1), 0.0)]
    # Only the elbow moves, symmetrically: the tool goes up and down in the plane of
    # yaw 0.3 and does not move sideways at all.
    sideways = encoding([0.3, 0.0, -0.1], [0.3, 0.0, 0.1], box)
    # Reach 0.4 + 0.6 cos(pitch) = 0: the tool is on the vertical axis of the base, so
    # there is no direction from the base to the tool either.
    over_the_base = math.acos(-2.0 / 3.0)
    upright = encoding([0.0, over_the_base, 0.0], [0.0, over_the_base, 0.0], box)

    derived = tool_frame.derive(np.stack([sideways, upright]))

    assert [FRAME_SOURCES[source] for source in derived.frame_sources] == [
        "base_to_middle",
        "world_x",
    ]
    # Base to middle: the frame looks along the yaw of the arm.
    p_m = derived.values[0, 6:9]
    offset = np.array([0.5, 0.5, 0.5]) - p_m
    along = np.array([math.cos(0.3), math.sin(0.3)])
    assert derived.values[0, 9] == pytest.approx(along @ offset[:2], abs=1e-12)
    # World x: the frame is the world frame, moved to the middle tool position.
    upright_m = derived.values[1, 6:9]
    assert derived.values[1, 9:12] == pytest.approx(np.array([0.5, 0.5, 0.5]) - upright_m)
    assert derived.values[1, 12:14] == pytest.approx([0.0, 1.0])
    seeds = np.array([4, 4, 9])
    assert summarize_frame_sources(tool_frame, np.stack([sideways, sideways, upright]), seeds) == {
        "scenes": 2,
        "start_to_goal": 0,
        "base_to_middle": 1,
        "world_x": 1,
    }


def test_encodings_of_many_paths_are_derived_like_each_alone(tool_frame: ToolFrame) -> None:
    first = encoding([0.1, 0.2, 0.3], [1.0, -0.5, 0.4], [((0.6, 0.1, 0.4), (0.1, 0.1, 0.2), 0.3)])
    second = encoding([-0.8, 0.1, 0.0], [0.5, 0.3, -0.2], [])
    batch = np.stack([[first, second, first], [second, second, first]])

    derived = tool_frame.derive(batch)

    assert derived.values.shape == (2, 3, DERIVED_SIZE)
    assert derived.frame_sources.shape == (2, 3)
    assert np.array_equal(derived.values[0, 0], tool_frame.derive(first).values)
    assert np.array_equal(derived.values[1, 0], tool_frame.derive(second).values)
    assert np.array_equal(derived.values[0, 2], derived.values[1, 2])
    # A scene without obstacles has the tool positions only.
    assert not derived.values[0, 1, 9:].any()
    assert derived.values[0, 1, :9].any()
    assert MAX_OBSTACLES * 5 + 9 == DERIVED_SIZE


def test_derivation_refuses_encodings_of_another_robot_and_a_frame_without_a_minimum(
    arm3: RobotConfig, fixtures_root: Path, tool_frame: ToolFrame
) -> None:
    with pytest.raises(ValueError, match="a robot with 3 joints have 33 values"):
        tool_frame.derive(np.zeros(encoding_size(6)))
    for distance in (0.0, -0.01, float("nan")):
        with pytest.raises(ValueError, match="min_horizontal_distance must be a positive length"):
            ToolFrame(arm3, fixtures_root, distance)


def test_tool_and_frame_are_relative_to_a_base_that_is_not_at_the_origin(
    arm3: RobotConfig, fixtures_root: Path, arm3_offset_root: Path
) -> None:
    at_origin = ToolFrame(arm3, fixtures_root, 0.01)
    moved = ToolFrame(arm3, arm3_offset_root, 0.01)
    scene = encoding([0.3, -0.2, 0.4], [1.2, 0.3, -0.5], [((0.6, 0.2, 0.4), (0.1, 0.2, 0.3), 0.5)])

    # Like the obstacles of an encoding, the tool is given relative to the base.
    assert moved.tool_positions(np.zeros((1, DOF)))[0] == pytest.approx([1.0, 0.0, 0.5])
    assert moved.derive(scene).values == pytest.approx(at_origin.derive(scene).values, abs=1e-12)
