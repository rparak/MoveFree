"""Tests of the four-panel images of "How it works", on the analytic test arm.

Nothing here draws a scene; the rendering of the panels is tested in
tests/integration/test_how_it_works.py.
"""

from __future__ import annotations

import dataclasses
import io
import math
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from movefree.config import (
    FourPanelLook,
    HowItWorksConfig,
    RobotConfig,
    SceneRuleLevel,
    load_config,
)
from movefree.robots import RobotModel
from movefree.scenes import Obstacle, Scene, build_scene_model
from movefree.viz.how_it_works import (
    JPEG,
    PNG,
    FourPanelPaths,
    StartFacts,
    compose,
    encode_image,
    inside_box,
    inside_stretches,
    meets_level,
    side_azimuth,
    start_facts,
    tool_pose,
)

# A plate across the y-axis of the world: its thickness lies along y.
BOX = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
SCENE = Scene(q_start=(-0.5, 0.0, 0.0), q_goal=(0.5, 0.2, 0.0), obstacles=(BOX,))
# Small panels, so that the tests compose quickly.
PANEL_WIDTH, PANEL_HEIGHT = 40, 30


@pytest.fixture(scope="module")
def look(repo_root: Path) -> FourPanelLook:
    config = load_config(repo_root / "configs" / "viz" / "how_it_works.yaml", HowItWorksConfig)
    return dataclasses.replace(
        config.look,
        panel_width=PANEL_WIDTH,
        panel_height=PANEL_HEIGHT,
        label_size=3.0,
        caption_size=3.0,
    )


@pytest.fixture(scope="module")
def arm(arm3: RobotConfig, fixtures_root: Path) -> tuple:
    model = build_scene_model(arm3, [], fixtures_root)
    return model, RobotModel.from_model(model, arm3)


def test_tool_pose_is_the_tip_of_the_arm_and_the_angle_of_its_axis_from_down(arm: tuple) -> None:
    model, robot = arm
    pitch_2, pitch_3 = 0.3, 0.4
    position, angle = tool_pose(model, robot, np.array([0.0, pitch_2, pitch_3]))

    # A positive pitch turns a link downward.
    tip = (
        0.4 + 0.3 * math.cos(pitch_2) + 0.3 * math.cos(pitch_2 + pitch_3),
        0.0,
        0.5 - 0.3 * math.sin(pitch_2) - 0.3 * math.sin(pitch_2 + pitch_3),
    )
    assert position == pytest.approx(tip)
    # The tool axis is the z-axis of the site: up at the zero configuration, turned
    # toward the floor by the two pitches.
    assert angle == pytest.approx(math.pi - (pitch_2 + pitch_3))
    _, straight = tool_pose(model, robot, np.zeros(3))
    assert straight == pytest.approx(math.pi)


def test_facts_of_a_scene_are_those_of_its_start_its_goal_and_its_box(arm: tuple) -> None:
    model, robot = arm
    facts = start_facts(model, robot, SCENE)

    assert facts.height == pytest.approx(0.5)
    assert facts.tool_angle == pytest.approx(math.pi)
    # The tip at the start lies at negative y, at the goal at positive y: on both
    # sides of the plate.
    assert facts.opposite_sides
    assert facts.box_bottom == pytest.approx(0.4)
    same_side = dataclasses.replace(SCENE, q_goal=(-0.2, 0.2, 0.0))
    assert not start_facts(model, robot, same_side).opposite_sides
    with pytest.raises(ValueError, match="one box"):
        start_facts(model, robot, dataclasses.replace(SCENE, obstacles=(BOX, BOX)))


FACTS = StartFacts(height=0.25, tool_angle=0.9, opposite_sides=True, box_bottom=0.1)
ANY = SceneRuleLevel(
    start_height_max=None,
    start_tool_angle_max=None,
    opposite_sides=False,
    box_bottom=None,
    chosen_passage=None,
)


@pytest.mark.parametrize(
    ("condition", "meets"),
    [
        ({}, True),
        ({"start_height_max": 0.3}, True),
        ({"start_height_max": 0.2}, False),
        ({"start_tool_angle_max": 1.0}, True),
        ({"start_tool_angle_max": 0.8}, False),
        ({"box_bottom": (0.05, 0.15)}, True),
        ({"box_bottom": (0.15, 0.3)}, False),
        # The passage is asked of the chosen path apart, not here.
        ({"chosen_passage": "under"}, True),
    ],
)
def test_level_asks_only_the_conditions_it_names(condition: dict, meets: bool) -> None:
    assert meets_level(FACTS, dataclasses.replace(ANY, **condition)) is meets


def test_level_that_asks_for_opposite_sides_refuses_a_scene_with_both_on_one_side() -> None:
    level = dataclasses.replace(ANY, opposite_sides=True)
    assert meets_level(FACTS, level)
    assert not meets_level(dataclasses.replace(FACTS, opposite_sides=False), level)
    # A level that does not ask takes both.
    assert meets_level(dataclasses.replace(FACTS, opposite_sides=False), ANY)


def test_points_inside_a_turned_box_are_found_in_its_own_frame() -> None:
    points = np.array(
        [
            [0.8, 0.0, 0.5],  # the center
            [0.8, 0.004, 0.5],  # within the half thickness of 0.005, along y
            [0.8, 0.006, 0.5],  # just beyond it
            [0.89, 0.0, 0.5],  # within the half width of 0.1, along x
            [0.8, 0.0, 0.6],  # on the top face
            [0.8, 0.0, 0.61],  # above it
        ]
    )
    assert inside_box(points, BOX).tolist() == [True, True, False, True, True, False]


def test_box_turned_by_an_angle_that_is_not_a_right_one_has_its_own_axes(arm: tuple) -> None:
    # Turned by 30 degrees: its thickness axis points at 30 degrees, its width axis at
    # 120 degrees.
    yaw = math.pi / 6
    box = Obstacle(position=(1.0, 0.0, 0.5), size=(0.02, 0.4, 0.4), yaw=yaw)
    along_width = np.array([[1.0 - 0.15 * math.sin(yaw), 0.15 * math.cos(yaw), 0.5]])
    # The same distance along the width of a box turned the other way.
    mirrored = np.array([[1.0 + 0.15 * math.sin(yaw), 0.15 * math.cos(yaw), 0.5]])
    assert inside_box(along_width, box).tolist() == [True]
    assert inside_box(mirrored, box).tolist() == [False]
    # Start and goal on the two sides of its thickness, though both at positive y.
    model, robot = arm
    scene = Scene(q_start=(0.15, 0.0, 0.0), q_goal=(0.35, 0.0, 0.0), obstacles=(box,))
    start, _ = tool_pose(model, robot, np.array(scene.q_start))
    goal, _ = tool_pose(model, robot, np.array(scene.q_goal))
    thickness = np.array([math.cos(yaw), math.sin(yaw)])
    sides = np.sign([(point[:2] - np.array([1.0, 0.0])) @ thickness for point in (start, goal)])
    assert start_facts(model, robot, scene).opposite_sides is bool(sides[0] != sides[1])


def test_stretches_inside_the_box_are_runs_with_a_point_where_each_enters_and_leaves() -> None:
    positions = np.arange(27, dtype=float).reshape(9, 3)
    inside = np.array([False, True, True, False, True, False, True, True, True])

    lines, ends = inside_stretches(positions, inside)

    # A run of one position is a point, not a line, but it still enters and leaves.
    assert [line.tolist() for line in lines] == [
        positions[[1, 2]].tolist(),
        positions[[6, 7, 8]].tolist(),
    ]
    assert ends.tolist() == positions[[1, 2, 4, 4, 6, 8]].tolist()


def test_path_outside_the_box_has_no_stretch_and_no_point() -> None:
    lines, ends = inside_stretches(np.zeros((4, 3)), np.zeros(4, dtype=bool))
    assert lines == []
    assert ends.shape == (0, 3)


@pytest.mark.parametrize(
    ("box_position", "azimuth"),
    [
        # The motion runs along +y; the view across it faces the base at the origin.
        ((1.5, 0.5, 0.5), math.pi),
        ((-1.5, 0.5, 0.5), 0.0),
    ],
)
def test_side_view_looks_across_the_motion_toward_the_base(
    box_position: tuple, azimuth: float
) -> None:
    box = dataclasses.replace(BOX, position=box_position)
    found = side_azimuth(np.array([1.0, 0.0, 0.3]), np.array([1.0, 1.0, 0.3]), box)

    assert -math.pi <= found <= math.pi
    assert math.cos(found) == pytest.approx(math.cos(azimuth), abs=1e-12)
    assert math.sin(found) == pytest.approx(math.sin(azimuth), abs=1e-12)


def test_paths_of_the_panels_must_fit_together() -> None:
    line = np.zeros((5, 3))
    paths = FourPanelPaths(line, np.zeros(5, dtype=bool), (line, line), 1)
    assert paths.chosen == 1
    with pytest.raises(ValueError, match="inside flag"):
        FourPanelPaths(line, np.zeros(4, dtype=bool), (line,), 0)
    with pytest.raises(ValueError, match="chosen"):
        FourPanelPaths(line, np.zeros(5, dtype=bool), (line, line), 2)


def panels() -> list[np.ndarray]:
    """Four panels, each of its own grey."""
    return [
        np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), 40 * (index + 1), np.uint8) for index in range(4)
    ]


def test_four_panels_are_composed_two_by_two_with_their_labels_and_captions(
    look: FourPanelLook,
) -> None:
    figure = compose(panels(), look)

    assert figure.get_size_inches() * figure.dpi == pytest.approx(
        [2 * PANEL_WIDTH, 2 * PANEL_HEIGHT]
    )
    # No title bar: the panels fill the image, in reading order.
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[..., :3]
    for index in range(4):
        row, column = divmod(index, 2)
        # The middle of a panel, away from its text.
        middle = pixels[row * PANEL_HEIGHT + PANEL_HEIGHT // 2, column * PANEL_WIDTH + 20]
        assert middle.tolist() == [40 * (index + 1)] * 3
    texts = [[text.get_text() for text in axes.texts] for axes in figure.axes]
    # The first panel has no method; every panel has its caption.
    assert texts == [
        [look.captions[0]],
        *(
            [label, caption]
            for label, caption in zip(look.labels[1:], look.captions[1:], strict=True)
        ),
    ]


def test_panels_of_another_number_or_size_are_refused(look: FourPanelLook) -> None:
    with pytest.raises(ValueError, match="4 panels"):
        compose(panels()[:3], look)
    with pytest.raises(ValueError, match="4 panels"):
        compose([*panels()[:3], np.zeros((PANEL_HEIGHT, PANEL_WIDTH + 1, 3), np.uint8)], look)


def grainy_figure(look: FourPanelLook) -> object:
    """A composed image of a gradient with a fine grain: large as a PNG, small as a JPEG."""
    rows, columns = np.mgrid[0:PANEL_HEIGHT, 0:PANEL_WIDTH]
    grain = np.random.default_rng(0).integers(-4, 5, (PANEL_HEIGHT, PANEL_WIDTH, 3))
    panel = np.clip((2 * columns + rows)[..., None] + 100 + grain, 0, 255).astype(np.uint8)
    return compose([panel] * 4, look)


def test_image_within_its_budget_is_a_png_of_its_full_size(look: FourPanelLook) -> None:
    suffix, data = encode_image(compose(panels(), look), look, "image")

    assert suffix == PNG
    picture = Image.open(io.BytesIO(data))
    assert (picture.format, picture.size) == ("PNG", (2 * PANEL_WIDTH, 2 * PANEL_HEIGHT))


def test_image_over_its_budget_as_a_png_is_a_jpeg_of_the_quality_of_the_look(
    look: FourPanelLook,
) -> None:
    figure = grainy_figure(look)
    _, png = encode_image(figure, look, "image")
    # A budget that the PNG of the grain exceeds and the JPEG meets.
    budget = dataclasses.replace(look, max_kilobytes=0.9 * len(png) / 1000.0)

    suffix, data = encode_image(figure, budget, "image")

    assert suffix == JPEG
    assert len(data) <= budget.max_kilobytes * 1000.0
    assert Image.open(io.BytesIO(data)).format == "JPEG"
    with pytest.raises(ValueError, match="image: .* over the budget of 0.1 KB"):
        encode_image(figure, dataclasses.replace(look, max_kilobytes=0.1), "image")
