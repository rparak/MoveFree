"""Rendering of the four panels of "How it works", on the analytic test arm.

Needs a graphics context; the tests are skipped on a machine without one.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from movefree.config import (
    FourPanelImage,
    FourPanelLook,
    HowItWorksConfig,
    RenderConfig,
    RobotConfig,
    SceneRuleLevel,
    from_dict,
    hex_to_rgb,
    load_config,
)
from movefree.scenes import Obstacle, Scene
from movefree.viz.how_it_works import FourPanelPaths, inside_box, render_panels

# A plate across the y-axis, in front of the arm, and a motion of the tip across it.
BOX = Obstacle(position=(0.95, 0.0, 0.5), size=(0.02, 0.3, 0.3), yaw=math.pi / 2)
SCENE = Scene(q_start=(-0.6, 0.0, 0.0), q_goal=(0.6, 0.0, 0.0), obstacles=(BOX,))
WIDTH, HEIGHT = 160, 120
# A pixel that a line or the robot changes differs by more than this from the same pixel
# without it.
VISIBLE = 8

pytestmark = pytest.mark.usefixtures("offscreen_rendering")


def arc(height: float, samples: int = 41) -> np.ndarray:
    """The tip of the arm from the start to the goal, raised in the middle by ``height``."""
    angles = np.linspace(-0.6, 0.6, samples)
    lift = height * np.cos(angles / 0.6 * math.pi / 2)
    return np.column_stack([np.cos(angles), np.sin(angles), 0.5 + lift])


@pytest.fixture(scope="module")
def look(repo_root: Path) -> FourPanelLook:
    config = load_config(repo_root / "configs" / "viz" / "how_it_works.yaml", HowItWorksConfig)
    # Thicker lines than those of the shipped look, which this small image would lose.
    return dataclasses.replace(
        config.look,
        panel_width=WIDTH,
        panel_height=HEIGHT,
        path_radius=0.02,
        candidate_radius=0.015,
        other_radius=0.01,
        chosen_radius=0.025,
        collision_radius=0.025,
        collision_dot_radius=0.04,
    )


@pytest.fixture(scope="module")
def render(render_config_data: Callable[[], dict]) -> RenderConfig:
    return from_dict(RenderConfig, render_config_data())


@pytest.fixture(scope="module")
def paths() -> FourPanelPaths:
    # The MSE path runs straight through the plate; the candidates pass over it.
    assert inside_box(arc(0.0), BOX).any()
    assert not any(inside_box(arc(height), BOX).any() for height in (0.25, 0.3, 0.4))
    mse = arc(0.0)
    candidates = (arc(0.3), arc(0.25), arc(0.4))
    return FourPanelPaths(mse, inside_box(mse, BOX), candidates, chosen=1)


def image(*, see_through: bool) -> FourPanelImage:
    """An image whose camera looks across the motion, 30 degrees down."""
    level = SceneRuleLevel(
        start_height_max=None,
        start_tool_angle_max=None,
        opposite_sides=False,
        box_bottom=None,
        chosen_passage=None,
    )
    return FourPanelImage(
        name="how_it_works_test",
        scene_seed=0,
        levels=(level,),
        azimuth_offset=0.0,
        elevation=-math.radians(30),
        see_through_start=see_through,
    )


def changed(panel: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.abs(panel.astype(int) - reference.astype(int)).max(axis=2) > VISIBLE


def near(panel: np.ndarray, color: str, tolerance: int = 30) -> np.ndarray:
    """Pixels close to a colour: closer than any colour of the floor, the arm or the box."""
    target = np.array(hex_to_rgb(color)) * 255.0
    return np.abs(panel.astype(float) - target).max(axis=2) < tolerance


# The camera looks from -y toward +y, across the motion of the tip, 30 degrees down.
AZIMUTH = math.pi / 2


def test_four_panels_show_one_scene_from_one_camera(
    arm3: RobotConfig,
    render: RenderConfig,
    look: FourPanelLook,
    paths: FourPanelPaths,
    fixtures_root: Path,
) -> None:
    task, mse, candidates, chosen = render_panels(
        arm3, SCENE, paths, render, look, image(see_through=False), AZIMUTH, fixtures_root
    )

    for panel in (task, mse, candidates, chosen):
        assert panel.shape == (HEIGHT, WIDTH, 3)
    # One camera: the panels with the robot at the start differ only where a path
    # is drawn, a small share of the image.
    assert changed(mse, task).mean() < 0.15
    assert changed(candidates, task).mean() < 0.25
    # The MSE path in its colour, and the stretch inside the plate in the colour of
    # the collision; the task shows neither.
    assert near(mse, look.mse).sum() > 20
    assert near(mse, look.collision).sum() > 3
    assert near(task, look.mse).sum() == 0
    assert near(task, look.collision).sum() == 0
    # The candidates in their colour; no collision is marked on them.
    assert near(candidates, look.candidates).sum() > 50
    assert near(candidates, look.collision).sum() == 0
    # The robot at the goal, with the chosen candidate in the colour of the candidates
    # over the others in grey.
    assert changed(chosen, task).mean() > changed(candidates, task).mean()
    assert near(chosen, look.candidates).sum() > 20
    assert near(chosen, look.candidates).sum() < near(candidates, look.candidates).sum()


def test_robot_at_the_goal_shows_the_chosen_candidate_in_its_colour(
    arm3: RobotConfig,
    render: RenderConfig,
    look: FourPanelLook,
    paths: FourPanelPaths,
    fixtures_root: Path,
) -> None:
    rows = []
    for chosen in range(len(paths.candidates)):
        panel = render_panels(
            arm3,
            SCENE,
            dataclasses.replace(paths, chosen=chosen),
            render,
            look,
            image(see_through=False),
            AZIMUTH,
            fixtures_root,
        )[3]
        rows.append(np.nonzero(near(panel, look.candidates))[0].mean())

    # The line in the colour of the candidates is the chosen one: the higher its arc
    # (lifts of 0.3, 0.25 and 0.4 m), the higher it lies in the image.
    assert rows[2] < rows[0] < rows[1]


def behind_the_arm() -> np.ndarray:
    """A line that the arm at the start hides from the camera, 0.3 m behind it."""
    along = np.linspace(0.2, 0.8, 30)
    down = math.radians(30)
    return np.column_stack(
        [
            along * math.cos(SCENE.q_start[0]),
            along * math.sin(SCENE.q_start[0]) + 0.3 * math.cos(down),
            np.full_like(along, 0.5 - 0.3 * math.sin(down)),
        ]
    )


def warm(panel: np.ndarray) -> int:
    """The number of pixels much redder than they are blue: the orange of the candidates."""
    return int(((panel[..., 0].astype(int) - panel[..., 2]) > WARM).sum())


# A pixel of a candidate, also one seen through the tinted arm, is this much redder
# than it is blue; the floor, the box and the arm are not.
WARM = 60


def test_robot_at_the_start_is_see_through_only_in_the_panels_of_the_paths(
    arm3: RobotConfig,
    render: RenderConfig,
    look: FourPanelLook,
    paths: FourPanelPaths,
    fixtures_root: Path,
) -> None:
    hidden = dataclasses.replace(paths, candidates=(*paths.candidates, behind_the_arm()))
    opaque = render_panels(
        arm3, SCENE, hidden, render, look, image(see_through=False), AZIMUTH, fixtures_root
    )
    clear = render_panels(
        arm3, SCENE, hidden, render, look, image(see_through=True), AZIMUTH, fixtures_root
    )

    # The task and the robot at the goal are drawn as they are.
    assert np.array_equal(clear[0], opaque[0])
    assert np.array_equal(clear[3], opaque[3])
    for index in (1, 2):
        change = changed(clear[index], opaque[index])
        # Only the arm is tinted: the floor and the box, most of the image, stay.
        assert 0.02 < change.mean() < 0.2
    # Through the see-through arm the candidate behind it shows.
    assert warm(clear[2]) > warm(opaque[2]) + 50
