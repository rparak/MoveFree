"""Rendering of the hero animation, on the analytic test arm.

Needs a graphics context; the tests are skipped on a machine without one.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import pytest

from movefree.config import (
    HeroConfig,
    HeroLook,
    HeroViews,
    RenderConfig,
    RobotConfig,
    from_dict,
    hex_to_rgb,
    load_config,
)
from movefree.scenes import Obstacle, Scene
from movefree.viz.hero import (
    HeroRenderer,
    HeroScene,
    choose_view,
    panel_overlays,
    panel_render_config,
    project,
)

# The tip of the arm sweeps an arc of radius 1 m at 0.5 m height, from -0.6 to 0.6
# rad about the vertical. A plate stands across the x-axis outside the arc: seen
# along -x it hides the arc and the arm, seen along +x the arc lies in front of it,
# seen from the side it is edge-on.
PLATE = Obstacle(position=(1.4, 0.0, 0.5), size=(0.02, 1.4, 0.6), yaw=0.0)
SCENE = Scene(q_start=(-0.6, 0.0, 0.0), q_goal=(0.6, 0.0, 0.0), obstacles=(PLATE,))
SIZE = 160
ELEVATION = -math.radians(15.0)

pytestmark = pytest.mark.usefixtures("offscreen_rendering")


def arc(samples: int = 61) -> np.ndarray:
    angles = np.linspace(-0.6, 0.6, samples)
    return np.column_stack([np.cos(angles), np.sin(angles), np.full(samples, 0.5)])


HERO = HeroScene(scene=SCENE, trajectory=None, tool_positions=arc())


@pytest.fixture(scope="module")
def look(repo_root: Path) -> HeroLook:
    config = load_config(repo_root / "configs" / "viz" / "hero.yaml", HeroConfig)
    # A thicker line than that of the shipped look, which this small panel would lose.
    return dataclasses.replace(config.look, panel_size=SIZE, path_radius=0.02)


@pytest.fixture(scope="module")
def views(repo_root: Path) -> HeroViews:
    return load_config(repo_root / "configs" / "viz" / "hero.yaml", HeroConfig).views


@pytest.fixture
def renderer(
    arm3: RobotConfig,
    look: HeroLook,
    render_config_data: Callable[[], dict],
    fixtures_root: Path,
) -> HeroRenderer:
    config = panel_render_config(from_dict(RenderConfig, render_config_data()), look)
    with HeroRenderer(arm3, SCENE, config, fixtures_root) as opened:
        yield opened


def offsets(views: HeroViews, *azimuths: float) -> HeroViews:
    """The views from the azimuths, measured from 0, at one elevation."""
    return dataclasses.replace(views, azimuth_offsets=azimuths, elevations=(ELEVATION,))


def test_projection_agrees_with_the_depth_that_mujoco_draws(
    renderer: HeroRenderer, look: HeroLook
) -> None:
    renderer.look_from(0.4, ELEVATION)
    pose = renderer.frame([np.array(SCENE.q_start), np.array(SCENE.q_goal)])
    floor = np.array([[x, y, 0.0] for x in np.linspace(-0.5, 1.2, 8) for y in (-0.9, 0.0, 0.9)])

    with mujoco.Renderer(renderer.model, SIZE, SIZE) as scorer:
        depth_image, box = renderer.depth_and_box(np.array(SCENE.q_start), scorer)
    fov = math.radians(float(renderer.model.vis.global_.fovy))
    pixels, depth = project(
        floor, pose, azimuth=0.4, elevation=ELEVATION, field_of_view=fov, width=SIZE, height=SIZE
    )
    at = (np.floor(pixels[:, 1]).astype(int), np.floor(pixels[:, 0]).astype(int))

    inside = (at[0] >= 0) & (at[0] < SIZE) & (at[1] >= 0) & (at[1] < SIZE)
    assert inside.sum() >= 10
    rows, columns = at[0][inside], at[1][inside]
    # Most floor points are the nearest surface at their pixel, at their depth.
    close = np.abs(depth_image[rows, columns] - depth[inside]) < 0.01
    assert close.mean() > 0.75
    # The centre of the plate lies on the plate in the picture.
    center, _ = project(
        np.array([PLATE.position]),
        pose,
        azimuth=0.4,
        elevation=ELEVATION,
        field_of_view=fov,
        width=SIZE,
        height=SIZE,
    )
    assert box[int(center[0, 1]), int(center[0, 0])]


def test_view_behind_the_plate_hides_the_path_and_the_arm_and_is_not_chosen(
    renderer: HeroRenderer, look: HeroLook, views: HeroViews
) -> None:
    chosen, scores = choose_view(renderer, HERO, 0.0, offsets(views, math.pi, math.pi / 2), look)

    behind, side = scores
    # From +x the plate stands between the camera and the arc, and the arm.
    assert behind.hidden > 0.9
    assert behind.robot_hidden > 0.3
    # From the side, the plate is edge-on: nothing hidden, nothing over it.
    assert side.total == pytest.approx(0.0, abs=0.02)
    assert chosen == side
    # The camera of MuJoCo counts in degrees.
    assert renderer.camera().azimuth == pytest.approx(90.0)


def test_view_with_the_path_in_front_of_the_plate_counts_it_over_the_box(
    renderer: HeroRenderer, look: HeroLook, views: HeroViews
) -> None:
    chosen, (front, side) = choose_view(
        renderer, HERO, 0.0, offsets(views, 0.0, -math.pi / 2), look
    )

    # From -x the arc is seen in front of the plate: it would read as crossing it.
    assert front.over_box > 0.5
    assert front.hidden < 0.05
    assert chosen == side


def test_of_views_within_the_tolerance_of_the_best_the_first_is_chosen(
    renderer: HeroRenderer, look: HeroLook, views: HeroViews
) -> None:
    chosen, scores = choose_view(
        renderer, HERO, 0.0, offsets(views, -math.pi / 2, math.pi / 2), look
    )
    assert all(score.total <= views.tolerance for score in scores)
    assert chosen == scores[0]
    assert renderer.camera().azimuth == pytest.approx(-90.0)


def near(panel: np.ndarray, color: str, tolerance: int = 30) -> np.ndarray:
    target = np.array(hex_to_rgb(color)) * 255.0
    return np.abs(panel.astype(float) - target).max(axis=2) < tolerance


def test_panel_shows_the_path_and_a_ghost_whose_opacity_can_change(
    renderer: HeroRenderer, look: HeroLook, views: HeroViews
) -> None:
    choose_view(renderer, HERO, 0.0, offsets(views, math.pi / 2), look)
    overlays = panel_overlays(HERO, look)
    q_start, q_goal = np.array(SCENE.q_start), np.array(SCENE.q_goal)

    plain = renderer.render(q_start, overlays=overlays)
    assert plain.shape == (SIZE, SIZE, 3)
    assert near(plain, look.path).sum() > 30

    renderer.ghost_opacity = 0.6
    assert renderer.ghost_opacity == 0.6
    strong = renderer.render(q_start, ghost=q_goal, overlays=overlays)
    renderer.ghost_opacity = 0.2
    faint = renderer.render(q_start, ghost=q_goal, overlays=overlays)

    def change(panel: np.ndarray) -> float:
        return float(np.abs(panel.astype(float) - plain.astype(float)).mean())

    # The ghost shows, the more the stronger it is.
    assert change(strong) > 1.5 * change(faint) > 0.0
