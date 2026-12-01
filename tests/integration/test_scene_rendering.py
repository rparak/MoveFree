"""Offscreen rendering of a scene, on the analytic test arm.

Needs a graphics context; the tests are skipped on a machine without one.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.homotopy import Passage
from movefree.config import RenderConfig, RobotConfig, from_dict
from movefree.scenes import Obstacle, Scene
from movefree.viz import SceneRenderer, planned_path_overlay

BOX = Obstacle(position=(0.8, 0.0, 0.5), size=(0.01, 0.2, 0.2), yaw=math.pi / 2)
SCENE = Scene(q_start=(-0.5, 0.0, 0.0), q_goal=(0.5, 0.2, 0.0), obstacles=(BOX,))
START, GOAL = np.array(SCENE.q_start), np.array(SCENE.q_goal)
# A line above the arm, where nothing else is drawn.
LINE = np.array([[0.0, -0.5, 0.95], [0.0, 0.5, 0.95]])

pytestmark = pytest.mark.usefixtures("offscreen_rendering")


@pytest.fixture(scope="module")
def render(render_config_data: Callable[[], dict]) -> RenderConfig:
    return from_dict(RenderConfig, render_config_data())


# Two renders of the same scene can differ by a level in a few pixels; a visible change
# is far above that.
ROUNDING = 2
VISIBLE = 8


def difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Largest difference of a channel in every pixel of two images."""
    return np.abs(first.astype(int) - second.astype(int)).max(axis=2)


def test_image_has_the_configured_size_and_background(
    arm3: RobotConfig, render: RenderConfig, fixtures_root: Path
) -> None:
    with SceneRenderer(arm3, SCENE, render, fixtures_root) as renderer:
        image = renderer.render(START)

    assert image.shape == (120, 160, 3)
    assert image.dtype == np.uint8
    # Above the horizon the picture has the blue-black background of the palette, #0b0f17.
    assert np.abs(image[0, 0].astype(int) - [11, 15, 23]).max() <= ROUNDING
    # A dark scene, in which the lit floor and the coral box are brighter.
    brightest = image.max(axis=2)
    assert np.mean(brightest < 60) > 0.2
    assert 0.02 < np.mean(brightest > 90) < 0.8
    # The box is the one saturated red thing in the picture.
    red, green, blue = (image[..., channel].astype(int) for channel in range(3))
    coral = (red > 120) & (red > green + 40) & (red > blue + 40)
    assert coral.sum() > 20


def test_same_scene_gives_the_same_image(
    arm3: RobotConfig, render: RenderConfig, fixtures_root: Path
) -> None:
    with SceneRenderer(arm3, SCENE, render, fixtures_root) as renderer:
        first = renderer.render(START, GOAL)
        moved = renderer.render(GOAL, GOAL)
        again = renderer.render(START, GOAL)

    assert difference(first, again).max() <= ROUNDING
    assert np.mean(difference(first, moved) > VISIBLE) > 0.005


def test_ghost_and_path_are_drawn_over_the_scene(
    arm3: RobotConfig, render: RenderConfig, fixtures_root: Path
) -> None:
    # Thicker than the configured line, which is thinner than a pixel of this small image.
    overlay = dataclasses.replace(
        planned_path_overlay(render, LINE, LINE, Passage.LEFT), radius=0.03, waypoint_radius=0.05
    )
    with SceneRenderer(arm3, SCENE, render, fixtures_root) as renderer:
        plain = renderer.render(START)
        with_ghost = renderer.render(START, GOAL)
        with_path = renderer.render(START, overlays=[overlay])

    # The ghost adds a see-through arm: it changes pixels, but only lightly tinted ones.
    ghost_pixels = difference(with_ghost, plain) > VISIBLE
    assert 0.002 < ghost_pixels.mean() < 0.2
    # The path adds pixels in the one path colour, a pastel green, whatever its label.
    path_pixels = difference(with_path, plain) > VISIBLE
    assert path_pixels.sum() > 50
    red, green, blue = (with_path[path_pixels][:, channel].mean() for channel in range(3))
    assert green > red and green > blue
    assert green > 120
    # In the upper half, where the line is; below it only its faint mirror image on the
    # floor changes the picture.
    assert path_pixels[:60].sum() > 0.8 * path_pixels.sum()


def test_renderer_can_be_closed_and_used_again(
    arm3: RobotConfig, render: RenderConfig, fixtures_root: Path
) -> None:
    renderer = SceneRenderer(arm3, SCENE, render, fixtures_root)
    first = renderer.render(START)
    renderer.close()
    renderer.close()

    assert difference(renderer.render(START), first).max() <= ROUNDING
    renderer.close()


def test_floor_mirrors_the_robot_and_the_box_but_not_a_path(
    arm3: RobotConfig, render_config_data: Callable[[], dict], fixtures_root: Path
) -> None:
    def images(reflectance: float) -> tuple[np.ndarray, np.ndarray]:
        data = render_config_data()
        data["floor"]["reflectance"] = reflectance
        config = from_dict(RenderConfig, data)
        overlay = dataclasses.replace(
            planned_path_overlay(config, LINE, LINE, Passage.LEFT),
            radius=0.03,
            waypoint_radius=0.05,
        )
        with SceneRenderer(arm3, SCENE, config, fixtures_root) as renderer:
            return renderer.render(START), renderer.render(START, overlays=[overlay])

    matte, matte_with_path = images(0.0)
    mirror, mirror_with_path = images(0.6)

    # A strong mirror shows the arm and the box on the floor.
    mirror_image = difference(mirror, matte) > VISIBLE
    assert mirror_image.sum() > 100
    # The path itself is drawn the same on both floors ...
    path_pixels = difference(matte_with_path, matte) > VISIBLE
    assert path_pixels.sum() > 50
    # ... and adds nothing to the mirror image: away from the path, the mirroring floor
    # with the path shows what it shows without it.
    assert difference(mirror_with_path, mirror)[~path_pixels].max() <= ROUNDING
    assert difference(mirror_with_path, matte_with_path)[path_pixels].max() <= ROUNDING


def test_supersampled_image_has_the_same_size_and_smoother_edges(
    arm3: RobotConfig, render_config_data: Callable[[], dict], fixtures_root: Path
) -> None:
    def image(supersampling: int) -> np.ndarray:
        data = render_config_data()
        data["image"]["supersampling"] = supersampling
        with SceneRenderer(arm3, SCENE, from_dict(RenderConfig, data), fixtures_root) as renderer:
            return renderer.render(START, GOAL)

    plain, smooth = image(1), image(3)

    assert plain.shape == smooth.shape == (120, 160, 3)
    # The same picture ...
    assert np.mean(difference(plain, smooth) > 60) < 0.03

    # ... with softer steps from one pixel to the next: the largest jumps between
    # neighbouring pixels, which are the edges, are smaller on average.
    def edge_strength(picture: np.ndarray) -> float:
        jumps = np.abs(np.diff(picture.astype(int), axis=1)).max(axis=2)
        return float(np.sort(jumps.ravel())[-200:].mean())

    assert edge_strength(smooth) < 0.9 * edge_strength(plain)
