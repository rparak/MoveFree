"""Rendering of one clip of the animation of the methods, on the analytic test arm.

Needs a graphics context; the tests are skipped on a machine without one.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from movefree.config import (
    MethodsClip,
    MethodsRenderConfig,
    RenderConfig,
    RobotConfig,
    from_dict,
    hex_to_rgb,
    load_config,
)
from movefree.optim import PathSpline, Trajectory
from movefree.scenes import Obstacle, Scene
from movefree.viz.hero import HeroRenderer
from movefree.viz.methods_animation import panel_lefts, panel_render_config

# The tip of the arm sweeps an arc of radius 1 m at 0.5 m height, from -0.6 to 0.6
# rad about the vertical, past a low block outside the arc.
BLOCK = Obstacle(position=(1.4, 0.0, 0.2), size=(0.05, 0.4, 0.2), yaw=0.0)
SCENE = Scene(q_start=(-0.6, 0.0, 0.0), q_goal=(0.6, 0.0, 0.0), obstacles=(BLOCK,))
WIDTH, HEIGHT = 160, 120

pytestmark = pytest.mark.usefixtures("offscreen_rendering")


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("render_methods")


@pytest.fixture(scope="module")
def config(repo_root: Path) -> MethodsRenderConfig:
    shipped = load_config(
        repo_root / "configs" / "viz" / "methods_animation.yaml", MethodsRenderConfig
    )
    # Small panels; a thicker line than that of the shipped look, which they would lose.
    look = dataclasses.replace(
        shipped.look,
        panel_width=WIDTH,
        panel_height=HEIGHT,
        font_size=10,
        row_height=16,
        path_radius=0.02,
    )
    timing = dataclasses.replace(shipped.timing, start_hold=0.1, end_hold=0.2)
    return dataclasses.replace(shipped, look=look, timing=timing)


def arc(samples: int = 41) -> np.ndarray:
    angles = np.linspace(-0.6, 0.6, samples)
    return np.column_stack([np.cos(angles), np.sin(angles), np.full(samples, 0.5)])


def sweep(duration: float) -> Trajectory:
    knots = np.array([SCENE.q_start, SCENE.q_goal], dtype=float)
    length = float(np.linalg.norm(knots[1] - knots[0]))
    spline = PathSpline(parameters=np.array([0.0, length]), knots=knots)
    speed = length / duration
    return Trajectory(spline, np.array([0.0, length]), np.array([speed, speed]))


def near(panel: np.ndarray, color: str, tolerance: int = 40) -> np.ndarray:
    target = np.array(hex_to_rgb(color)) * 255.0
    return np.abs(panel.astype(float) - target).max(axis=2) < tolerance


def test_clip_plays_two_methods_and_shows_the_one_without_a_path_at_its_start(
    script: ModuleType,
    config: MethodsRenderConfig,
    arm3: RobotConfig,
    render_config_data: Callable[[], dict],
    fixtures_root: Path,
    tmp_path: Path,
) -> None:
    look = config.look
    clip_config = MethodsClip(
        example="ood_size_yaw",
        scene_seed=5,
        azimuth_offset=0.0,
        elevation=-math.radians(40.0),
        caption=r"A test $\cdot$ one clip",
    )
    success = {"success": True, "planning_time": 0.2, "stage": None}
    panels = [
        script.Panel("rrt_connect", success, sweep(0.4), arc(), "RRT-Connect"),
        script.Panel(
            "il",
            {"success": False, "planning_time": 0.01, "status": "no_free_candidate"},
            None,
            None,
            r"MoveFree-IL $\cdot$ no path (no free candidate)",
        ),
        script.Panel(
            "il_hybrid",
            success | {"stage": "repair", "planning_time": 0.05},
            sweep(0.6),
            arc(),
            "MoveFree-IL-Hybrid",
        ),
    ]
    clip = script.Clip(clip_config, "ood_size_yaw", None, SCENE, panels)
    render = from_dict(RenderConfig, render_config_data())
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    with HeroRenderer(arm3, SCENE, panel_render_config(render, look), fixtures_root) as renderer:
        entry, still_row = script.render_clip(
            clip, renderer, config, render.palette.ghost_opacity, frames_dir, 3
        )

    frames = sorted(frames_dir.iterdir())
    assert [frame.name for frame in frames] == [
        f"frame_{index:04d}.png" for index in range(3, 3 + entry["frames"])
    ]
    first = np.asarray(Image.open(frames[0]))
    last = np.asarray(Image.open(frames[-1]))
    top = 2 * look.row_height
    assert last.shape == (top + HEIGHT, 3 * WIDTH + 2 * look.gap, 3)
    lefts = panel_lefts(3, look)
    rrt, il, hybrid = (last[top:, left : left + WIDTH] for left in lefts)
    # The paths in the colours of their methods; none for the method without a path.
    assert near(rrt, look.colors.rrt_connect).sum() > 30
    assert near(hybrid, look.colors.il_hybrid).sum() > 30
    assert near(il, look.colors.il).sum() == 0
    # The method without a path holds still with its ghost; the others move.
    il_first = first[top:, lefts[1] : lefts[1] + WIDTH]
    np.testing.assert_array_equal(il, il_first)
    assert not np.array_equal(rrt, first[top:, :WIDTH])
    # The run records the duration of every motion.
    assert entry["methods"]["il_hybrid"]["duration"] == pytest.approx(0.6)
    # A view along the arc from above hides little of the paths.
    assert entry["hidden"] < 0.2
    assert entry["methods"]["il"]["label"].endswith("no path (no free candidate)")
    # The row of the still image: four panels, the last seen from above.
    assert still_row.shape == (top + HEIGHT, 4 * WIDTH + 3 * look.gap, 3)
    above = still_row[top:, -WIDTH:]
    assert near(above, look.colors.rrt_connect).sum() + near(above, look.colors.il_hybrid).sum()
