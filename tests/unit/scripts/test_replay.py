"""Tests of the pure parts of scripts/replay.py on hand-made planned scenes."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import ModuleType

import numpy as np
import pytest

from movefree.bench.homotopy import Passage
from movefree.config import RenderConfig, from_dict
from movefree.planning import PlanStatus
from movefree.scenes import Obstacle, Scene
from movefree.viz import DisplayPath, PlannedScene

SCENE = Scene(
    q_start=(0.0, 0.0),
    q_goal=(1.0, 2.0),
    obstacles=(Obstacle(position=(0.5, 0.0, 0.5), size=(0.1, 0.2, 0.3), yaw=0.0),),
    seed=7,
)
RAW = DisplayPath(
    waypoints=np.array([[0.0, 0.0], [0.5, 0.5], [0.2, 1.5], [1.0, 2.0]]),
    length=3.0,
    tool_positions=np.array([[0.0, 0.0, 1.0], [0.3, 0.1, 1.0], [0.6, 0.2, 1.0]]),
    waypoint_positions=np.zeros((4, 3)),
    passages=(Passage.LEFT,),
)
SHORTENED = DisplayPath(
    waypoints=np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]]),
    length=3.0,
    tool_positions=np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.2], [1.0, 0.0, 1.0]]),
    waypoint_positions=np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.2], [1.0, 0.0, 1.0]]),
    passages=(Passage.OVER,),
)
SOLVED = PlannedScene(SCENE, 3, PlanStatus.SUCCESS, 40, RAW, SHORTENED)
UNSOLVED = PlannedScene(SCENE, 3, PlanStatus.ITERATION_LIMIT, 500, None, None)


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("replay")


@pytest.fixture(scope="module")
def render(render_config_data: Callable[[], dict]) -> RenderConfig:
    return from_dict(RenderConfig, render_config_data())


def test_shortened_path_is_drawn_in_the_colour_of_its_label(
    script: ModuleType, render: RenderConfig
) -> None:
    (overlay,) = script.overlays_of(SOLVED, render, with_raw_path=False)

    # Over is aqua; the label of the raw path, left, does not colour it.
    assert overlay.color == "#00b894"
    assert overlay.radius == 0.005
    assert np.array_equal(overlay.tool_positions, SHORTENED.tool_positions)
    assert np.array_equal(overlay.waypoints, SHORTENED.waypoint_positions)
    assert overlay.waypoint_radius == 0.016


def test_raw_path_is_drawn_first_and_only_when_asked(
    script: ModuleType, render: RenderConfig
) -> None:
    raw, shortened = script.overlays_of(SOLVED, render, with_raw_path=True)

    # The shortened path comes last, so it is drawn over the raw one.
    assert raw.color == "#9aa0a6"
    assert raw.radius == 0.0025
    assert np.array_equal(raw.tool_positions, RAW.tool_positions)
    assert len(raw.waypoints) == 0
    assert shortened.color == "#00b894"


def test_unsolved_scene_has_nothing_to_draw_over_it(
    script: ModuleType, render: RenderConfig
) -> None:
    assert script.overlays_of(UNSOLVED, render, with_raw_path=True) == []
    assert script.overlays_of(UNSOLVED, render, with_raw_path=False) == []


def test_frames_follow_the_shortened_path(script: ModuleType, render: RenderConfig) -> None:
    frames = script.frames_of(SOLVED, render)

    # 3 rad at 2 rad/s and 10 frames per second: 15 steps, and 2 frames at rest at each end.
    assert frames.shape == (2 + 16 + 2, 2)
    assert frames[0].tolist() == [0.0, 0.0]
    assert frames[-1].tolist() == [1.0, 2.0]
    # Through the corner of the shortened path, which the raw path does not visit.
    assert frames[2 + 5] == pytest.approx([1.0, 0.0])


def test_unsolved_scene_is_shown_at_rest_at_the_start(
    script: ModuleType, render: RenderConfig
) -> None:
    frames = script.frames_of(UNSOLVED, render)

    assert frames.tolist() == [[0.0, 0.0]] * 5


def test_outcome_lists_both_paths_of_a_solved_scene(script: ModuleType) -> None:
    outcome = script.outcome_of(SOLVED)

    assert outcome == {
        "scene_seed": 7,
        "planner_seed": 3,
        "status": "success",
        "iterations": 40,
        "raw_path": {"waypoints": 4, "length": 3.0, "passages": ["left"]},
        "shortened_path": {"waypoints": 3, "length": 3.0, "passages": ["over"]},
    }
    json.dumps(outcome, allow_nan=False)


def test_outcome_of_an_unsolved_scene_has_no_paths(script: ModuleType) -> None:
    assert script.outcome_of(UNSOLVED) == {
        "scene_seed": 7,
        "planner_seed": 3,
        "status": "iteration_limit",
        "iterations": 500,
        "raw_path": None,
        "shortened_path": None,
    }
