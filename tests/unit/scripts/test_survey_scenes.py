"""Tests of the worker of scripts/survey_scenes.py, on the analytic test arm."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from movefree.bench.survey import QueryRecord, SceneSurveyor
from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    from_dict,
)

SCENES = {
    "obstacle_count": {"min": 1, "max": 1},
    "obstacle": {
        "thickness": [{"min": 0.02, "max": 0.08}],
        "width": [{"min": 0.2, "max": 0.4}],
        "height": [{"min": 0.5, "max": 0.7}],
        "distance_from_base": [{"min": 0.55, "max": 0.85}],
        "azimuth": [{"min": -math.pi, "max": math.pi}],
        "yaw": [{"min": -0.5, "max": 0.5}],
    },
    "direct_path": "blocked",
    "reject_unreachable_goal": False,
    "max_tool_angle_from_obstacle": 2.0,
    "max_layout_attempts": 20,
    "max_start_goal_attempts": 500,
}


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("survey_scenes")


@pytest.fixture(scope="module")
def surveyor(arm3: RobotConfig, fixtures_root: Path) -> SceneSurveyor:
    return SceneSurveyor(
        arm3,
        from_dict(SceneConfig, SCENES),
        CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0),
        RRTConnectPlannerConfig(
            time_limit=5.0,
            rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
            shortcut=ShortcutConfig(max_iterations=10),
        ),
        fixtures_root,
    )


def test_worker_surveys_scenes_until_none_is_left(
    script: ModuleType, surveyor: SceneSurveyor
) -> None:
    scenes = iter([(0, (0, 1)), (3, (1,)), None, (4, (0,))])
    handed_over = []

    script.survey_scenes(surveyor, lambda: next(scenes), handed_over.append, lambda: True)

    assert all(isinstance(record, QueryRecord) for record in handed_over)
    assert [(record.scene_seed, record.planner_seed) for record in handed_over] == [
        (0, 0),
        (0, 1),
        (3, 1),
    ]
    # The scene after the end mark was not taken.
    assert next(scenes) == (4, (0,))


def test_failing_worker_hands_over_its_traceback(
    script: ModuleType, surveyor: SceneSurveyor
) -> None:
    # A negative scene seed is refused by the scene generator.
    scenes = iter([(0, (0,)), (-1, (0,)), (1, (0,))])
    handed_over = []

    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        script.survey_scenes(surveyor, lambda: next(scenes), handed_over.append, lambda: True)

    assert isinstance(handed_over[0], QueryRecord)
    assert isinstance(handed_over[1], str)
    assert "seed must be a non-negative integer" in handed_over[1]
    assert len(handed_over) == 2


def test_worker_stops_when_the_main_process_is_gone(
    script: ModuleType, surveyor: SceneSurveyor
) -> None:
    scenes = iter([(0, (0, 1, 2)), (1, (0,))])
    handed_over = []

    def main_process_lives() -> bool:
        return len(handed_over) < 1

    with pytest.raises(SystemExit):
        script.survey_scenes(surveyor, lambda: next(scenes), handed_over.append, main_process_lives)

    # The query that finished after the main process had gone is not handed over, and no
    # further one is planned.
    assert [(record.scene_seed, record.planner_seed) for record in handed_over] == [(0, 0)]
    assert next(scenes) == (1, (0,))
