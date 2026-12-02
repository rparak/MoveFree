"""Tests of the work of one worker process (movefree.bench.workers), on the analytic test arm."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from movefree.bench.survey import QueryRecord, SceneSurveyor
from movefree.bench.workers import work_through
from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    from_dict,
)


@pytest.fixture(scope="module")
def surveyor(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path
) -> SceneSurveyor:
    return SceneSurveyor(
        arm3,
        from_dict(SceneConfig, arm3_scenes()),
        CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0),
        RRTConnectPlannerConfig(
            time_limit=5.0,
            rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
            shortcut=ShortcutConfig(max_iterations=10),
        ),
        fixtures_root,
    )


def test_worker_surveys_scenes_until_none_is_left(
    surveyor: SceneSurveyor,
) -> None:
    scenes = iter([(0, (0, 1)), (3, (1,)), None, (4, (0,))])
    handed_over = []

    work_through(surveyor.survey, lambda: next(scenes), handed_over.append, lambda: True)

    assert all(isinstance(record, QueryRecord) for record in handed_over)
    assert [(record.scene_seed, record.planner_seed) for record in handed_over] == [
        (0, 0),
        (0, 1),
        (3, 1),
    ]
    # The scene after the end mark was not taken.
    assert next(scenes) == (4, (0,))


def test_failing_worker_hands_over_its_traceback(
    surveyor: SceneSurveyor,
) -> None:
    # A negative scene seed is refused by the scene generator.
    scenes = iter([(0, (0,)), (-1, (0,)), (1, (0,))])
    handed_over = []

    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        work_through(surveyor.survey, lambda: next(scenes), handed_over.append, lambda: True)

    assert isinstance(handed_over[0], QueryRecord)
    assert isinstance(handed_over[1], str)
    assert "seed must be a non-negative integer" in handed_over[1]
    assert len(handed_over) == 2


def test_worker_stops_when_the_main_process_is_gone(
    surveyor: SceneSurveyor,
) -> None:
    scenes = iter([(0, (0, 1, 2)), (1, (0,))])
    handed_over = []

    def main_process_lives() -> bool:
        return len(handed_over) < 1

    with pytest.raises(SystemExit):
        work_through(surveyor.survey, lambda: next(scenes), handed_over.append, main_process_lives)

    # The query that finished after the main process had gone is not handed over, and no
    # further one is planned.
    assert [(record.scene_seed, record.planner_seed) for record in handed_over] == [(0, 0)]
    assert next(scenes) == (1, (0,))
