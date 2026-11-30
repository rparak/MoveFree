"""Tests of the scene survey: the summary on hand-made records, the surveyor on the test arm."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from movefree.bench import survey
from movefree.bench.homotopy import classify_passage
from movefree.bench.survey import (
    QueryRecord,
    SceneRecord,
    SceneSurveyor,
    records_to_data,
    summarize,
)
from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    from_dict,
)
from movefree.scenes import SceneGenerator

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
PLANNER = RRTConnectPlannerConfig(
    time_limit=20.0,
    rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
    shortcut=ShortcutConfig(max_iterations=10),
)
SCENE_DATA = {
    "obstacle_count": {"min": 1, "max": 2},
    "obstacle": {
        "thickness": [{"min": 0.02, "max": 0.08}],
        "width": [{"min": 0.2, "max": 0.4}],
        "height": [{"min": 0.5, "max": 0.7}],
        "distance_from_base": [{"min": 0.55, "max": 0.85}],
        "azimuth": [{"min": -math.pi, "max": math.pi}],
        "yaw": [{"min": -0.5, "max": 0.5}],
    },
    "direct_path": "blocked",
    "max_tool_angle_from_obstacle": 2.0,
    "max_layout_attempts": 20,
    "max_start_goal_attempts": 500,
}


def query(seed: int, passages: tuple[str, ...] | None, time: float = 0.1) -> QueryRecord:
    return QueryRecord(
        planner_seed=seed,
        status="success" if passages is not None else "timeout",
        planning_time=time,
        iterations=10,
        passages=passages,
    )


# Scene 0: one obstacle, both seeds solved, two classes. Scene 1: two obstacles, one of two
# seeds solved. Scene 2: one obstacle, not solved. Scene 3: no scene was generated.
RECORDS = (
    SceneRecord(0, 1, (query(0, ("left",), 0.1), query(1, ("over",), 0.2))),
    SceneRecord(1, 2, (query(0, ("left", "right"), 0.3), query(1, None, 5.0))),
    SceneRecord(2, 1, (query(0, None, 5.0), query(1, None, 5.0))),
    SceneRecord(3, None, ()),
)


def test_summary_of_hand_made_records() -> None:
    metrics = summarize(RECORDS)

    assert metrics["scenes"] == {
        "seeds": 4,
        "not_generated": 1,
        "by_obstacle_count": {"1": 2, "2": 1},
    }
    assert metrics["queries"] == {
        "count": 6,
        "by_status": {"success": 3, "timeout": 3},
        "success_rate": 0.5,
    }
    assert metrics["solvability"] == {
        "solved_by_every_seed": 1,
        "solved_by_some_seed": 1,
        "solved_by_no_seed": 1,
    }
    # Times of the three successful queries only: 0.1, 0.2 and 0.3 s.
    assert metrics["planning_time_s"] == pytest.approx(
        {"mean": 0.2, "median": 0.2, "p95": 0.29, "max": 0.3}
    )
    # Four labels over all obstacles: left, over, left, right.
    assert metrics["passages"]["all_obstacles"] == {
        "left": {"count": 2, "fraction": 0.5},
        "right": {"count": 1, "fraction": 0.25},
        "over": {"count": 1, "fraction": 0.25},
    }
    # The nearest obstacle is the first of every scene: left, over, left.
    assert metrics["passages"]["nearest_obstacle"] == {
        "left": {"count": 2, "fraction": pytest.approx(2 / 3)},
        "right": {"count": 0, "fraction": 0.0},
        "over": {"count": 1, "fraction": pytest.approx(1 / 3)},
    }
    assert metrics["classes"] == {"left": 1, "left,right": 1, "over": 1}
    # Scene 0 has two classes, scene 1 one, scene 2 none.
    assert metrics["distinct_classes_per_scene"] == {"0": 1, "1": 1, "2": 1}
    json.dumps(metrics, allow_nan=False)


def test_class_counts_per_scene_are_sorted_as_numbers() -> None:
    labels = ("left", "right", "over")
    classes = [(a, b, c) for a in labels for b in labels for c in labels][:11]
    eleven = SceneRecord(
        0, 3, tuple(query(seed, passages) for seed, passages in enumerate(classes))
    )
    two = SceneRecord(1, 3, (query(0, classes[0]), query(1, classes[1])))

    metrics = summarize((eleven, two, two))

    assert list(metrics["distinct_classes_per_scene"].items()) == [("2", 2), ("11", 1)]


def test_summary_without_any_solved_query_has_no_times() -> None:
    metrics = summarize(RECORDS[2:])

    assert metrics["queries"]["success_rate"] == 0.0
    assert metrics["planning_time_s"] is None
    assert metrics["passages"]["all_obstacles"]["left"] == {"count": 0, "fraction": 0.0}
    assert metrics["classes"] == {}
    json.dumps(metrics, allow_nan=False)


def test_summary_of_nothing() -> None:
    metrics = summarize(())

    assert metrics["scenes"]["seeds"] == 0
    assert metrics["queries"] == {"count": 0, "by_status": {}, "success_rate": None}
    json.dumps(metrics, allow_nan=False)


def test_records_become_plain_data() -> None:
    data = records_to_data(RECORDS[:1])

    assert json.loads(json.dumps(data)) == [
        {
            "scene_seed": 0,
            "obstacle_count": 1,
            "queries": [
                {
                    "planner_seed": 0,
                    "status": "success",
                    "planning_time": 0.1,
                    "iterations": 10,
                    "passages": ["left"],
                },
                {
                    "planner_seed": 1,
                    "status": "success",
                    "planning_time": 0.2,
                    "iterations": 10,
                    "passages": ["over"],
                },
            ],
        }
    ]


@pytest.fixture(scope="module")
def surveyor(arm3: RobotConfig, fixtures_root: Path) -> SceneSurveyor:
    return SceneSurveyor(
        arm3, from_dict(SceneConfig, SCENE_DATA), COLLISION, PLANNER, fixtures_root
    )


def test_surveyor_plans_once_per_planner_seed(surveyor: SceneSurveyor) -> None:
    records = [surveyor.survey(scene_seed, (0, 1, 2)) for scene_seed in range(6)]

    for scene_seed, record in enumerate(records):
        assert record.scene_seed == scene_seed
        assert record.obstacle_count in (1, 2)
        assert [query.planner_seed for query in record.queries] == [0, 1, 2]
        for result in record.queries:
            assert result.status == "success"
            assert result.iterations >= 1 and result.planning_time > 0.0
            assert len(result.passages) == record.obstacle_count
            assert set(result.passages) <= {"left", "right", "over"}
    # The scenes need avoidance and the seeds differ, so the survey sees more than one label.
    labels = {label for record in records for result in record.queries for label in result.passages}
    assert len(labels) > 1


def test_labels_come_from_the_dense_tool_path_in_obstacle_order(
    arm3: RobotConfig, fixtures_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two_obstacles = from_dict(SceneConfig, SCENE_DATA | {"obstacle_count": {"min": 2, "max": 2}})
    surveyor = SceneSurveyor(arm3, two_obstacles, COLLISION, PLANNER, fixtures_root)
    seen = []
    compute = survey.tool_path

    def spy(model: object, robot: object, configurations: np.ndarray) -> np.ndarray:
        positions = compute(model, robot, configurations)
        seen.append((configurations, positions))
        return positions

    monkeypatch.setattr(survey, "tool_path", spy)
    record = surveyor.survey(1, (0,))

    assert record.obstacle_count == 2
    ((configurations, positions),) = seen
    # Dense: no joint moves more than the step of the collision checker between samples.
    assert np.max(np.abs(np.diff(configurations, axis=0))) <= COLLISION.max_joint_step + 1e-12
    scene = SceneGenerator(arm3, two_obstacles, COLLISION, fixtures_root).generate(1)
    assert configurations[0].tolist() == list(scene.q_start)
    assert configurations[-1].tolist() == list(scene.q_goal)
    # One label per obstacle, in the order of the scene, each from the same tool path.
    assert record.queries[0].passages == tuple(
        classify_passage(positions, obstacle).value for obstacle in scene.obstacles
    )


def test_survey_is_reproducible(
    surveyor: SceneSurveyor, arm3: RobotConfig, fixtures_root: Path
) -> None:
    again = SceneSurveyor(
        arm3, from_dict(SceneConfig, SCENE_DATA), COLLISION, PLANNER, fixtures_root
    )

    first, second = surveyor.survey(4, (0, 1)), again.survey(4, (0, 1))

    assert [(q.status, q.iterations, q.passages) for q in first.queries] == [
        (q.status, q.iterations, q.passages) for q in second.queries
    ]


def test_seed_without_a_valid_scene_is_recorded(arm3: RobotConfig, fixtures_root: Path) -> None:
    # Obstacles 5 m away never block the arm, so no scene passes the "blocked" filter.
    data = SCENE_DATA | {"max_layout_attempts": 1, "max_start_goal_attempts": 5}
    data["obstacle"] = SCENE_DATA["obstacle"] | {"distance_from_base": [{"min": 5.0, "max": 5.1}]}
    hopeless = SceneSurveyor(arm3, from_dict(SceneConfig, data), COLLISION, PLANNER, fixtures_root)

    assert hopeless.survey(0, (0, 1)) == SceneRecord(scene_seed=0, obstacle_count=None, queries=())
