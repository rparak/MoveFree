"""Tests of the scene survey.

The summary is tested on hand-made records, the surveyor, the query log and
the resume of an interrupted survey on the analytic test arm.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from movefree.bench import survey
from movefree.bench.homotopy import classify_passage
from movefree.bench.survey import (
    NO_SCENE,
    QueryLog,
    QueryLogError,
    QueryRecord,
    SceneSurveyor,
    pending_queries,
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
from movefree.scenes import SceneGenerator, SceneRejections

COLLISION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
PLANNER = RRTConnectPlannerConfig(
    time_limit=20.0,
    rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
    shortcut=ShortcutConfig(max_iterations=10),
)
SCENE_SEEDS = range(4)
PLANNER_SEEDS = (0, 1, 2)


def query(
    scene_seed: int,
    planner_seed: int,
    passages: tuple[str, ...] | None,
    time: float = 0.1,
    obstacles: int = 1,
) -> QueryRecord:
    return QueryRecord(
        scene_seed=scene_seed,
        planner_seed=planner_seed,
        obstacle_count=obstacles,
        status="success" if passages is not None else "iteration_limit",
        planning_time=time,
        iterations=10,
        passages=passages,
        # No pair of scene 2 was rejected for its goal.
        rejections=SceneRejections(
            pairs_blocked_without_obstacle=3,
            obstacles_at_start_or_goal=2,
            pairs_without_obstacle=int(scene_seed == 2),
            pairs_unreachable_goal=int(scene_seed != 2),
        ),
        # 0.1 s for scene 0, 0.2 s for scene 1, 0.3 s for scene 2.
        scene_generation_time=0.1 * (scene_seed + 1),
    )


def no_scene(scene_seed: int, planner_seed: int) -> QueryRecord:
    # The generator gave up after 40 pairs: 10 blocked without the obstacle, 30 without a box.
    gave_up = SceneRejections(10, 90, 30, 0)
    return QueryRecord(scene_seed, planner_seed, None, NO_SCENE, 0.0, 0, None, gave_up, 0.5)


# Scene 0: one obstacle, both seeds solved, two classes. Scene 1: two obstacles, one of two
# seeds solved. Scene 2: one obstacle, not solved. Scene 3: no scene was generated.
RECORDS = (
    query(0, 0, ("left",), 0.1),
    query(0, 1, ("over",), 0.2),
    query(1, 0, ("left", "right"), 0.3, obstacles=2),
    query(1, 1, None, 5.0, obstacles=2),
    query(2, 0, None, 5.0),
    query(2, 1, None, 5.0),
    no_scene(3, 0),
    no_scene(3, 1),
)


def outcome(record: QueryRecord) -> QueryRecord:
    """A record without what differs between two runs of the same query."""
    return dataclasses.replace(record, planning_time=0.0, scene_generation_time=0.0)


def test_summary_of_hand_made_records() -> None:
    metrics = summarize(RECORDS)

    assert metrics["scenes"] == {
        "seeds": 4,
        "not_generated": 1,
        "by_obstacle_count": {"1": 2, "2": 1},
    }
    assert metrics["queries"] == {
        "count": 6,
        "by_status": {"iteration_limit": 3, "success": 3},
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
        "under": {"count": 0, "fraction": 0.0},
    }
    # The nearest obstacle is the first of every scene: left, over, left.
    assert metrics["passages"]["nearest_obstacle"] == {
        "left": {"count": 2, "fraction": pytest.approx(2 / 3)},
        "right": {"count": 0, "fraction": 0.0},
        "over": {"count": 1, "fraction": pytest.approx(1 / 3)},
        "under": {"count": 0, "fraction": 0.0},
    }
    assert metrics["classes"] == {"left": 1, "left,right": 1, "over": 1}
    # Scene 0 has two classes, scene 1 one, scene 2 none.
    assert metrics["distinct_classes_per_scene"] == {"0": 1, "1": 1, "2": 1}
    # Counted once per generated scene, not once per query: three scenes.
    # The three scenes and the seed without a scene, each counted once.
    assert metrics["rejections"] == {
        "pairs_blocked_without_obstacle": 9 + 10,
        "obstacles_at_start_or_goal": 6 + 90,
        "pairs_without_obstacle": 1 + 30,
        "pairs_unreachable_goal": 2,
        "scenes_with_an_unreachable_goal_rejected": 2,
    }
    # Once per generated scene as well: 0.1, 0.2 and 0.3 s; not the seed without a scene.
    assert metrics["scene_generation_time_s"] == pytest.approx(
        {"mean": 0.2, "median": 0.2, "p95": 0.29, "max": 0.3}
    )
    json.dumps(metrics, allow_nan=False)


def test_summary_does_not_depend_on_the_order_of_the_records() -> None:
    # The three solved queries in the order 0.3, 0.2 and 0.1 s: summed like this, their
    # times give another mean than summed from the smallest.
    shuffled = [RECORDS[index] for index in (5, 2, 7, 1, 3, 6, 0, 4)]

    assert summarize(shuffled) == summarize(RECORDS)


def test_class_counts_per_scene_are_sorted_as_numbers() -> None:
    labels = ("left", "right", "over")
    classes = [(a, b, c) for a in labels for b in labels for c in labels][:11]
    eleven = [query(0, seed, passages, obstacles=3) for seed, passages in enumerate(classes)]
    two = [query(scene, seed, classes[seed], obstacles=3) for scene in (1, 2) for seed in (0, 1)]

    metrics = summarize(eleven + two)

    assert list(metrics["distinct_classes_per_scene"].items()) == [("2", 2), ("11", 1)]


def test_summary_without_any_solved_query_has_no_times() -> None:
    metrics = summarize(RECORDS[4:])

    assert metrics["queries"]["success_rate"] == 0.0
    assert metrics["planning_time_s"] is None
    assert metrics["scene_generation_time_s"] == pytest.approx(
        {"mean": 0.3, "median": 0.3, "p95": 0.3, "max": 0.3}
    )
    assert metrics["passages"]["all_obstacles"]["left"] == {"count": 0, "fraction": 0.0}
    assert metrics["classes"] == {}
    json.dumps(metrics, allow_nan=False)


def test_summary_of_nothing() -> None:
    metrics = summarize(())

    assert metrics["rejections"] is None
    assert metrics["scene_generation_time_s"] is None
    assert metrics["scenes"]["seeds"] == 0
    assert metrics["queries"] == {"count": 0, "by_status": {}, "success_rate": None}
    json.dumps(metrics, allow_nan=False)


@pytest.fixture(scope="module")
def scenes(arm3_scenes: Callable[[], dict]) -> SceneConfig:
    return from_dict(SceneConfig, arm3_scenes())


@pytest.fixture(scope="module")
def surveyor(arm3: RobotConfig, scenes: SceneConfig, fixtures_root: Path) -> SceneSurveyor:
    return SceneSurveyor(arm3, scenes, COLLISION, PLANNER, fixtures_root)


@pytest.fixture(scope="module")
def reference(surveyor: SceneSurveyor) -> list[QueryRecord]:
    """The outcomes of all queries of the small survey, from one uninterrupted pass."""
    return [
        outcome(record)
        for scene_seed in SCENE_SEEDS
        for record in surveyor.survey(scene_seed, PLANNER_SEEDS)
    ]


def test_surveyor_plans_once_per_planner_seed(reference: list[QueryRecord]) -> None:
    assert [(record.scene_seed, record.planner_seed) for record in reference] == [
        (scene_seed, planner_seed) for scene_seed in SCENE_SEEDS for planner_seed in PLANNER_SEEDS
    ]
    for record in reference:
        assert record.obstacle_count == 1
        assert record.status == "success"
        assert record.iterations >= 1
        assert len(record.passages) == 1
        assert set(record.passages) <= {"left", "right", "over", "under"}
    # The scenes need avoidance and the seeds differ, so the survey sees more than one label.
    assert len({label for record in reference for label in record.passages}) > 1


def test_every_query_is_handed_over_before_the_next_search_starts(
    surveyor: SceneSurveyor, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = []
    search = survey.rrt_connect

    def spy(*args: object, seed: int, **kwargs: object) -> object:
        events.append(("search", seed))
        return search(*args, seed=seed, **kwargs)

    monkeypatch.setattr(survey, "rrt_connect", spy)

    records = surveyor.survey(2, (5, 6), on_query=lambda record: events.append(("done", record)))

    assert [event[0] for event in events] == ["search", "done", "search", "done"]
    assert [events[1][1], events[3][1]] == records
    assert [record.planner_seed for record in records] == [5, 6]


def test_labels_come_from_the_dense_tool_path_of_the_scene(
    arm3: RobotConfig,
    scenes: SceneConfig,
    surveyor: SceneSurveyor,
    fixtures_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    compute = survey.tool_path

    def spy(model: object, robot: object, configurations: np.ndarray) -> np.ndarray:
        positions = compute(model, robot, configurations)
        seen.append((configurations, positions))
        return positions

    monkeypatch.setattr(survey, "tool_path", spy)
    (record,) = surveyor.survey(1, (0,))

    ((configurations, positions),) = seen
    # Dense: no joint moves more than the step of the collision checker between samples.
    assert np.max(np.abs(np.diff(configurations, axis=0))) <= COLLISION.max_joint_step + 1e-12
    scene, rejections = SceneGenerator(
        arm3, scenes, COLLISION, fixtures_root
    ).generate_with_rejections(1)
    assert configurations[0].tolist() == list(scene.q_start)
    assert configurations[-1].tolist() == list(scene.q_goal)
    # The label of the obstacle of the scene, from that tool path.
    assert record.passages == (classify_passage(positions, scene.obstacles[0]).value,)
    # What the generator rejected and how long it took belong to the record of the scene.
    assert record.rejections == rejections
    assert record.scene_generation_time > 0.0


def test_survey_is_reproducible(
    reference: list[QueryRecord], arm3: RobotConfig, scenes: SceneConfig, fixtures_root: Path
) -> None:
    again = SceneSurveyor(arm3, scenes, COLLISION, PLANNER, fixtures_root)

    assert [outcome(record) for record in again.survey(3, PLANNER_SEEDS)] == reference[9:]


def test_seed_without_a_valid_scene_is_recorded_for_every_planner_seed(
    arm3: RobotConfig, arm3_scenes: Callable[[], dict], fixtures_root: Path
) -> None:
    # Boxes far larger than the arm: start and goal are always inside them.
    data = arm3_scenes() | {"max_pair_attempts": 2, "max_size_attempts": 1}
    data["obstacle"] |= {
        name: [{"min": 2.0, "max": 3.0}] for name in ("thickness", "width", "height")
    }
    hopeless = SceneSurveyor(arm3, from_dict(SceneConfig, data), COLLISION, PLANNER, fixtures_root)
    handed_over = []

    records = hopeless.survey(0, (0, 1), on_query=handed_over.append)

    assert records == handed_over
    assert [(record.status, record.obstacle_count, record.passages) for record in records] == [
        (NO_SCENE, None, None)
    ] * 2
    # The counts of the generator that gave up are kept: two pairs in all.
    rejections = records[0].rejections
    assert rejections.pairs_blocked_without_obstacle + rejections.pairs_without_obstacle == 2
    assert rejections.obstacles_at_start_or_goal == rejections.pairs_without_obstacle


def read_log(path: Path) -> list[QueryRecord]:
    with QueryLog(path) as log:
        return log.read()


def test_log_keeps_finished_queries_on_disk(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    with QueryLog(path) as log:
        assert log.read() == []
        for record in RECORDS:
            log.append(record)
        assert log.read() == list(RECORDS)

    # One line per query, readable by a log that is opened later.
    assert len(path.read_text(encoding="utf-8").splitlines()) == len(RECORDS)
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[2]) == {
        "scene_seed": 1,
        "planner_seed": 0,
        "obstacle_count": 2,
        "status": "success",
        "planning_time": 0.3,
        "iterations": 10,
        "passages": ["left", "right"],
        "rejections": {
            "pairs_blocked_without_obstacle": 3,
            "obstacles_at_start_or_goal": 2,
            "pairs_without_obstacle": 0,
            "pairs_unreachable_goal": 1,
        },
        "scene_generation_time": pytest.approx(0.2),
    }
    assert read_log(path) == list(RECORDS)


def test_every_query_is_synced_to_disk_when_it_is_appended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "queries.jsonl"
    on_disk = []
    sync = survey.os.fsync

    def spy(descriptor: int) -> None:
        sync(descriptor)
        # What another process finds in the file right after the sync.
        on_disk.append(len(path.read_bytes().splitlines()))

    monkeypatch.setattr(survey.os, "fsync", spy)
    with QueryLog(path) as log:
        for record in RECORDS[:3]:
            log.append(record)

    assert on_disk == [1, 2, 3]


def test_log_cuts_off_a_line_that_was_not_finished(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    with QueryLog(path) as log:
        log.append(RECORDS[0])
        log.append(RECORDS[1])
    complete = path.read_bytes()
    # The survey was killed while it wrote the third query.
    path.write_bytes(complete + b'{"scene_seed": 1, "planner_se')

    with QueryLog(path) as reopened:
        assert path.read_bytes() == complete
        assert reopened.read() == list(RECORDS[:2])
        reopened.append(RECORDS[2])
    assert read_log(path) == list(RECORDS[:3])


def test_log_with_nothing_but_an_unfinished_line_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    path.write_bytes(b'{"scene_seed": 0, "planner_se')

    assert read_log(path) == []
    assert path.read_bytes() == b""


def test_log_is_held_by_one_survey_at_a_time(tmp_path: Path) -> None:
    path = tmp_path / "queries.jsonl"
    with QueryLog(path) as log:
        log.append(RECORDS[0])
        with pytest.raises(QueryLogError, match="is in use by another survey"):
            QueryLog(path)
        # The refused survey has not touched the file.
        log.append(RECORDS[1])

    assert read_log(path) == list(RECORDS[:2])


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "line 2 is not a query"),
        ('{"scene_seed": 1}', "line 2 is not a query: .*missing key"),
        ('{"scene_seed": 0, "planner_seed": 0, "obstacle_count": 1, "status": "success", '
         '"planning_time": 0.1, "iterations": 10, "passages": ["left"], "rejections": '
         '{"pairs_blocked_without_obstacle": 0, "obstacles_at_start_or_goal": 0, '
         '"pairs_without_obstacle": 0, "pairs_unreachable_goal": 0}, '
         '"scene_generation_time": 0.1}',
         "line 2 repeats the query of scene seed 0 and planner seed 0"),
    ],
)  # fmt: skip
def test_damaged_log_is_an_error(tmp_path: Path, line: str, message: str) -> None:
    path = tmp_path / "queries.jsonl"
    with QueryLog(path) as log:
        log.append(RECORDS[0])
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")

    with QueryLog(path) as log, pytest.raises(QueryLogError, match=message):
        log.read()


def test_pending_queries_are_the_ones_without_a_record() -> None:
    finished = [query(0, 0, ("left",)), query(0, 1, None), query(0, 2, None), query(2, 1, None)]

    assert pending_queries(range(4), (0, 1, 2), finished) == [
        (1, (0, 1, 2)),
        (2, (0, 2)),
        (3, (0, 1, 2)),
    ]
    assert pending_queries(range(4), (0, 1, 2), []) == [(seed, (0, 1, 2)) for seed in range(4)]
    assert pending_queries(range(1), (0, 1, 2), finished[:3]) == []


@pytest.mark.parametrize("stray", [query(4, 0, None), query(0, 3, None)])
def test_finished_query_of_another_survey_is_an_error(stray: QueryRecord) -> None:
    with pytest.raises(QueryLogError, match="1 finished queries do not belong to this survey"):
        pending_queries(range(4), (0, 1, 2), [query(0, 0, None), stray])


class SurveyInterruptedError(Exception):
    """Stands for the end of the process in the middle of a survey."""


def test_interrupted_survey_resumes_with_the_missing_queries_only(
    surveyor: SceneSurveyor,
    reference: list[QueryRecord],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "queries.jsonl"
    searched = []
    search = survey.rrt_connect

    def spy(*args: object, seed: int, **kwargs: object) -> object:
        searched.append(seed)
        return search(*args, seed=seed, **kwargs)

    monkeypatch.setattr(survey, "rrt_connect", spy)

    def survey_pending(stop_after: int | None) -> None:
        """One start of the survey: plans what the log lacks, as the script does."""
        written = []
        with QueryLog(path) as log:

            def write(record: QueryRecord) -> None:
                log.append(record)
                written.append(record)
                if len(written) == stop_after:
                    raise SurveyInterruptedError

            pending = pending_queries(SCENE_SEEDS, PLANNER_SEEDS, log.read())
            for scene_seed, planner_seeds in pending:
                surveyor.survey(scene_seed, planner_seeds, on_query=write)

    # First start: ends after 5 of the 12 queries, in the middle of the second scene.
    with pytest.raises(SurveyInterruptedError):
        survey_pending(stop_after=5)
    finished = read_log(path)
    assert [(record.scene_seed, record.planner_seed) for record in finished] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
    ]
    assert len(searched) == 5

    # Second start: plans the 7 missing queries and none of the finished ones.
    searched.clear()
    survey_pending(stop_after=None)

    assert searched == [2, 0, 1, 2, 0, 1, 2]
    resumed = read_log(path)
    assert resumed[:5] == finished
    assert [outcome(record) for record in resumed] == reference
    assert pending_queries(SCENE_SEEDS, PLANNER_SEEDS, resumed) == []
    # The metrics are those of the survey that was never interrupted.
    assert summarize(map(outcome, resumed)) == summarize(reference)

    # A third start finds nothing to do.
    searched.clear()
    survey_pending(stop_after=None)
    assert searched == []
    assert read_log(path) == resumed
