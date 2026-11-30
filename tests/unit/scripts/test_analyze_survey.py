"""Tests of the pure parts of scripts/analyze_survey.py on hand-made records."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import ModuleType

import pytest

from movefree.bench.survey import NO_SCENE, QueryRecord
from movefree.scenes import SceneRejections


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("analyze_survey")


def query(scene_seed: int, planner_seed: int, passages: tuple[str, ...] | None) -> QueryRecord:
    return QueryRecord(
        scene_seed=scene_seed,
        planner_seed=planner_seed,
        obstacle_count=1,
        status="success" if passages is not None else "iteration_limit",
        planning_time=0.1,
        iterations=10,
        passages=passages,
        rejections=SceneRejections(0, 0, 0, 0),
        scene_generation_time=0.1,
    )


# Scenes 0 and 1 are near (0.26 and 0.30 m), scene 2 is far (0.70 m); scene 3 gave no scene.
RECORDS = [
    query(0, 0, None),
    query(0, 1, None),
    query(1, 0, ("left",)),
    query(1, 1, None),
    query(2, 0, ("over",)),
    query(2, 1, ("right",)),
    QueryRecord(3, 0, None, NO_SCENE, 0.0, 0, None, SceneRejections(5, 0, 0, 0), 0.1),
    QueryRecord(3, 1, None, NO_SCENE, 0.0, 0, None, SceneRejections(5, 0, 0, 0), 0.1),
]
DISTANCES = {0: 0.26, 1: 0.30, 2: 0.70}


def test_queries_are_summarized_per_distance_bin(script: ModuleType) -> None:
    breakdown = script.distance_breakdown(RECORDS, DISTANCES, [0.25, 0.30, 0.35, 0.60, 0.70])

    bins = breakdown["bins"]
    assert [(entry["min"], entry["max"]) for entry in bins] == [
        (0.25, 0.30),
        (0.30, 0.35),
        (0.35, 0.60),
        (0.60, 0.70),
    ]
    # A distance on an edge belongs to the bin above it; the last edge belongs to the last bin.
    assert [entry["scenes"]["seeds"] for entry in bins] == [1, 1, 0, 1]
    assert [entry["queries"]["success_rate"] for entry in bins] == [0.0, 0.5, None, 1.0]
    assert bins[0]["solvability"]["solved_by_no_seed"] == 1
    assert bins[1]["solvability"]["solved_by_some_seed"] == 1
    assert bins[3]["solvability"]["solved_by_every_seed"] == 1
    assert bins[1]["passages"]["nearest_obstacle"]["left"] == {"count": 1, "fraction": 1.0}
    assert bins[3]["passages"]["nearest_obstacle"]["over"] == {"count": 1, "fraction": 0.5}
    assert bins[3]["passages"]["nearest_obstacle"]["right"] == {"count": 1, "fraction": 0.5}
    assert breakdown["outside_bins"]["scenes"]["seeds"] == 0
    json.dumps(breakdown, allow_nan=False)


def test_scenes_outside_all_bins_are_kept_apart(script: ModuleType) -> None:
    breakdown = script.distance_breakdown(RECORDS, DISTANCES, [0.25, 0.35])

    (near,) = breakdown["bins"]
    assert near["scenes"]["seeds"] == 2
    # Scene 2 is 0.70 m away.
    assert breakdown["outside_bins"]["scenes"]["seeds"] == 1
    assert breakdown["outside_bins"]["queries"]["success_rate"] == 1.0


def test_solved_seeds_are_counted_per_generated_scene(script: ModuleType) -> None:
    assert script.solved_seeds(RECORDS) == {0: (0, 2), 1: (1, 2), 2: (2, 2)}


def test_feasibility_table_counts_scenes_by_outcome_and_search_result(script: ModuleType) -> None:
    facts = [
        {"scene_seed": 0, "prefix_connected": False, "prefix_connected_by_full_turns": True},
        {"scene_seed": 1, "prefix_connected": True, "prefix_connected_by_full_turns": False},
        {"scene_seed": 2, "prefix_connected": None, "prefix_connected_by_full_turns": None},
    ]

    table = script.feasibility(facts, script.solved_seeds(RECORDS))

    nothing = {
        "not_connected": 0,
        "not_connected_but_by_full_turns": 0,
        "connected": 0,
        "not_tested": 0,
    }
    assert table == {
        "every_seed": nothing | {"not_tested": 1},
        "some_seed": nothing | {"connected": 1},
        "no_seed": nothing | {"not_connected": 1, "not_connected_but_by_full_turns": 1},
    }


def test_goal_that_no_full_turn_reaches_is_counted_as_not_connected_only(
    script: ModuleType,
) -> None:
    facts = [{"scene_seed": 0, "prefix_connected": False, "prefix_connected_by_full_turns": False}]

    table = script.feasibility(facts, {0: (0, 2)})

    assert table["no_seed"]["not_connected"] == 1
    assert table["no_seed"]["not_connected_but_by_full_turns"] == 0
