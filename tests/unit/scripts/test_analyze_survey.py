"""Tests of the pure parts of scripts/analyze_survey.py on hand-made records."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import ModuleType

import pytest

from movefree.bench.survey import NO_SCENE, QueryRecord
from movefree.config import Interval, ObstacleConfig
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


RANGES = ObstacleConfig(
    thickness=(Interval(0.02, 0.10),),
    width=(Interval(0.2, 0.4), Interval(0.6, 0.7)),
    height=(Interval(0.5, 0.5),),
    yaw=(Interval(-0.5, 0.5),),
    path_fraction=(Interval(0.5, 0.5),),
    max_center_offset=0.5,
)


def test_box_sizes_are_compared_with_their_configured_ranges(script: ModuleType) -> None:
    facts = [
        {"obstacle_size": [0.02, 0.25, 0.5]},
        {"obstacle_size": [0.03, 0.30, 0.5]},
        {"obstacle_size": [0.05, 0.65, 0.5]},
        {"obstacle_size": [0.10, 0.70, 0.5]},
    ]

    sizes = script.box_size_distribution(facts, RANGES, 4)

    assert list(sizes) == ["thickness", "width", "height"]
    thickness = sizes["thickness"]
    assert thickness["configured"] == [{"min": 0.02, "max": 0.10}]
    assert thickness["configured_mean"] == pytest.approx(0.06)
    assert thickness["count"] == 4
    assert thickness["mean"] == pytest.approx(0.05)
    assert thickness["median"] == pytest.approx(0.04)
    assert (thickness["min"], thickness["max"]) == (0.02, 0.10)
    assert thickness["histogram"]["edges"] == pytest.approx([0.02, 0.04, 0.06, 0.08, 0.10])
    # The largest configured size belongs to the last bin.
    assert thickness["histogram"]["counts"] == [2, 1, 0, 1]
    assert thickness["histogram"]["fractions"] == [0.5, 0.25, 0.0, 0.25]
    # Two intervals are drawn from by their lengths: 2/3 around 0.3 and 1/3 around 0.65.
    assert sizes["width"]["configured_mean"] == pytest.approx((2 * 0.3 + 0.65) / 3)
    assert sizes["width"]["histogram"]["edges"] == pytest.approx([0.2, 0.325, 0.45, 0.575, 0.7])
    assert sizes["width"]["histogram"]["counts"] == [2, 0, 0, 2]
    # A fixed size: every interval has length zero.
    assert sizes["height"]["configured_mean"] == 0.5
    assert sizes["height"]["mean"] == 0.5
    json.dumps(sizes, allow_nan=False)


def test_box_size_outside_its_configured_range_is_an_error(script: ModuleType) -> None:
    facts = [{"obstacle_size": [0.05, 0.3, 0.5]}, {"obstacle_size": [0.11, 0.3, 0.5]}]

    with pytest.raises(script.AnalysisError, match="1 boxes have a thickness outside"):
        script.box_size_distribution(facts, RANGES, 2)


def test_box_sizes_of_no_scene_have_no_statistics(script: ModuleType) -> None:
    sizes = script.box_size_distribution([], RANGES, 2)

    assert sizes["thickness"]["count"] == 0
    assert sizes["thickness"]["mean"] is None
    assert sizes["thickness"]["histogram"]["counts"] == [0, 0]
    assert sizes["thickness"]["histogram"]["fractions"] == [0.0, 0.0]
    json.dumps(sizes, allow_nan=False)


def test_unsolved_scenes_are_listed_with_their_box_and_reachability(script: ModuleType) -> None:
    def facts_of(scene_seed: int, connected: bool | None) -> dict:
        return {
            "scene_seed": scene_seed,
            "prefix_connected": connected,
            "prefix_connected_by_full_turns": connected,
            "obstacle_size": [0.1, 0.5, 0.6],
            "path_fraction": 0.25,
            "relative_yaw": -0.6,
            "nearest_obstacle_distance": 0.4,
            "start_obstacle_clearance": 0.02,
        }

    listed = script.unsolved_scene_list([facts_of(0, True)])

    # Only what the metrics list; the clearance stays in the facts of the scene.
    assert listed == [
        {
            "scene_seed": 0,
            "prefix_connected": True,
            "prefix_connected_by_full_turns": True,
            "obstacle_size": [0.1, 0.5, 0.6],
            "path_fraction": 0.25,
            "relative_yaw": -0.6,
            "nearest_obstacle_distance": 0.4,
        }
    ]
