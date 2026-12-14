"""Tests of the quality of stored paths and of the comparison of methods."""

from __future__ import annotations

import math

import numpy as np
import pytest

from movefree.bench.quality import (
    METRICS,
    NUMBERS,
    PathQuality,
    QualityError,
    by_stage,
    compare,
    executed_samples,
    mean_over_pairings,
    paired_seeds,
    path_quality,
    percentile_key,
    scene_of_class,
    statistics,
)
from movefree.bench.stored import StoredQuery
from movefree.optim import PathSpline, Trajectory
from movefree.planning import path_length

# A path of two joints: 0.3 rad along the first joint, then 0.4 rad along the second.
PATH = np.array([[0.0, 0.0], [0.3, 0.0], [0.3, 0.4]])
STEP = 0.01


def stored(path: np.ndarray | None = PATH, *, timed: bool = True) -> StoredQuery:
    """A stored query whose spline runs through the waypoints in 2 s."""
    trajectory = None
    if timed and path is not None:
        spline = PathSpline(parameters=np.linspace(0.0, 1.0, len(path)), knots=path)
        trajectory = Trajectory(spline, np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    return StoredQuery(path=path, trajectory=trajectory)


def record(query: StoredQuery, **changes: object) -> dict:
    """The record that the run wrote for a stored query."""
    return {
        "scene_seed": 7,
        "path_length": path_length(query.path),
        "waypoints": len(query.path),
        "duration": query.trajectory.duration,
        "planning_time": 0.25,
        "spline_time": 0.02,
        "time_parametrization_time": 0.005,
    } | changes


def quality(
    duration: float,
    tcp: float = 1.0,
    joint: float = 2.0,
    count: int = 16,
    planning: float = 0.01,
    postprocessing: float = 0.02,
) -> PathQuality:
    return PathQuality(
        duration=duration,
        tcp_length=tcp,
        joint_length=joint,
        waypoints=count,
        planning_time=planning,
        postprocessing_time=postprocessing,
    )


def test_numbers_of_a_query_are_the_arc_lengths_of_its_executed_motion() -> None:
    query = stored()
    samples = executed_samples(query, STEP)
    # The tool of a planar arm with one link of 1 m at the second joint, to keep it simple.
    tool = np.column_stack([np.cos(samples[:, 1]), np.sin(samples[:, 1]), samples[:, 0]])

    result = path_quality(record(query), query, samples, tool)

    # No joint moves more than the step of the judge between two samples.
    assert np.max(np.abs(np.diff(samples, axis=0))) <= STEP + 1e-12
    assert samples[0] == pytest.approx(PATH[0]) and samples[-1] == pytest.approx(PATH[-1])
    assert result.duration == query.trajectory.duration
    assert result.waypoints == 3
    # The motion along the spline, which bulges out of the corner of the waypoints: longer
    # than the straight segments between them.
    expected_joint = np.linalg.norm(np.diff(samples, axis=0), axis=1).sum()
    assert result.joint_length == pytest.approx(expected_joint, rel=1e-12)
    assert result.joint_length > path_length(PATH) + 1e-3
    expected_tool = np.linalg.norm(np.diff(tool, axis=0), axis=1).sum()
    assert result.tcp_length == pytest.approx(expected_tool)
    assert [result.value(metric) for metric in METRICS] == [
        result.duration,
        result.tcp_length,
        result.joint_length,
        3.0,
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    [("path_length", 0.71), ("waypoints", 4), ("duration", 1.5), ("duration", None)],
)
def test_a_stored_path_that_is_not_the_one_of_its_record_is_refused(
    key: str, value: object
) -> None:
    query = stored()
    samples = executed_samples(query, STEP)

    with pytest.raises(QualityError, match=f"scene 7: the stored path gives {key}"):
        path_quality(record(query, **{key: value}), query, samples, np.zeros((len(samples), 3)))


def test_a_solved_query_needs_a_stored_path_and_trajectory_and_fitting_samples() -> None:
    query = stored()
    samples = executed_samples(query, STEP)

    for missing in (stored(None), stored(timed=False)):
        with pytest.raises(QualityError, match="without a stored path and trajectory"):
            path_quality(record(query), missing, samples, np.zeros((len(samples), 3)))
    with pytest.raises(QualityError, match="tool positions of shape"):
        path_quality(record(query), query, samples, np.zeros((len(samples) - 1, 3)))
    with pytest.raises(QualityError, match="tool positions of shape"):
        path_quality(record(query), query, samples[:1], np.zeros((1, 3)))
    with pytest.raises(QualityError, match="no executed motion"):
        executed_samples(stored(timed=False), STEP)
    with pytest.raises(QualityError, match="not 'speed'"):
        quality(1.0).value("speed")


def test_statistics_are_the_median_and_a_high_percentile() -> None:
    values = [float(value) for value in range(1, 101)]

    result = statistics(values, 95.0)

    assert result == {
        "median": pytest.approx(50.5),
        "p95": pytest.approx(np.percentile(values, 95.0)),
    }
    assert percentile_key(99.5) == "p99.5"
    with pytest.raises(QualityError, match="at least one number"):
        statistics([], 95.0)
    for percentile in (50.0, 100.0):
        with pytest.raises(QualityError, match="must lie in"):
            statistics(values, percentile)


def test_methods_are_compared_on_the_scenes_that_all_of_them_solved() -> None:
    runs = {
        "rrt_connect": {1: quality(2.0), 2: quality(3.0), 3: quality(4.0), 9: quality(9.0)},
        "il": {1: quality(1.0), 3: quality(5.0)},
        "il_hybrid": {1: quality(1.0), 2: quality(1.5), 3: quality(5.0)},
    }

    result = compare(runs, 95.0)

    assert result["paired"] == 2 and result["seeds"] == [1, 3]
    assert result["methods"]["rrt_connect"]["duration"]["median"] == pytest.approx(3.0)
    assert result["methods"]["il"]["duration"]["median"] == pytest.approx(3.0)
    assert result["methods"]["il"]["waypoints"] == {"median": 16.0, "p95": 16.0}
    assert set(result["methods"]["il_hybrid"]) == set(NUMBERS)
    assert paired_seeds([{1: 0}, {2: 0}]) == []
    assert compare({"il": {1: quality(1.0)}, "rrt_connect": {}}, 95.0) == {
        "paired": 0,
        "seeds": [],
        "methods": {},
    }
    with pytest.raises(QualityError, match="at least one run"):
        paired_seeds([])


def test_pairings_are_averaged_without_those_that_have_no_paired_query() -> None:
    first = compare({"il": {1: quality(1.0), 2: quality(3.0)}}, 95.0)
    second = compare({"il": {1: quality(4.0)}}, 95.0)
    empty = compare({"il": {}}, 95.0)

    mean = mean_over_pairings([first, empty, second])

    assert mean["pairings"] == 2
    assert mean["paired"] == pytest.approx(1.5)
    assert mean["methods"]["il"]["duration"]["median"] == pytest.approx((2.0 + 4.0) / 2.0)
    assert mean_over_pairings([empty]) == {"pairings": 0, "paired": 0.0, "methods": {}}


def test_queries_are_split_by_the_stage_of_the_hybrid_in_the_order_of_the_stages() -> None:
    hybrid = {1: quality(1.0), 2: quality(5.0), 3: quality(2.0), 4: quality(6.0)}
    rrt = {seed: quality(2.0) for seed in hybrid}
    stages = {1: "fallback", 2: "repair", 3: "check", 4: "repair"}

    split = by_stage(hybrid, stages, {"rrt_connect": rrt}, [1, 2, 3, 4], 95.0)

    assert list(split) == ["check", "repair", "fallback"]
    assert split["repair"]["queries"] == 2
    assert split["repair"]["methods"]["il_hybrid"]["duration"]["median"] == pytest.approx(5.5)
    assert split["repair"]["methods"]["rrt_connect"]["duration"]["median"] == pytest.approx(2.0)
    # The end-to-end time of a stage: the median of the totals of its queries, not the
    # sum of the medians of their parts.
    slow = {
        5: quality(1.0, planning=3.0, postprocessing=0.0),
        6: quality(5.0, planning=0.0, postprocessing=0.0),
        7: quality(2.0, planning=1.0, postprocessing=0.0),
    }
    repaired = by_stage(
        slow, dict.fromkeys(slow, "repair"), {"rrt_connect": slow}, list(slow), 95.0
    )["repair"]["methods"]["il_hybrid"]
    assert repaired["end_to_end"]["median"] == pytest.approx(4.0)
    assert repaired["planning_time"]["median"] + repaired["duration"]["median"] == 3.0
    # A stage that no paired query reached is left out.
    assert list(by_stage(hybrid, stages, {"rrt_connect": rrt}, [3], 95.0)) == ["check"]
    for stage in (None, "sampling"):
        with pytest.raises(QualityError, match="not one of"):
            by_stage(hybrid, stages | {3: stage}, {"rrt_connect": rrt}, [3], 95.0)


def test_scene_of_a_class_falls_back_level_by_level_and_takes_the_lowest_seed() -> None:
    passages = {
        10: {"rrt_connect": "under", "il": "over", "il_hybrid": "under"},
        11: {"rrt_connect": "left", "il": "left", "il_hybrid": "left"},
        12: {"rrt_connect": "under", "il": "left", "il_hybrid": "over"},
        13: {"rrt_connect": "left", "il": "left", "il_hybrid": "left"},
    }
    asked = []

    def passages_of(seed: int) -> dict[str, str]:
        asked.append(seed)
        return passages[seed]

    levels = [["rrt_connect", "il", "il_hybrid"], ["rrt_connect", "il_hybrid"], ["rrt_connect"]]
    seeds = sorted(passages)

    assert scene_of_class(seeds, passages_of, "left", levels) == (11, 0)
    # The scan stops at the first scene that fits.
    assert asked == [10, 11]
    assert scene_of_class(seeds, passages_of, "under", levels) == (10, 1)
    assert scene_of_class(seeds, passages_of, "over", levels) is None
    assert scene_of_class(seeds, passages_of, "under", levels[:1]) is None
    for bad in ([], [[]]):
        with pytest.raises(QualityError, match="at least one level"):
            scene_of_class(seeds, passages_of, "left", bad)


def test_numbers_of_a_query_are_finite() -> None:
    query = stored()
    samples = executed_samples(query, STEP)
    result = path_quality(record(query), query, samples, np.zeros((len(samples), 3)))

    assert all(math.isfinite(result.value(metric)) for metric in NUMBERS)
    assert result.tcp_length == 0.0


def test_end_to_end_time_is_summed_per_query_before_its_statistics() -> None:
    query = stored()
    samples = executed_samples(query, STEP)
    tool = np.zeros((len(samples), 3))

    result = path_quality(record(query), query, samples, tool)

    # The planning time, the spline and the timing as the benchmark sums them, the duration.
    assert result.planning_time == 0.25
    assert result.postprocessing_time == pytest.approx(0.025)
    assert result.end_to_end == pytest.approx(0.25 + 0.025 + 2.0)
    assert result.value("end_to_end") == result.end_to_end
    # The median of the totals, not the sum of the medians of the parts: a slow plan
    # with a short motion, a fast plan with a long one and one in between.
    solved = {
        1: quality(1.0, planning=3.0, postprocessing=0.0),
        2: quality(5.0, planning=0.0, postprocessing=0.0),
        3: quality(2.0, planning=1.0, postprocessing=0.0),
    }
    numbers = compare({"il_hybrid": solved}, 95.0)["methods"]["il_hybrid"]
    assert numbers["end_to_end"]["median"] == pytest.approx(4.0)
    assert numbers["planning_time"]["median"] + numbers["duration"]["median"] == 3.0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("planning_time", None),
        ("spline_time", float("nan")),
        ("time_parametrization_time", -0.1),
        ("planning_time", True),
    ],
)
def test_a_record_without_its_times_is_refused(key: str, value: object) -> None:
    query = stored()
    samples = executed_samples(query, STEP)

    with pytest.raises(QualityError, match=key):
        path_quality(record(query, **{key: value}), query, samples, np.zeros((len(samples), 3)))
