"""Tests of the mean of two expert paths: judged, and summarized within and across classes."""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.evaluation import path_is_valid
from movefree.config import CollisionConfig, RobotConfig
from movefree.learning import (
    END_TOLERANCE,
    PASSAGE_NAMES,
    DatasetError,
    PairOutcome,
    PathDiagnosis,
    TrainingData,
    average_pairs,
    base_position_of,
    diagnose_path,
    path_distances,
    rebuild_scene,
    summarize_pairs,
    wilson_interval,
)

EVALUATION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
EDGES = (-0.04, -0.02, -0.01, 0.0, 0.005)
FREE = PathDiagnosis((), 0.05, False, 0.0)
THROUGH = PathDiagnosis(("obstacle",), -0.04, True, 0.3)
GRAZING = PathDiagnosis(("obstacle",), 0.004, False, 0.1)


def test_two_paths_are_as_far_apart_as_their_most_distant_waypoints() -> None:
    first = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    second = np.array([[0.0, 0.0], [1.0, -2.0], [2.5, 0.0]])
    # Waypoint 1 differs by 3 in one joint; waypoint 2 by 0.5.
    assert path_distances(first, second) == (3.0, 3.0)
    third = np.array([[0.0, 0.0], [4.0, 5.0], [2.0, 0.0]])
    # By 3 and by 4 in the two joints of one waypoint: 4 in a joint, 5 in joint space.
    joint, waypoint = path_distances(first, third)
    assert (joint, waypoint) == (4.0, pytest.approx(5.0))
    assert path_distances(first, first) == (0.0, 0.0)
    assert path_distances(third, first) == path_distances(first, third)

    for other in (first[:2], first[:, :1], first[None]):
        with pytest.raises(ValueError, match="two paths of one shape"):
            path_distances(first, other)


def test_every_pair_of_paths_of_a_scene_is_averaged_and_its_mean_is_judged(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    base = base_position_of(arm3, fixtures_root)

    outcomes = average_pairs(paths, arm3, EVALUATION, fixtures_root)

    # Every pair of the stored paths of a scene, once, ordered by scene and seeds.
    expected = [
        (int(seed), pair)
        for seed in np.unique(paths.scene_seeds)
        for pair in itertools.combinations(
            (int(p) for p in paths.planner_seeds[paths.scene_seeds == seed]), 2
        )
    ]
    assert [(pair.scene_seed, pair.planner_seeds) for pair in outcomes] == expected
    assert len(expected) >= len(np.unique(paths.scene_seeds))
    for pair in outcomes:
        rows = [
            int(
                np.flatnonzero((paths.scene_seeds == pair.scene_seed) & (paths.planner_seeds == p))[
                    0
                ]
            )
            for p in pair.planner_seeds
        ]
        first, second = paths.targets[rows[0]], paths.targets[rows[1]]
        scene = rebuild_scene(paths.inputs[rows[0]], base, arm3, EVALUATION, fixtures_root)
        mean = (first + second) / 2.0
        # The mean keeps the ends of its paths bit for bit, and is judged as a model's path is.
        assert np.array_equal(mean[0], first[0]) and np.array_equal(mean[-1], first[-1])
        assert pair.valid == path_is_valid(mean, first[0], first[-1], scene.checker, END_TOLERANCE)
        assert pair.diagnosis == diagnose_path(mean, scene)
        assert pair.valid == (pair.diagnosis.reasons == ())
        assert pair.classes == tuple(PASSAGE_NAMES[paths.passages[row][0]] for row in rows)
        assert pair.same_class == (pair.classes[0] == pair.classes[1])
        assert pair.group == (
            pair.classes[0] if pair.same_class else "+".join(sorted(pair.classes))
        )
        assert (pair.largest_joint_difference, pair.largest_waypoint_distance) == path_distances(
            first, second
        )
        assert 0.0 <= pair.largest_joint_difference <= pair.largest_waypoint_distance


def test_mean_of_a_path_with_itself_is_that_path_and_a_straight_mean_fails_at_the_box(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    row = 0
    twice = np.array([row, row])
    doubled = dataclasses.replace(
        paths,
        inputs=paths.inputs[twice],
        targets=paths.targets[twice],
        passages=paths.passages[twice],
        scene_seeds=paths.scene_seeds[twice],
        planner_seeds=np.array([0, 1]),
    )

    (same,) = average_pairs(doubled, arm3, EVALUATION, fixtures_root)

    # The mean of an expert path with itself is that path: valid, of one class, no distance.
    assert same.valid and same.same_class and same.diagnosis.reasons == ()
    assert (same.largest_joint_difference, same.largest_waypoint_distance) == (0.0, 0.0)
    assert same.group == PASSAGE_NAMES[paths.passages[row][0]]
    # Two straight motions from start to goal: their mean is the straight motion, which
    # passes through the box of every scene of the generator.
    straight = np.linspace(paths.targets[row, 0], paths.targets[row, -1], paths.targets.shape[1])
    straight[0], straight[-1] = paths.targets[row, 0], paths.targets[row, -1]
    blocked = dataclasses.replace(doubled, targets=np.array([straight, straight]))
    (through,) = average_pairs(blocked, arm3, EVALUATION, fixtures_root)
    assert not through.valid
    assert through.diagnosis.reasons == ("obstacle",)


def test_scene_with_one_path_has_no_pair_and_paths_of_two_inputs_are_refused(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths

    def keep(rows: np.ndarray, **changes: np.ndarray) -> object:
        fields = ("inputs", "targets", "passages", "scene_seeds", "planner_seeds")
        kept = {name: getattr(paths, name)[rows].copy() for name in fields}
        return dataclasses.replace(paths, **(kept | changes))

    first_of_each = np.flatnonzero(paths.planner_seeds == 0)
    assert average_pairs(keep(first_of_each), arm3, EVALUATION, fixtures_root) == []

    two = np.flatnonzero(paths.scene_seeds == paths.scene_seeds[0])[:2]
    inputs = paths.inputs[two].copy()
    inputs[1, -1] += 1.0
    with pytest.raises(DatasetError, match="do not have one input"):
        average_pairs(keep(two, inputs=inputs), arm3, EVALUATION, fixtures_root)


def pair(
    scene_seed: int,
    classes: tuple[str, str],
    diagnosis: PathDiagnosis,
    distance: float,
    seeds: tuple[int, int] = (0, 1),
) -> PairOutcome:
    return PairOutcome(
        scene_seed=scene_seed,
        planner_seeds=seeds,
        classes=classes,
        valid=not diagnosis.reasons,
        diagnosis=diagnosis,
        largest_joint_difference=distance,
        largest_waypoint_distance=2.0 * distance,
    )


def test_pairs_are_summarized_within_a_class_and_across_classes() -> None:
    outcomes = [
        # Scene 1: three paths on the left, all means valid.
        pair(1, ("left", "left"), FREE, 0.1, (0, 1)),
        pair(1, ("left", "left"), FREE, 0.2, (0, 2)),
        pair(1, ("left", "left"), FREE, 0.3, (1, 2)),
        # Scene 2: two on the left whose mean grazes the box, and one on the right.
        pair(2, ("left", "left"), GRAZING, 0.6, (0, 1)),
        pair(2, ("left", "right"), THROUGH, 2.0, (0, 2)),
        pair(2, ("right", "left"), THROUGH, 2.2, (2, 3)),
        # Scene 3: over and over.
        pair(3, ("over", "over"), FREE, 0.4),
        # Scene 4: over and left, and their mean happens to be free.
        pair(4, ("over", "left"), FREE, 1.0),
    ]

    summary = summarize_pairs(outcomes, 0.95, EDGES, 0.01)

    assert json.loads(json.dumps(summary)) == summary
    within, across = summary["within_class"], summary["across_classes"]
    assert sorted(within["by_class"]) == ["left", "over"]
    # Two classes in either order are one pair of classes.
    assert sorted(across["by_class"]) == ["left+over", "left+right"]
    everything = within["all"]
    assert (everything["pairs"], everything["scenes"]) == (5, 3)
    assert everything["valid"]["count"] == 4 and everything["valid"]["total"] == 5
    assert everything["valid"]["rate"] == pytest.approx(0.8)
    # The cases of the interval are scenes, not pairs, and fewer than the scenes when the
    # scenes have unequal numbers of pairs: 3, 1 and 1 pairs weigh like 25 / 11 scenes.
    assert everything["valid"]["effective_scenes"] == pytest.approx(25.0 / 11.0)
    assert everything["valid"]["interval"] == pytest.approx(wilson_interval(0.8, 2, 0.95))
    # Every scene once: 1, 0 and 1, with the interval for the three scenes.
    per_scene = everything["valid_share_per_scene"]
    assert per_scene["rate"] == pytest.approx(2.0 / 3.0)
    assert per_scene["scenes"] == 3
    assert per_scene["interval"] == pytest.approx(wilson_interval(2.0 / 3.0, 3, 0.95))
    left = within["by_class"]["left"]
    assert (left["pairs"], left["scenes"], left["valid"]["count"]) == (4, 2, 3)
    assert left["valid"]["effective_scenes"] == pytest.approx(16.0 / 10.0)
    assert left["valid"]["interval"] == pytest.approx(wilson_interval(0.75, 1, 0.95))
    assert left["valid_share_per_scene"]["rate"] == pytest.approx(0.5)
    # The mean that fails: at the box, without a link through it, not touching.
    failures = left["failures"]
    assert (failures["paths"], failures["failed"]) == (4, 1)
    assert failures["by_reason"]["obstacle"] == 1
    assert failures["obstacle"]["link_through_obstacle"] == 0
    assert failures["obstacle"]["without_a_link_through"]["not_touching"] == 1
    distances = left["largest_joint_difference_rad"]
    assert (distances["all"]["min"], distances["all"]["max"]) == (0.1, 0.6)
    assert distances["valid_mean"]["max"] == 0.3
    assert distances["failed_mean"]["median"] == 0.6
    assert left["largest_waypoint_distance_rad"]["all"]["max"] == pytest.approx(1.2)
    # Across classes: three pairs in two scenes, one of them valid.
    assert (across["all"]["pairs"], across["all"]["scenes"]) == (3, 2)
    assert across["all"]["valid"]["count"] == 1
    both = across["by_class"]["left+right"]
    assert both["valid"]["rate"] == 0.0
    assert both["valid"]["interval"] == pytest.approx(wilson_interval(0.0, 1, 0.95))
    assert both["failures"]["obstacle"]["link_through_obstacle"] == 2
    assert both["largest_joint_difference_rad"]["valid_mean"] is None
    assert across["by_class"]["left+over"]["largest_joint_difference_rad"]["failed_mean"] is None


def test_summary_without_pairs_of_a_kind_has_empty_groups() -> None:
    summary = summarize_pairs([pair(1, ("left", "left"), FREE, 0.1)], 0.95, EDGES, 0.01)

    empty = summary["across_classes"]
    assert empty["by_class"] == {}
    assert (empty["all"]["pairs"], empty["all"]["scenes"]) == (0, 0)
    assert empty["all"]["valid"] == {
        "count": 0,
        "total": 0,
        "rate": None,
        "scenes": 0,
        "effective_scenes": None,
        "interval": None,
    }
    assert empty["all"]["valid_share_per_scene"] == {"rate": None, "scenes": 0, "interval": None}
    assert empty["all"]["largest_joint_difference_rad"]["all"] is None
    assert list(summary) == ["within_class", "across_classes"]
    # One pair in one scene: one case, whichever way the scenes are counted.
    single = summary["within_class"]["all"]
    assert single["valid"]["effective_scenes"] == 1.0
    assert single["valid"]["interval"] == single["valid_share_per_scene"]["interval"]
