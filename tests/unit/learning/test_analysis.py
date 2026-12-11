"""Tests of the analysis of the paths of a model: failure reasons and rates with intervals."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from movefree.bench.evaluation import path_is_valid
from movefree.config import CollisionConfig, RobotConfig
from movefree.learning import (
    END_TOLERANCE,
    REASONS,
    DatasetError,
    ExpertPaths,
    PathDiagnosis,
    RebuiltScene,
    SceneOutcome,
    TrainingData,
    ValidationReport,
    base_position_of,
    diagnose_path,
    paths_of_scenes,
    rate_with_interval,
    rebuild_scene,
    selection_and_held_out,
    split_of_scenes,
    summarize_failures,
    summarize_rates,
    wilson_interval,
)
from movefree.scenes import encoding_size

EVALUATION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
DOF = 3
WAYPOINTS = 10


def scene_of(x: np.ndarray, arm3: RobotConfig, root: Path) -> RebuiltScene:
    return rebuild_scene(x, base_position_of(arm3, root), arm3, EVALUATION, root)


def empty_scene(arm3: RobotConfig, root: Path) -> RebuiltScene:
    """The test arm with the floor and no box."""
    return scene_of(np.zeros(encoding_size(DOF)), arm3, root)


def through(*waypoints: list[float]) -> np.ndarray:
    """A path from the zero configuration through some waypoints and back."""
    return np.array([[0.0] * DOF, *waypoints, [0.0] * DOF])


def test_reasons_are_named_in_a_fixed_order() -> None:
    assert REASONS == ("not_finite", "joint_limits", "obstacle", "floor", "robot")


def test_path_of_the_expert_has_no_reason_to_fail(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    for x, target in zip(paths.inputs, paths.targets, strict=True):
        diagnosis = diagnose_path(target, scene_of(x, arm3, fixtures_root))

        assert diagnosis.reasons == ()
        # The expert kept 0.02 m; rounding of the resampled target aside.
        assert diagnosis.obstacle_clearance >= 0.02 - 1e-6
        assert not diagnosis.link_through_obstacle
        assert diagnosis.blocked_share == 0.0


def test_straight_motion_fails_at_the_box_and_goes_through_it(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    inputs = np.unique(arm3_training_data.train.paths.inputs, axis=0)
    through_the_box = 0
    for x in inputs:
        straight = np.linspace(x[:DOF], x[DOF : 2 * DOF], WAYPOINTS)

        diagnosis = diagnose_path(straight, scene_of(x, arm3, fixtures_root))

        # The box of a scene is placed on the tool position of this motion.
        assert diagnosis.reasons == ("obstacle",)
        assert diagnosis.obstacle_clearance < 0.0
        assert 0.0 < diagnosis.blocked_share < 1.0
        through_the_box += diagnosis.link_through_obstacle
    # In most scenes a link passes through the box, not only its rounded end.
    assert through_the_box > len(inputs) / 2


def test_share_of_a_path_that_is_blocked_counts_what_is_closer_than_the_margin(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    x, target = paths.inputs[0], paths.targets[0]
    # The path of the expert keeps 0.02 m. A checker with a margin of 0.05 m finds part
    # of it too close, although it touches nothing.
    wide = CollisionConfig(max_joint_step=0.01, safety_margin=0.05, clearance_cutoff=1.0)
    scene = rebuild_scene(x, base_position_of(arm3, fixtures_root), arm3, wide, fixtures_root)

    diagnosis = diagnose_path(target, scene)

    assert diagnosis.reasons == ("obstacle",)
    assert 0.0 <= diagnosis.obstacle_clearance < 0.05
    assert not diagnosis.link_through_obstacle
    samples = scene.checker.path_configurations(target)
    closer = [scene.checker.obstacle_clearance(q) < 0.05 for q in samples]
    assert diagnosis.blocked_share == pytest.approx(np.mean(closer))
    assert 0.0 < diagnosis.blocked_share < 1.0


def test_floor_and_the_robot_itself_are_told_apart_from_the_box(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    scene = empty_scene(arm3, fixtures_root)

    # The arm points down through the floor, without a box in the scene.
    down = diagnose_path(through([0.0, math.pi / 2, 0.0]), scene)
    assert down.reasons == ("floor",)
    # Without an obstacle the distance to the obstacles is the cutoff of the checker.
    assert down.obstacle_clearance == EVALUATION.clearance_cutoff
    assert down.blocked_share == 0.0
    # The last link folded back onto the first one.
    folded = diagnose_path(through([0.0, 0.0, 3.0]), scene)
    assert folded.reasons == ("robot",)
    # Both in one path: a path can have several reasons, in the order of REASONS.
    both = diagnose_path(through([0.0, math.pi / 2, 0.0], [0.0, 0.0, 3.0]), scene)
    assert both.reasons == ("floor", "robot")
    assert diagnose_path(through([0.5, 0.2, 0.1]), scene).reasons == ()


def test_path_outside_the_limits_or_not_finite_is_named_without_being_sampled(
    arm3: RobotConfig, fixtures_root: Path
) -> None:
    scene = empty_scene(arm3, fixtures_root)

    # 1e7 rad would be a billion samples; the diagnosis must come at once.
    outside = diagnose_path(through([1e7, 0.0, 0.0]), scene)
    not_finite = diagnose_path(through([0.0, np.nan, 0.0]), scene)

    assert outside == PathDiagnosis(("joint_limits",), None, False, None)
    assert not_finite == PathDiagnosis(("not_finite",), None, False, None)
    # Just outside the limit of joint_1, 3 rad.
    assert diagnose_path(through([3.0 + 1e-9, 0.0, 0.0]), scene).reasons == ("joint_limits",)
    assert diagnose_path(through([3.0, 0.0, 0.0]), scene).reasons == ()


def test_path_has_a_reason_exactly_when_the_judge_refuses_it(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    rng = np.random.default_rng(3)
    verdicts = []
    for x, target in zip(paths.inputs, paths.targets, strict=True):
        scene = scene_of(x, arm3, fixtures_root)
        candidates = [
            target,
            np.linspace(x[:DOF], x[DOF : 2 * DOF], WAYPOINTS),
            # The path of the expert with noise on its inner waypoints, small and large.
            *(
                target + np.pad(rng.normal(0.0, scale, (WAYPOINTS - 2, DOF)), ((1, 1), (0, 0)))
                for scale in (0.02, 0.3, 1.5)
            ),
        ]
        for path in candidates:
            valid = path_is_valid(path, x[:DOF], x[DOF : 2 * DOF], scene.checker, END_TOLERANCE)
            assert bool(diagnose_path(path, scene).reasons) == (not valid)
            verdicts.append(valid)
    # Both verdicts occur often enough for the comparison to mean something.
    assert 0.2 < np.mean(verdicts) < 0.8


def diagnosis(
    *reasons: str,
    clearance: float | None = 0.5,
    through_box: bool = False,
    share: float | None = 0.0,
) -> PathDiagnosis:
    return PathDiagnosis(reasons, clearance, through_box, share)


DIAGNOSES = [
    diagnosis(),
    diagnosis(),
    # Through the middle: a link passes through the box, a third of the path is blocked.
    diagnosis("obstacle", clearance=-0.04, through_box=True, share=0.3),
    diagnosis("obstacle", clearance=-0.04, through_box=True, share=0.5),
    # Into the box, without a link through it.
    diagnosis("obstacle", clearance=-0.015, share=0.1),
    # A near miss: closer than the margin of 0.01 m, but not touching.
    diagnosis("obstacle", clearance=0.004, share=0.02),
    diagnosis("obstacle", "floor", clearance=0.0, share=0.04),
    diagnosis("floor"),
    diagnosis("joint_limits", clearance=None, share=None),
]
EDGES = (-0.04, -0.02, -0.01, 0.0, 0.005)


def test_failures_are_counted_by_reason_and_by_the_distance_to_the_box() -> None:
    summary = summarize_failures(DIAGNOSES, EDGES, safety_margin=0.01)

    assert (summary["paths"], summary["failed"]) == (9, 7)
    # A path with two reasons counts for both; the combinations count every path once.
    assert summary["by_reason"] == {
        "not_finite": 0,
        "joint_limits": 1,
        "obstacle": 5,
        "floor": 2,
        "robot": 0,
    }
    assert summary["by_reasons"] == {
        "floor": 1,
        "joint_limits": 1,
        "obstacle": 4,
        "obstacle+floor": 1,
    }
    assert sum(summary["by_reasons"].values()) == summary["failed"]
    obstacle = summary["obstacle"]
    # Two of the five have a link through the box. Their distance, minus the radius of
    # the link, is a lower bound and no measurement: they are counted, and left out of
    # the bins and the quartiles.
    assert (obstacle["paths"], obstacle["link_through_obstacle"]) == (5, 2)
    measured = obstacle["without_a_link_through"]
    assert measured["paths"] == 3
    # At 0.004 m and at exactly 0: closer than the margin without a penetration.
    assert measured["not_touching"] == 2
    assert measured["smallest_distance_m"] == {
        "min": -0.015,
        "p25": -0.0075,
        "median": 0.0,
        "p75": 0.002,
        "max": 0.004,
    }
    # An edge belongs to the bin above it; the last bin ends at the safety margin.
    assert measured["smallest_distance_bins"] == [
        {"from": None, "below": -0.04, "paths": 0},
        {"from": -0.04, "below": -0.02, "paths": 0},
        {"from": -0.02, "below": -0.01, "paths": 1},
        {"from": -0.01, "below": 0.0, "paths": 0},
        {"from": 0.0, "below": 0.005, "paths": 2},
        {"from": 0.005, "below": 0.01, "paths": 0},
    ]
    assert sum(entry["paths"] for entry in measured["smallest_distance_bins"]) == 3
    # The share of the path is over all five.
    assert obstacle["share_of_path_closer_than_the_margin"]["median"] == 0.1
    assert json.loads(json.dumps(summary)) == summary


def test_summary_without_a_failure_at_the_box_has_no_distances() -> None:
    summary = summarize_failures([diagnosis(), diagnosis("floor")], EDGES, safety_margin=0.01)

    assert summary["by_reasons"] == {"floor": 1}
    assert summary["obstacle"]["paths"] == 0
    measured = summary["obstacle"]["without_a_link_through"]
    assert measured["paths"] == 0
    assert measured["smallest_distance_m"] is None
    assert summary["obstacle"]["share_of_path_closer_than_the_margin"] is None
    assert all(entry["paths"] == 0 for entry in measured["smallest_distance_bins"])
    with pytest.raises(ValueError, match="must ascend"):
        summarize_failures(DIAGNOSES, (0.0, -0.01), safety_margin=0.01)
    with pytest.raises(ValueError, match="must end below the safety margin"):
        summarize_failures(DIAGNOSES, (0.0, 0.01), safety_margin=0.01)
    with pytest.raises(ValueError, match="must end below the safety margin"):
        summarize_failures(DIAGNOSES, (), safety_margin=0.01)


def test_rate_comes_with_its_wilson_interval() -> None:
    assert rate_with_interval(11, 100, 0.95) == {
        "count": 11,
        "total": 100,
        "rate": 0.11,
        "interval": list(wilson_interval(0.11, 100, 0.95)),
    }
    assert rate_with_interval(0, 0, 0.95) == {
        "count": 0,
        "total": 0,
        "rate": None,
        "interval": None,
    }


def outcome(seed: int, samples: list[tuple[str, bool]], expert: tuple[str, ...]) -> SceneOutcome:
    covered = {name for name, success in samples if success} & set(expert)
    return SceneOutcome(
        scene_seed=seed,
        sample_success=tuple(success for _, success in samples),
        sample_classes=tuple(name for name, _ in samples),
        expert_classes=tuple(sorted(expert)),
        covered_classes=tuple(sorted(covered)),
        length_ratio_same_class=1.1 if covered else None,
        length_ratio_shortest=1.2 if any(success for _, success in samples) else None,
    )


# Six scenes, two samples each: three where the expert found one class, two with two
# classes and one with three.
REPORT = ValidationReport(
    requested_samples=2,
    scenes=(
        outcome(0, [("left", True), ("left", True)], ("left",)),
        outcome(1, [("left", True), ("right", False)], ("left",)),
        outcome(2, [("over", False), ("over", False)], ("over",)),
        outcome(3, [("left", True), ("over", False)], ("left", "right")),
        outcome(4, [("over", False), ("over", False)], ("left", "right")),
        outcome(5, [("under", False), ("left", False)], ("left", "over", "under")),
    ),
)


def test_rates_of_a_pass_are_reported_with_intervals_and_by_the_classes_of_the_expert() -> None:
    summary = summarize_rates(REPORT, 0.95)

    assert (summary["scenes"], summary["requested_samples"]) == (6, 2)
    assert summary["any_of_n_success"] == rate_with_interval(3, 6, 0.95)
    # Shares per scene 1, 0.5, 0, 0.5, 0, 0: a mean, with the scenes as the cases.
    assert summary["per_sample_success"] == {
        "rate": pytest.approx(1 / 3),
        "scenes": 6,
        "interval": [pytest.approx(v) for v in wilson_interval(1 / 3, 6, 0.95)],
    }
    assert summary["class_coverage"]["rate"] == pytest.approx((1 + 1 + 0 + 0.5 + 0 + 0) / 6)
    # One class against two or more, and every number of classes that occurs.
    assert summary["by_expert_classes"] == {
        "1": rate_with_interval(2, 3, 0.95),
        "2": rate_with_interval(1, 2, 0.95),
        "2_or_more": rate_with_interval(1, 3, 0.95),
        "3": rate_with_interval(0, 1, 0.95),
    }
    # Per class: the scenes of the expert that are covered, and the samples that succeed.
    # Five samples go left, in four scenes; the interval is that of four cases, since the
    # two samples of scene 0 are not independent.
    assert summary["classes"]["left"] == {
        "coverage": rate_with_interval(3, 5, 0.95),
        "sample_success": {
            "count": 4,
            "total": 5,
            "scenes": 4,
            "rate": 0.8,
            "interval": list(wilson_interval(0.8, 4, 0.95)),
        },
    }
    assert summary["classes"]["left"]["sample_success"]["interval"] != list(
        wilson_interval(0.8, 5, 0.95)
    )
    assert summary["classes"]["under"] == {
        "coverage": rate_with_interval(0, 1, 0.95),
        "sample_success": {
            "count": 0,
            "total": 1,
            "scenes": 1,
            "rate": 0.0,
            "interval": list(wilson_interval(0.0, 1, 0.95)),
        },
    }
    assert summary["classes"]["right"]["coverage"] == rate_with_interval(0, 2, 0.95)
    assert summary["length_ratio_same_class"]["scenes"] == 3
    # Plain data that a JSON file can hold.
    assert json.loads(json.dumps(summary))["scenes"] == 6
    # A wider level gives wider intervals around the same rates.
    wider = summarize_rates(REPORT, 0.99)
    assert wider["any_of_n_success"]["rate"] == summary["any_of_n_success"]["rate"]
    assert wider["any_of_n_success"]["interval"][0] < summary["any_of_n_success"]["interval"][0]


def test_rates_without_a_scene_of_several_classes_report_an_empty_group() -> None:
    summary = summarize_rates(ValidationReport(2, REPORT.scenes[:3]), 0.95)

    assert summary["by_expert_classes"] == {
        "1": rate_with_interval(2, 3, 0.95),
        "2_or_more": rate_with_interval(0, 0, 0.95),
    }


def test_paths_of_some_scenes_are_kept_in_their_order(arm3_training_data: TrainingData) -> None:
    paths = arm3_training_data.train.paths
    expert = ExpertPaths(
        inputs=paths.inputs,
        passages=paths.passages,
        scene_seeds=paths.scene_seeds,
        planner_seeds=paths.planner_seeds,
        lengths=np.arange(len(paths.scene_seeds), dtype=float),
        dataset_version=paths.dataset_version,
    )

    kept = paths_of_scenes(expert, [7, 2, 99])

    rows = np.flatnonzero(np.isin(paths.scene_seeds, [2, 7]))
    assert kept.scene_seeds.tolist() == paths.scene_seeds[rows].tolist()
    assert sorted(set(kept.scene_seeds.tolist())) == [2, 7]
    assert kept.lengths.tolist() == rows.astype(float).tolist()
    assert np.array_equal(kept.inputs, paths.inputs[rows])
    assert np.array_equal(kept.passages, paths.passages[rows])
    assert np.array_equal(kept.planner_seeds, paths.planner_seeds[rows])
    assert kept.dataset_version == paths.dataset_version


def test_validation_scenes_are_divided_into_those_of_the_selection_and_the_held_out_ones(
    arm3_training_data: TrainingData,
) -> None:
    expert = expert_of(arm3_training_data)
    seeds = np.unique(expert.scene_seeds)

    selection, held_out = selection_and_held_out(expert, 3)

    # The three scenes with the lowest seeds, with all their paths, and the others: every
    # scene on one side, none on both.
    assert np.unique(selection.scene_seeds).tolist() == seeds[:3].tolist()
    assert np.unique(held_out.scene_seeds).tolist() == seeds[3:].tolist()
    assert len(selection.scene_seeds) + len(held_out.scene_seeds) == len(expert.scene_seeds)
    rows = np.isin(expert.scene_seeds, seeds[:3])
    assert np.array_equal(selection.inputs, expert.inputs[rows])
    assert np.array_equal(held_out.planner_seeds, expert.planner_seeds[~rows])
    # At least one scene on each side.
    one, rest = selection_and_held_out(expert, len(seeds) - 1)
    assert np.unique(rest.scene_seeds).tolist() == [int(seeds[-1])]
    for scenes in (0, len(seeds), len(seeds) + 1):
        with pytest.raises(DatasetError, match="leave none of the"):
            selection_and_held_out(expert, scenes)
    # The targets of a split are divided by the same seeds.
    paths = arm3_training_data.train.paths
    kept = split_of_scenes(paths, seeds[3:])
    assert np.unique(kept.scene_seeds).tolist() == seeds[3:].tolist()
    assert np.array_equal(kept.targets, paths.targets[np.isin(paths.scene_seeds, seeds[3:])])
    assert kept.dataset_version == paths.dataset_version


def expert_of(data: TrainingData) -> ExpertPaths:
    """The training paths of the fixture as the stored paths of an expert."""
    paths = data.train.paths
    return ExpertPaths(
        inputs=paths.inputs,
        passages=paths.passages,
        scene_seeds=paths.scene_seeds,
        planner_seeds=paths.planner_seeds,
        lengths=np.ones(len(paths.scene_seeds)),
        dataset_version=paths.dataset_version,
    )
