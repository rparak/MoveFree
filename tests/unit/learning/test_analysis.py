"""Tests of the analysis of the paths of a model: failure reasons and rates with intervals."""

from __future__ import annotations

import itertools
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
    STRAIGHT_MOTION_DEVIATION,
    AnalysisError,
    DatasetError,
    ExpertPaths,
    ObstacleOfAnotherScene,
    PathDiagnosis,
    RebuiltScene,
    SceneOutcome,
    TrainingData,
    ValidationReport,
    Validator,
    analysis,
    base_position_of,
    check_inputs,
    diagnose_path,
    paths_of_scenes,
    paths_through_the_obstacle,
    rate_with_interval,
    rebuild_scene,
    sample_deviations,
    selection_and_held_out,
    split_of_scenes,
    straight_line_deviation,
    summarize_candidates,
    summarize_deviations,
    summarize_failures,
    summarize_obstacle_exchange,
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


def test_deviation_is_the_largest_distance_from_the_straight_segment_between_the_ends() -> None:
    # From (0, 0) to (4, 0) over (1, 3) and (3, -1): 3 away at the most.
    path = np.array([[0.0, 0.0], [1.0, 3.0], [3.0, -1.0], [4.0, 0.0]])
    assert straight_line_deviation(path) == pytest.approx(3.0)
    assert straight_line_deviation(np.linspace([0.0, 1.0, 2.0], [3.0, -1.0, 0.5], 9)) == (
        pytest.approx(0.0, abs=1e-12)
    )
    # Past the goal the nearest point of the segment is the goal itself, not the line.
    overshoot = np.array([[0.0, 0.0], [6.0, 0.0], [4.0, 0.0]])
    assert straight_line_deviation(overshoot) == pytest.approx(2.0)
    behind = np.array([[0.0, 0.0], [-3.0, 4.0], [4.0, 0.0]])
    assert straight_line_deviation(behind) == pytest.approx(5.0)
    # A path that returns to its start: the distance from that one point.
    loop = np.array([[1.0, 1.0], [1.0, 4.0], [1.0, 1.0]])
    assert straight_line_deviation(loop) == pytest.approx(3.0)
    # The same in any number of joints, and whatever the direction of the motion.
    in_six = np.zeros((3, 6))
    in_six[2] = 2.0
    in_six[1] = [1.0, 1.0, 1.0, 1.0, 1.0, 3.0]
    assert straight_line_deviation(in_six) == pytest.approx(straight_line_deviation(in_six[::-1]))
    assert straight_line_deviation(in_six) > 0.0


@pytest.mark.parametrize(
    ("start", "goal"),
    [
        # start + (goal - start) is not the goal in floating point: -0.8999999999999999.
        ([-2.0], [-0.9]),
        ([0.1, 0.2, 0.3], [0.7, -0.4, 1.1]),
        # The first training scene of the test arm on the development machine, where its
        # two dot products are rounded alike. A test with this path failed on the Linux
        # runners of CI, which is consistent with a different rounding there.
        (
            [0.8217701239287258, -0.8255332155903242, -1.8361059042552212],
            [-2.9008341868288254, 0.533175598000681, 1.6510223091108869],
        ),
    ],
)
def test_ends_of_a_path_have_no_distance_from_the_segment_between_them(
    start: list[float], goal: list[float]
) -> None:
    # Exactly zero, not what rounding leaves: the check for an expert path that does not
    # leave the straight motion compares with zero.
    at_the_start = np.array([start, start, start, goal])
    at_the_goal = np.array([start, goal, goal, goal])
    assert straight_line_deviation(at_the_start) == 0.0
    assert straight_line_deviation(at_the_goal) == 0.0
    assert straight_line_deviation(np.array([start, goal])) == 0.0
    assert straight_line_deviation(np.array([start])) == 0.0
    # A waypoint that is not on the segment is measured as before: behind the start, where
    # the start is the nearest point of the segment.
    behind = np.array([start, np.subtract(start, 0.5), goal])
    assert straight_line_deviation(behind) == pytest.approx(0.5 * np.sqrt(len(start)))


def test_end_that_is_not_finite_gives_no_deviation_of_zero() -> None:
    # Equal to an infinite end is not the same as lying on the segment.
    with np.errstate(invalid="ignore"):
        for path in ([[0.0, 0.0], [np.inf, 1.0]], [[0.0, 0.0], [0.0, 0.0], [np.inf, 1.0]]):
            assert np.isnan(straight_line_deviation(np.array(path)))
        assert np.isnan(straight_line_deviation(np.array([[0.0, 0.0], [np.nan, 1.0], [2.0, 0.0]])))


class FirstStored:
    """A model that returns the first stored path of a scene, scaled about the straight motion."""

    def __init__(self, data: TrainingData, scale: float = 1.0) -> None:
        self.paths = data.train.paths
        self.scale = scale

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        row = int(np.flatnonzero((self.paths.inputs == x).all(axis=1))[0])
        path = self.paths.targets[row]
        straight = np.linspace(path[0], path[-1], len(path))
        return (straight + self.scale * (path - straight))[None]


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


def expert_and_validator(
    data: TrainingData, arm3: RobotConfig, root: Path
) -> tuple[ExpertPaths, Validator]:
    paths = data.train.paths
    expert = ExpertPaths(
        inputs=paths.inputs,
        passages=paths.passages,
        scene_seeds=paths.scene_seeds,
        planner_seeds=paths.planner_seeds,
        lengths=np.ones(len(paths.scene_seeds)),
        dataset_version=paths.dataset_version,
    )
    return expert, Validator(expert, arm3, EVALUATION, root, samples=1, seed=0)


def test_deviation_of_a_model_is_compared_with_the_expert_paths_of_the_same_scene(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    expert, validator = expert_and_validator(arm3_training_data, arm3, fixtures_root)
    model = FirstStored(arm3_training_data)
    of_expert = np.array([straight_line_deviation(path) for path in paths.targets])

    summary = summarize_deviations(
        validator, model, validator(model), paths.scene_seeds, paths.targets
    )

    # By hand: the first stored path of every scene against the paths of that scene only.
    to_mean, to_smallest, below = [], [], 0
    for seed in validator.scene_seeds:
        in_scene = of_expert[paths.scene_seeds == seed]
        to_mean.append(in_scene[0] / in_scene.mean())
        to_smallest.append(in_scene[0] / in_scene.min())
        below += in_scene[0] < in_scene.min()
    everything = summary["all"]
    assert everything["paths"] == len(validator.scene_seeds)
    assert everything["ratio_to_the_mean_of_the_expert"]["median"] == pytest.approx(
        np.median(to_mean)
    )
    assert everything["ratio_to_the_mean_of_the_expert"]["max"] == pytest.approx(max(to_mean))
    assert everything["ratio_to_the_smallest_of_the_expert"]["min"] == pytest.approx(
        min(to_smallest)
    )
    assert everything["below_every_expert_path"] == below == 0
    assert summary["samples_left_out_as_not_finite"] == 0
    # The scenes differ: against all expert paths at once the ratios would be others.
    assert np.median(to_mean) != pytest.approx(np.median(of_expert[::3] / of_expert.mean()))

    # A model that gives way about half as much: its own deviations, scene by scene,
    # against the same expert paths. It stays below every path of the expert more often.
    half = FirstStored(arm3_training_data, scale=0.5)
    halved = summarize_deviations(
        validator, half, validator(half), paths.scene_seeds, paths.targets
    )["all"]
    of_half = []
    for seed in validator.scene_seeds:
        rows = np.flatnonzero(paths.scene_seeds == seed)
        own = straight_line_deviation(half.sample(paths.inputs[rows[0]], 1, 0)[0])
        of_half.append((own / of_expert[rows].mean(), own < of_expert[rows].min()))
    assert halved["ratio_to_the_mean_of_the_expert"]["median"] == pytest.approx(
        np.median([ratio for ratio, _ in of_half])
    )
    assert halved["below_every_expert_path"] == sum(is_below for _, is_below in of_half)
    assert halved["below_every_expert_path"] > below
    assert halved["ratio_to_the_mean_of_the_expert"]["median"] < 0.7 * np.median(to_mean)


def test_deviation_needs_an_expert_path_that_leaves_the_straight_motion(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    _, validator = expert_and_validator(arm3_training_data, arm3, fixtures_root)
    model = FirstStored(arm3_training_data)
    report = validator(model)

    # No stored path for the first scene of the pass.
    others = paths.scene_seeds != validator.scene_seeds[0]
    with pytest.raises(AnalysisError, match=f"scene seed {validator.scene_seeds[0]}: "):
        summarize_deviations(
            validator, model, report, paths.scene_seeds[others], paths.targets[others]
        )
    # An expert path on the straight motion itself has no deviation to divide by.
    straight = paths.targets.copy()
    # Every waypoint at the start but the last: exactly on the straight motion.
    straight[0, 1:-1] = straight[0, 0]
    with pytest.raises(AnalysisError, match="or one on the straight motion itself"):
        summarize_deviations(validator, model, report, paths.scene_seeds, straight)

    class NotANumber(FirstStored):
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            path = super().sample(x, n, seed).copy()
            path[0, 3, 0] = np.nan
            return path

    broken = NotANumber(arm3_training_data)
    summary = summarize_deviations(
        validator, broken, validator(broken), paths.scene_seeds, paths.targets
    )
    # A sample without a deviation is left out and counted.
    assert summary["samples_left_out_as_not_finite"] == len(validator.scene_seeds)
    assert summary["all"]["paths"] == 0


def test_expert_path_with_a_deviation_below_the_threshold_is_on_the_straight_motion(
    arm3_training_data: TrainingData,
    arm3: RobotConfig,
    fixtures_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = arm3_training_data.train.paths
    _, validator = expert_and_validator(arm3_training_data, arm3, fixtures_root)
    model = FirstStored(arm3_training_data)
    report = validator(model)
    start, goal = paths.targets[0, 0], paths.targets[0, -1]
    # A direction in joint space at a right angle to the straight motion.
    across = np.cross(goal - start, [1.0, 0.0, 0.0])
    across /= np.linalg.norm(across)

    def with_first_expert_path(path: np.ndarray) -> np.ndarray:
        targets = paths.targets.copy()
        targets[0] = path
        return targets

    def straight_but_for(offset: float) -> np.ndarray:
        path = np.linspace(start, goal, WAYPOINTS)
        path[WAYPOINTS // 2] += offset * across
        return path

    assert STRAIGHT_MOTION_DEVIATION == 1e-9
    # A straight path of K waypoints: what rounding leaves of its deviation is far below
    # the threshold, and it need not be exactly zero.
    straight = straight_but_for(0.0)
    assert straight_line_deviation(straight) < 1e-3 * STRAIGHT_MOTION_DEVIATION
    for offset in (0.0, 1e-12, 0.5 * STRAIGHT_MOTION_DEVIATION):
        with pytest.raises(AnalysisError, match="on the straight motion itself .*below 1e-09 rad"):
            summarize_deviations(
                validator,
                model,
                report,
                paths.scene_seeds,
                with_first_expert_path(straight_but_for(offset)),
            )
    # A path that leaves the straight motion by more than the threshold is compared with,
    # however little that is: the threshold says what straight is, not what is plausible.
    barely = straight_but_for(2.0 * STRAIGHT_MOTION_DEVIATION)
    assert straight_line_deviation(barely) == pytest.approx(2e-9, rel=1e-3)
    summary = summarize_deviations(
        validator, model, report, paths.scene_seeds, with_first_expert_path(barely)
    )
    assert summary["all"]["ratio_to_the_smallest_of_the_expert"]["max"] > 1e6
    # An expert path with a value that is not finite has no deviation either, and is not
    # called straight.
    for value in (np.nan, np.inf):
        broken = paths.targets[0].copy()
        broken[3, 1] = value
        with (
            pytest.raises(AnalysisError, match="a value that is not finite"),
            np.errstate(invalid="ignore"),
        ):
            summarize_deviations(
                validator, model, report, paths.scene_seeds, with_first_expert_path(broken)
            )
    # The boundary itself, with deviations that are given instead of computed: exactly the
    # threshold is not below it, the next number down is.
    for deviation, refused in (
        (STRAIGHT_MOTION_DEVIATION, False),
        (float(np.nextafter(STRAIGHT_MOTION_DEVIATION, 0.0)), True),
    ):
        monkeypatch.setattr(analysis, "straight_line_deviation", lambda path, d=deviation: d)
        if refused:
            with pytest.raises(AnalysisError, match="on the straight motion itself"):
                summarize_deviations(validator, model, report, paths.scene_seeds, paths.targets)
        else:
            summarize_deviations(validator, model, report, paths.scene_seeds, paths.targets)


def test_inputs_of_a_network_carry_the_scene_and_its_path_depends_on_the_obstacle(
    arm3_training_data: TrainingData,
) -> None:
    normalization = arm3_training_data.normalization
    inputs = np.unique(arm3_training_data.train.paths.inputs, axis=0)
    dof = 3

    class UsesTheObstacle:
        """A path that bends by the x position of the obstacle of its input."""

        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            path = np.linspace(x[:dof], x[dof : 2 * dof], 5)
            path[2] += x[2 * dof]
            return path[None]

    class Blind:
        """A path that depends on start and goal only."""

        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            return np.linspace(x[:dof], x[dof : 2 * dof], 5)[None]

    seeing = check_inputs(normalization, UsesTheObstacle(), inputs, seed=0)
    blind = check_inputs(normalization, Blind(), inputs, seed=0)

    # What the network is given is the stored encoding, up to the precision of float32.
    for result in (seeing, blind):
        assert result["scenes"] == len(inputs)
        assert 0.0 < result["round_trip"]["largest_joint_difference_rad"] < 1e-6
        assert 0.0 < result["round_trip"]["largest_obstacle_difference_m"] < 1e-6
        assert result["round_trip"]["largest_yaw_difference"] < 1e-6
        assert result["round_trip"]["presence_flags_equal"]
    # The next scene has another box: the path of a model that uses it moves by the
    # difference of the x positions, in all three joints.
    x_positions = inputs[:, 2 * dof]
    shifts = np.abs(np.roll(x_positions, -1) - x_positions) * np.sqrt(dof)
    assert seeing["other_obstacle"]["largest_waypoint_shift_rad"]["max"] == pytest.approx(
        shifts.max()
    )
    assert seeing["other_obstacle"]["largest_waypoint_shift_rad"]["median"] == pytest.approx(
        np.median(shifts)
    )
    assert seeing["other_obstacle"]["scenes_with_an_unchanged_path"] == 0
    # A model that does not use the obstacle returns the same path in every scene.
    assert blind["other_obstacle"]["scenes_with_an_unchanged_path"] == len(inputs)
    assert blind["other_obstacle"]["largest_waypoint_shift_rad"]["max"] == 0.0
    with pytest.raises(ValueError, match="at least 2 scenes are needed"):
        check_inputs(normalization, Blind(), inputs[:1], seed=0)


def test_normalization_that_loses_the_obstacle_shows_in_the_round_trip(
    arm3_training_data: TrainingData,
) -> None:
    normalization = arm3_training_data.normalization
    inputs = np.unique(arm3_training_data.train.paths.inputs, axis=0)

    class LosesTheObstacle(type(normalization)):
        def normalize_inputs(self, encodings: np.ndarray) -> np.ndarray:
            normalized = super().normalize_inputs(encodings)
            normalized[..., 2 * 3 :] = 0.0
            return normalized

    lossy = LosesTheObstacle(
        normalization.joint_mean,
        normalization.joint_std,
        normalization.obstacle_mean,
        normalization.obstacle_std,
    )

    class Straight:
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            return np.linspace(x[:3], x[3:6], 5)[None]

    result = check_inputs(lossy, Straight(), inputs, seed=0)

    # The box is gone from what the network is given: centimeters off, and no flag.
    assert result["round_trip"]["largest_obstacle_difference_m"] > 0.01
    assert not result["round_trip"]["presence_flags_equal"]
    assert result["round_trip"]["largest_joint_difference_rad"] < 1e-6


def test_deviation_of_every_sample_stands_next_to_the_expert_of_its_scene(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    _, validator = expert_and_validator(arm3_training_data, arm3, fixtures_root)
    model = FirstStored(arm3_training_data, scale=0.5)
    report = validator(model)

    deviations, not_finite = sample_deviations(
        validator, model, report, paths.scene_seeds, paths.targets
    )

    assert not_finite == 0
    assert [sample.scene_seed for sample in deviations] == list(validator.scene_seeds)
    for sample, outcome in zip(deviations, report.scenes, strict=True):
        rows = np.flatnonzero(paths.scene_seeds == sample.scene_seed)
        of_expert = [straight_line_deviation(paths.targets[row]) for row in rows]
        assert sample.success == outcome.sample_success[0]
        assert sample.deviation == pytest.approx(
            straight_line_deviation(model.sample(paths.inputs[rows[0]], 1, 0)[0])
        )
        assert sample.expert_mean == pytest.approx(np.mean(of_expert))
        assert sample.expert_smallest == pytest.approx(min(of_expert))
        assert sample.expert_largest == pytest.approx(max(of_expert))
        assert sample.expert_classes == len(outcome.expert_classes) >= 1
    # The summary is made of the same numbers.
    summary = summarize_deviations(validator, model, report, paths.scene_seeds, paths.targets)
    assert summary["all"]["deviation_rad"]["max"] == pytest.approx(
        max(sample.deviation for sample in deviations)
    )
    assert summary["all"]["below_every_expert_path"] == sum(
        sample.deviation < sample.expert_smallest for sample in deviations
    )


class Straight:
    """A model of straight motions from start to goal; in the ``free`` scenes of a stored path."""

    def __init__(self, data: TrainingData, free: tuple[int, ...] = (), paths: int = 1) -> None:
        self.stored = FirstStored(data)
        self.scene_seeds = data.train.paths.scene_seeds
        self.inputs = data.train.paths.inputs
        self.free = free
        self.paths = paths

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        row = int(np.flatnonzero((self.inputs == x).all(axis=1))[0])
        if int(self.scene_seeds[row]) in self.free:
            return self.stored.sample(x, n, seed)
        return np.repeat(np.linspace(x[:DOF], x[DOF : 2 * DOF], WAYPOINTS)[None], self.paths, 0)


def test_scenes_with_a_link_through_the_box_are_found_among_those_with_the_classes_of_the_expert(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert, validator = expert_and_validator(arm3_training_data, arm3, fixtures_root)
    model = Straight(arm3_training_data)
    report = validator(model)
    classes = {outcome.scene_seed: outcome.expert_classes for outcome in report.scenes}
    # By hand: the straight motion with a link through the box, scene by scene.
    through_the_box = []
    for scene_seed, scene, paths in validator.sampled_paths(model):
        if diagnose_path(paths[0], scene).link_through_obstacle:
            through_the_box.append(scene_seed)
    assert len(through_the_box) > len(classes) / 2

    def with_both(pair: tuple[str, str]) -> list[int]:
        return [seed for seed in through_the_box if set(pair) <= set(classes[seed])]

    # Two classes that the expert found together in some of these scenes, but not in all.
    names = sorted({name for found in classes.values() for name in found})
    pair = next(
        pair
        for pair in itertools.combinations(names, 2)
        if 0 < len(with_both(pair)) < len(through_the_box)
    )

    found = paths_through_the_obstacle(validator, model, report, pair)

    # Every scene where the expert found both classes and a link passes through the box,
    # ordered by seed; a scene with only one of the classes does not qualify.
    expected = with_both(pair)
    assert [blocked.scene_seed for blocked in found] == expected
    assert expected == sorted(expected)
    for blocked in found:
        assert blocked.expert_classes == classes[blocked.scene_seed]
        assert blocked.diagnosis.reasons == ("obstacle",)
        assert blocked.diagnosis.link_through_obstacle
        assert blocked.path.shape == (WAYPOINTS, DOF)
        # The samples of the dense check that have a link through the box, in their order.
        dense = blocked.scene.checker.path_configurations(blocked.path)
        flags = [blocked.scene.checker.clearances(q).link_through_obstacle for q in dense]
        assert len(blocked.through) == sum(flags) >= 1
        assert np.array_equal(blocked.through[0], dense[flags.index(True)])
    # A scene whose path is free does not qualify, whatever the expert found there.
    free = Straight(arm3_training_data, free=(expected[0],))
    again = paths_through_the_obstacle(validator, free, validator(free), pair)
    assert [blocked.scene_seed for blocked in again] == expected[1:]
    # No class of the expert asked for: every scene with a link through the box.
    everything = paths_through_the_obstacle(validator, model, report, ())
    assert [blocked.scene_seed for blocked in everything] == through_the_box


def test_scenes_are_chosen_for_a_model_with_one_path_per_scene(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = expert_and_validator(arm3_training_data, arm3, fixtures_root)[0]
    validator = Validator(expert, arm3, EVALUATION, fixtures_root, samples=2, seed=0)
    model = Straight(arm3_training_data, paths=2)

    with pytest.raises(AnalysisError, match="returns 2 paths"):
        paths_through_the_obstacle(validator, model, validator(model), ("left", "right"))


def test_any_of_n_is_read_off_the_first_candidates_of_every_scene_with_their_check_times() -> None:
    report = ValidationReport(
        requested_samples=4,
        scenes=(
            # Solved by its first candidate, by its third, and by none.
            outcome(
                1, [("left", True), ("left", False), ("left", True), ("left", False)], ("left",)
            ),
            outcome(
                2, [("left", False), ("over", False), ("left", True), ("left", True)], ("left",)
            ),
            outcome(3, [("left", False)] * 4, ("left",)),
        ),
    )
    # The check of a candidate that passes takes 10 ms here, of one that fails 1 ms.
    checks = [
        (success, 0.010 if success else 0.001)
        for scene in report.scenes
        for success in scene.sample_success
    ]

    summary = summarize_candidates(report, checks, (1, 2, 3, 4), 0.95)

    assert json.loads(json.dumps(summary)) == summary
    assert [entry["candidates"] for entry in summary] == [1, 2, 3, 4]
    assert [entry["any_of_n_success"]["count"] for entry in summary] == [1, 1, 2, 2]
    assert summary[2]["any_of_n_success"]["rate"] == pytest.approx(2.0 / 3.0)
    assert summary[2]["any_of_n_success"]["interval"] == pytest.approx(
        wilson_interval(2.0 / 3.0, 3, 0.95)
    )
    # All three candidates: 21, 12 and 3 ms. Up to the first that passes: 10, 12 and 3 ms,
    # after 1, 3 and 3 candidates.
    three = summary[2]
    assert three["check_time_all_s"] == pytest.approx((0.021 + 0.012 + 0.003) / 3.0)
    assert three["check_time_to_first_success_s"] == pytest.approx((0.010 + 0.012 + 0.003) / 3.0)
    assert three["candidates_checked_to_first_success"] == pytest.approx(7.0 / 3.0)
    # One candidate: checking all of them is checking up to the first success.
    one = summary[0]
    assert one["check_time_all_s"] == one["check_time_to_first_success_s"]
    assert one["candidates_checked_to_first_success"] == 1.0
    # More candidates never solve fewer scenes, and cost more to check in full.
    solved = [entry["any_of_n_success"]["count"] for entry in summary]
    assert solved == sorted(solved)
    assert [entry["check_time_all_s"] for entry in summary] == sorted(
        entry["check_time_all_s"] for entry in summary
    )


def test_candidates_must_be_those_of_the_pass() -> None:
    report = ValidationReport(
        requested_samples=2,
        scenes=(
            outcome(1, [("left", True), ("left", False)], ("left",)),
            outcome(2, [("left", False)], ("left",)),
        ),
    )
    checks = [(True, 0.01), (False, 0.001), (False, 0.001)]

    # One scene has a single sample: two candidates per scene cannot be counted.
    with pytest.raises(ValueError, match="between 1 and the 1 samples"):
        summarize_candidates(report, checks, (1, 2), 0.95)
    with pytest.raises(ValueError, match="between 1 and the 1 samples"):
        summarize_candidates(report, checks, (0,), 0.95)
    with pytest.raises(ValueError, match="the checks are those of 2"):
        summarize_candidates(report, checks[:2], (1,), 0.95)
    # Checks in another order than the samples are those of another pass.
    with pytest.raises(ValueError, match="scene seed 1: the checks are not those of the pass"):
        summarize_candidates(report, [checks[1], checks[0], checks[2]], (1,), 0.95)
    assert summarize_candidates(report, checks, (1,), 0.95)[0]["any_of_n_success"]["count"] == 1


class ByQuery:
    """A model of stored paths that it finds by the start and the goal of a scene.

    With ``reads_the_obstacle`` it returns the stored paths only if it is shown the
    obstacle that the scene has in the dataset, and the straight motion otherwise;
    without, it returns them whatever obstacle it is shown.
    """

    def __init__(self, data: TrainingData, reads_the_obstacle: bool) -> None:
        self.paths = data.train.paths
        self.reads_the_obstacle = reads_the_obstacle

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        query = 2 * DOF
        rows = np.flatnonzero((self.paths.inputs[:, :query] == x[:query]).all(axis=1))[:n]
        stored = self.paths.targets[rows]
        if self.reads_the_obstacle and not np.array_equal(self.paths.inputs[rows[0]], x):
            return np.repeat(np.linspace(x[:DOF], x[DOF:query], WAYPOINTS)[None], len(rows), 0)
        return stored


def test_model_that_reads_the_obstacle_fails_with_that_of_another_scene_and_a_blind_one_does_not(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    paths = arm3_training_data.train.paths
    expert, _ = expert_and_validator(arm3_training_data, arm3, fixtures_root)
    validator = Validator(expert, arm3, EVALUATION, fixtures_root, samples=3, seed=0)
    _, first_rows = np.unique(paths.scene_seeds, return_index=True)
    inputs = paths.inputs[first_rows]
    samples = len(paths.targets)

    blind = ByQuery(arm3_training_data, reads_the_obstacle=False)
    of_blind = summarize_obstacle_exchange(validator, blind, validator(blind), inputs, DOF, 0.95)
    reader = ByQuery(arm3_training_data, reads_the_obstacle=True)
    of_reader = summarize_obstacle_exchange(validator, reader, validator(reader), inputs, DOF, 0.95)

    assert json.loads(json.dumps(of_reader)) == of_reader
    # The stored paths of the expert are valid in their own scenes, for both models.
    for summary in (of_blind, of_reader):
        assert summary["true_obstacle"]["any_of_n_success"]["rate"] == 1.0
        assert summary["true_obstacle"]["per_sample_success"]["rate"] == 1.0
        assert sum(summary["samples"].values()) == samples
    # The blind model returns the same paths, so nothing changes and nothing moves.
    assert of_blind["other_obstacle"] == of_blind["true_obstacle"]
    assert of_blind["samples"] == {
        "both": samples,
        "true_obstacle_only": 0,
        "other_obstacle_only": 0,
        "neither": 0,
    }
    assert of_blind["unchanged_samples"] == samples
    assert of_blind["largest_waypoint_shift_rad"]["max"] == 0.0
    # The one that reads the obstacle gives the straight motion for another box, which
    # passes through the true box: every sample is lost, and every path moves.
    assert of_reader["other_obstacle"]["any_of_n_success"]["rate"] == 0.0
    assert of_reader["samples"] == {
        "both": 0,
        "true_obstacle_only": samples,
        "other_obstacle_only": 0,
        "neither": 0,
    }
    assert of_reader["unchanged_samples"] == 0
    assert of_reader["largest_waypoint_shift_rad"]["min"] > 0.0
    # By hand for one scene: the largest distance of a waypoint from the straight motion.
    row = int(first_rows[0])
    expected = straight_line_deviation(paths.targets[row])
    assert of_reader["largest_waypoint_shift_rad"]["max"] >= expected - 1e-12


def test_exchange_shows_a_scene_the_obstacle_of_the_next_one_and_keeps_its_query(
    arm3_training_data: TrainingData,
) -> None:
    paths = arm3_training_data.train.paths
    _, first_rows = np.unique(paths.scene_seeds, return_index=True)
    inputs = paths.inputs[first_rows]
    seen: list[tuple[np.ndarray, int, int]] = []

    class Recording:
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            seen.append((x, n, seed))
            return np.zeros((n, WAYPOINTS, DOF))

    exchanged = ObstacleOfAnotherScene(Recording(), inputs, DOF)

    for index in (0, len(inputs) - 1):
        exchanged.sample(inputs[index], 4, seed=9)
        shown, n, seed = seen[-1]
        # Start and goal of the scene itself, the obstacle slots of the next one; the last
        # scene gets those of the first. Number and seed are passed on.
        following = (index + 1) % len(inputs)
        assert np.array_equal(shown[: 2 * DOF], inputs[index, : 2 * DOF])
        assert np.array_equal(shown[2 * DOF :], inputs[following, 2 * DOF :])
        assert not np.array_equal(shown, inputs[index])
        assert (n, seed) == (4, 9)
    # The given encodings are not written to, and a scene that is not among them is refused.
    assert np.array_equal(inputs, paths.inputs[first_rows])
    unknown = inputs[0].copy()
    unknown[0] += 0.25
    with pytest.raises(ValueError, match="0 times among the scenes"):
        exchanged.sample(unknown, 1, seed=0)
    with pytest.raises(ValueError, match="at least 2 scenes"):
        ObstacleOfAnotherScene(Recording(), inputs[:1], DOF)
