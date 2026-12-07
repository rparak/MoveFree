"""Tests of the validation metrics, on hand-made outcomes and on the test arm."""

from __future__ import annotations

import dataclasses
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import movefree.learning.metrics as metrics_module
from movefree.bench.evaluation import path_is_valid
from movefree.config import CollisionConfig, RobotConfig
from movefree.learning import (
    NOT_LABELLED,
    PASS_STEPS,
    PASSAGE_NAMES,
    VALIDATION_STREAM,
    DatasetError,
    ExpertPaths,
    SceneOutcome,
    TrainingData,
    ValidationReport,
    Validator,
    selection_key,
    stream_seed,
    wilson_interval,
)
from movefree.planning import path_length

EVALUATION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
DOF = 3
NO_RATE = {"any_of_n_success": 0.0, "per_sample_success": 0.0, "class_coverage": 0.0}
FULL_RATE = {"any_of_n_success": 1.0, "per_sample_success": 1.0, "class_coverage": 1.0}


def outcome(
    seed: int,
    samples: list[tuple[str, bool]],
    expert: tuple[str, ...],
    same_class: float | None = None,
    shortest: float | None = None,
) -> SceneOutcome:
    """A hand-made scene: the class and the success of every sample, the classes of the expert."""
    covered = {name for name, success in samples if success} & set(expert)
    return SceneOutcome(
        scene_seed=seed,
        sample_success=tuple(success for _, success in samples),
        sample_classes=tuple(name for name, _ in samples),
        expert_classes=tuple(sorted(expert)),
        covered_classes=tuple(sorted(covered)),
        length_ratio_same_class=same_class,
        length_ratio_shortest=shortest,
    )


# Four scenes with up to four samples each.
REPORT = ValidationReport(
    requested_samples=4,
    scenes=(
        # Two of four succeed: left and over; the expert found left and right.
        outcome(
            0,
            [("left", True), ("left", False), ("over", True), ("right", False)],
            ("left", "right"),
            same_class=1.2,
            shortest=1.5,
        ),
        # Nothing succeeds; one of the failures is of a class that the expert did not find.
        outcome(1, [("under", False), ("over", False)], ("under",)),
        # One sample, and it succeeds: the model returned fewer than it was asked for.
        outcome(2, [("under", True)], ("left", "under"), same_class=1.0, shortest=1.1),
        # All succeed in one class of three.
        outcome(
            3,
            [("right", True)] * 4,
            ("left", "over", "right"),
            same_class=1.4,
            shortest=1.4,
        ),
    ),
)


def test_per_sample_rate_is_the_mean_over_the_scenes_of_their_share_of_successes() -> None:
    # Shares 2/4, 0/2, 1/1 and 4/4: every scene counts once, not every sample.
    assert REPORT.per_sample_success == pytest.approx((0.5 + 0.0 + 1.0 + 1.0) / 4)
    assert REPORT.per_sample_success != pytest.approx(7 / 11)


def test_any_of_n_rate_is_the_share_of_scenes_with_a_successful_sample() -> None:
    assert REPORT.any_of_n_success == 0.75
    assert [scene.solved for scene in REPORT.scenes] == [True, False, True, True]


def test_class_coverage_is_the_share_of_the_classes_of_the_expert_that_are_covered() -> None:
    # Scene 0: left of (left, right); the successful sample over is no class of the expert.
    assert [scene.coverage for scene in REPORT.scenes] == [0.5, 0.0, 0.5, pytest.approx(1 / 3)]
    assert REPORT.class_coverage == pytest.approx((0.5 + 0.0 + 0.5 + 1 / 3) / 4)
    assert REPORT.scenes[0].covered_classes == ("left",)


def test_rates_are_what_a_model_is_selected_by() -> None:
    assert REPORT.rates() == {
        "any_of_n_success": REPORT.any_of_n_success,
        "per_sample_success": REPORT.per_sample_success,
        "class_coverage": REPORT.class_coverage,
    }
    # First the any-of-N rate, then the per-sample rate; coverage selects nothing.
    assert selection_key(REPORT) == (Fraction(3, 4), Fraction(5, 8))
    last = outcome(3, [("right", True), ("left", False)], ("left",))
    worse_per_sample = dataclasses.replace(REPORT, scenes=(*REPORT.scenes[:3], last))
    assert selection_key(worse_per_sample) < selection_key(REPORT)
    fewer_solved = dataclasses.replace(REPORT, scenes=REPORT.scenes[:2])
    assert selection_key(fewer_solved) < selection_key(worse_per_sample)


def test_selection_key_is_exact_whatever_the_order_of_the_scenes() -> None:
    # Thirds: as floats, the mean of these shares is 0.49999999999999994 in one order of
    # the scenes and 0.5000000000000001 in another, and the later of two equal epochs
    # would replace the earlier one.
    def of(successes: list[int]) -> ValidationReport:
        scenes = [
            outcome(seed, [("left", index < count) for index in range(3)], ("left",))
            for seed, count in enumerate(successes)
        ]
        return ValidationReport(3, tuple(scenes))

    first, second = of([1, 1, 1, 1, 3, 2]), of([1, 2, 3, 1, 1, 1])

    assert first.per_sample_success != second.per_sample_success
    assert selection_key(first) == selection_key(second) == (Fraction(1), Fraction(1, 2))
    assert not selection_key(second) > selection_key(first)
    # A scene without a sample has the share 0.
    assert selection_key(ValidationReport(3, (outcome(0, [], ("left",)),))) == (0, 0)


def test_summary_reports_every_class_and_the_length_ratios() -> None:
    summary = REPORT.summary()

    assert summary["requested_samples"] == 4
    assert summary["scenes"] == 4
    assert summary["returned_samples"] == pytest.approx(11 / 4)
    assert summary["classes"] == {
        # Found by the expert in scenes 0, 2 and 3; a successful sample in scene 0 only.
        "left": {
            "expert_scenes": 3,
            "covered_scenes": 1,
            "coverage": pytest.approx(1 / 3),
            "samples": 2,
            "successful_samples": 1,
        },
        "over": {
            "expert_scenes": 1,
            "covered_scenes": 0,
            "coverage": 0.0,
            "samples": 2,
            "successful_samples": 1,
        },
        "right": {
            "expert_scenes": 2,
            "covered_scenes": 1,
            "coverage": 0.5,
            "samples": 5,
            "successful_samples": 4,
        },
        "under": {
            "expert_scenes": 2,
            "covered_scenes": 1,
            "coverage": 0.5,
            "samples": 2,
            "successful_samples": 1,
        },
    }
    # The successful sample that goes over in scene 0, where the expert found no such path;
    # the failed one that goes over in scene 1 does not count.
    assert summary["samples_of_a_class_without_an_expert_path"] == 1
    # Over the scenes that have such a ratio, each scene once.
    assert summary["length_ratio_same_class"] == {
        "scenes": 3,
        "mean": pytest.approx(1.2),
        "median": pytest.approx(1.2),
    }
    assert summary["length_ratio_shortest"] == {
        "scenes": 3,
        "mean": pytest.approx(4.0 / 3.0),
        "median": pytest.approx(1.4),
    }
    assert json.loads(json.dumps(summary)) == summary
    # Plain data: lists, not tuples, so that it is what a JSON file gives back.
    assert json.loads(json.dumps(REPORT.scene_records())) == REPORT.scene_records()
    assert REPORT.scene_records()[2] == {
        "scene_seed": 2,
        "sample_success": [True],
        "sample_classes": ["under"],
        "expert_classes": ["left", "under"],
        "covered_classes": ["under"],
        "length_ratio_same_class": 1.0,
        "length_ratio_shortest": 1.1,
    }


def test_summary_of_a_pass_without_a_success_has_no_ratio_and_no_coverage() -> None:
    report = ValidationReport(
        2, (outcome(0, [(NOT_LABELLED, False)], ("left",)), outcome(1, [], ("right",)))
    )

    summary = report.summary()

    assert report.rates() == NO_RATE
    assert summary["length_ratio_same_class"] is None
    assert summary["length_ratio_shortest"] is None
    # A class that only samples have is reported without a coverage.
    assert summary["classes"][NOT_LABELLED] == {
        "expert_scenes": 0,
        "covered_scenes": 0,
        "coverage": None,
        "samples": 1,
        "successful_samples": 0,
    }
    with pytest.raises(ValueError, match="at least one scene"):
        ValidationReport(2, ())


# ---------------------------------------------------------------------------
# The validator on the test arm. The scenes are those of the training split of the
# fixture: ten scenes with three stored paths each, whose targets pass the check.


def expert_of(data: TrainingData) -> ExpertPaths:
    paths = data.train.paths
    return ExpertPaths(
        inputs=paths.inputs,
        passages=paths.passages,
        scene_seeds=paths.scene_seeds,
        planner_seeds=paths.planner_seeds,
        lengths=np.array([path_length(target) for target in paths.targets]),
        dataset_version=paths.dataset_version,
    )


class StoredPaths:
    """A model that returns the paths that are stored for a scene, those of the expert."""

    def __init__(self, data: TrainingData, limit: int | None = None) -> None:
        self.paths = data.train.paths
        self.limit = limit
        self.calls: list[tuple[int, int]] = []

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        self.calls.append((n, seed))
        rows = np.flatnonzero((self.paths.inputs == x).all(axis=1))
        return self.paths.targets[rows][: self.limit]


class StraightLines:
    """A model that returns the straight motion from start to goal, which hits the box."""

    def __init__(self, data: TrainingData) -> None:
        self.waypoints = data.train.paths.targets.shape[1]

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        return np.linspace(x[:DOF], x[DOF : 2 * DOF], self.waypoints)[None]


class Changed:
    """The first stored path of a scene with one joint of one waypoint shifted."""

    def __init__(self, data: TrainingData, waypoint: int, shift: float) -> None:
        self.stored = StoredPaths(data, limit=1)
        self.waypoint, self.shift = waypoint, shift

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        paths = self.stored.sample(x, n, seed).copy()
        paths[:, self.waypoint, 0] += self.shift
        return paths


def class_names(data: TrainingData, rows: np.ndarray) -> list[str]:
    return [PASSAGE_NAMES[code] for code in data.train.paths.passages[rows, 0]]


@pytest.fixture(scope="module")
def validator(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> Validator:
    return Validator(
        expert_of(arm3_training_data), arm3, EVALUATION, fixtures_root, samples=3, seed=0
    )


def test_paths_of_the_expert_succeed_and_cover_every_class_it_found(
    arm3_training_data: TrainingData, validator: Validator
) -> None:
    report = validator(StoredPaths(arm3_training_data))

    paths = arm3_training_data.train.paths
    assert validator.samples == report.requested_samples == 3
    assert validator.scene_seeds == tuple(sorted(set(paths.scene_seeds.tolist())))
    assert [scene.scene_seed for scene in report.scenes] == list(validator.scene_seeds)
    assert report.rates() == FULL_RATE
    for scene in report.scenes:
        rows = np.flatnonzero(paths.scene_seeds == scene.scene_seed)
        # The samples are labelled as the dataset labelled the paths of the expert.
        assert list(scene.sample_classes) == class_names(arm3_training_data, rows)
        assert scene.sample_success == (True,) * len(rows)
        assert scene.expert_classes == tuple(sorted(set(scene.sample_classes)))
        assert scene.covered_classes == scene.expert_classes
        # Each path against the shortest of its class, and against the shortest of the scene.
        lengths = np.array([path_length(target) for target in paths.targets[rows]])
        names = np.array(scene.sample_classes)
        same_class = [
            length / lengths[names == name].min()
            for length, name in zip(lengths, names, strict=True)
        ]
        assert scene.length_ratio_same_class == pytest.approx(np.mean(same_class))
        assert scene.length_ratio_shortest == pytest.approx(np.mean(lengths / lengths.min()))
        assert scene.length_ratio_shortest >= scene.length_ratio_same_class >= 1.0
    assert report.summary()["samples_of_a_class_without_an_expert_path"] == 0


def test_straight_motions_through_the_box_fail_in_every_scene(
    arm3_training_data: TrainingData, validator: Validator
) -> None:
    report = validator(StraightLines(arm3_training_data))

    assert report.rates() == NO_RATE
    for scene in report.scenes:
        assert scene.sample_success == (False,)
        # A path that fails is labelled all the same.
        assert scene.sample_classes[0] in PASSAGE_NAMES
        assert scene.covered_classes == ()
        assert scene.length_ratio_same_class is None
        assert scene.length_ratio_shortest is None


def test_one_successful_sample_among_the_candidates_solves_a_scene(
    arm3_training_data: TrainingData, validator: Validator
) -> None:
    stored = StoredPaths(arm3_training_data, limit=1)
    straight = StraightLines(arm3_training_data)

    class OneGoodOfThree:
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            line = straight.sample(x, n, seed)
            return np.concatenate([line, stored.sample(x, n, seed), line])

    report = validator(OneGoodOfThree())

    assert report.any_of_n_success == 1.0
    assert report.per_sample_success == pytest.approx(1 / 3)
    paths = arm3_training_data.train.paths
    for scene in report.scenes:
        assert scene.sample_success == (False, True, False)
        # The class of the successful sample is covered, and no other.
        first = np.flatnonzero(paths.scene_seeds == scene.scene_seed)[:1]
        assert scene.covered_classes == tuple(class_names(arm3_training_data, first))
    assert 0.0 < report.class_coverage <= 1.0


def test_a_path_is_judged_by_the_judge_of_the_benchmark(
    arm3_training_data: TrainingData, validator: Validator, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The validation does not check paths itself: it calls the function of the benchmark.
    assert metrics_module.path_is_valid is path_is_valid
    judged = []

    def record(
        path: np.ndarray, q_start: np.ndarray, q_goal: np.ndarray, checker: object, tolerance: float
    ) -> bool:
        judged.append((q_start.copy(), q_goal.copy(), checker.config, tolerance))
        return path_is_valid(path, q_start, q_goal, checker, tolerance)

    monkeypatch.setattr(metrics_module, "path_is_valid", record)

    report = validator(StoredPaths(arm3_training_data))

    paths = arm3_training_data.train.paths
    assert len(judged) == len(paths.targets)
    assert report.per_sample_success == 1.0
    for row, (q_start, q_goal, config, tolerance) in enumerate(judged):
        # With the start and the goal of the scene, exactly, and the checker of the evaluation.
        assert np.array_equal(q_start, paths.inputs[row, :DOF])
        assert np.array_equal(q_goal, paths.inputs[row, DOF : 2 * DOF])
        assert config == EVALUATION
        assert tolerance == 0.0


def test_a_path_fails_outside_the_joint_limits_at_other_ends_or_too_close(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = expert_of(arm3_training_data)
    stored = StoredPaths(arm3_training_data, limit=1)

    validator = Validator(expert, arm3, EVALUATION, fixtures_root, samples=1, seed=0)
    assert validator(stored).any_of_n_success == 1.0
    # The goal a hair off: the path does not end where its scene does.
    assert validator(Changed(arm3_training_data, -1, 1e-9)).any_of_n_success == 0.0
    # A waypoint beyond the position limit of the first joint, 3 rad.
    assert validator(Changed(arm3_training_data, 4, 7.0)).any_of_n_success == 0.0
    # The paths of the expert keep 0.02 m: a checker that asks for 0.05 m refuses them.
    strict = dataclasses.replace(EVALUATION, safety_margin=0.05)
    assert Validator(expert, arm3, strict, fixtures_root, 1, 0)(stored).any_of_n_success == 0.0


def test_path_far_outside_the_joint_limits_fails_at_once_without_being_sampled(
    arm3_training_data: TrainingData, validator: Validator, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A training that blows up but stays finite gives waypoints of many thousand radians.
    # Sampled every 0.01 rad, one such path would take minutes. The judge refuses it at
    # its waypoint, and the validation does not sample its tool path for a label.
    judged = []

    def record(*arguments: object) -> bool:
        judged.append(arguments)
        return path_is_valid(*arguments)

    labelled = []
    monkeypatch.setattr(metrics_module, "path_is_valid", record)
    monkeypatch.setattr(
        metrics_module, "tool_path", lambda *arguments: labelled.append(arguments) or None
    )
    started = time.perf_counter()

    report = validator(Changed(arm3_training_data, 4, 1e7))

    assert time.perf_counter() - started < 5.0
    # Every path is given to the judge, the one judge of every method, and none is labelled.
    assert len(judged) == len(report.scenes)
    assert labelled == []
    assert report.rates() == NO_RATE
    for scene in report.scenes:
        assert scene.sample_success == (False,)
        assert scene.sample_classes == (NOT_LABELLED,)


def test_waypoint_just_outside_a_joint_limit_gets_the_verdict_of_the_judge(
    arm3_training_data: TrainingData, arm3: RobotConfig, validator: Validator
) -> None:
    # The shortcut changes no verdict: the judge itself refuses such a path.
    stored = StoredPaths(arm3_training_data, limit=1)
    limit = arm3.joints[0].position_max
    checked = 0
    for scene_seed, x in zip(
        validator.scene_seeds, np.unique(arm3_training_data.train.paths.inputs, axis=0), strict=True
    ):
        path = stored.sample(x, 1, 0)[0].copy()
        path[4, 0] = limit + 1e-9
        rebuilt = next(
            scene.rebuilt for scene in validator._scenes if np.array_equal(scene.encoding, x)
        )
        assert not path_is_valid(path, x[:DOF], x[DOF : 2 * DOF], rebuilt.checker, 0.0)
        checked += 1
        assert scene_seed in validator.scene_seeds
    assert checked == len(validator.scene_seeds)
    report = validator(Changed(arm3_training_data, 4, 1e9))
    assert report.any_of_n_success == 0.0


def test_successful_sample_of_a_class_that_the_expert_did_not_find_covers_nothing(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = expert_of(arm3_training_data)
    names = np.array(class_names(arm3_training_data, np.arange(len(expert.scene_seeds))))
    # A scene with paths of two classes: the expert is told of one of them only.
    scene_seed = next(
        int(seed)
        for seed in np.unique(expert.scene_seeds)
        if len(set(names[expert.scene_seeds == seed])) > 1
    )
    of_scene = expert.scene_seeds == scene_seed
    known = names[of_scene][0]
    keep = of_scene & (names == known)
    one_class = ExpertPaths(
        inputs=expert.inputs[keep],
        passages=expert.passages[keep],
        scene_seeds=expert.scene_seeds[keep],
        planner_seeds=expert.planner_seeds[keep],
        lengths=expert.lengths[keep],
        dataset_version=expert.dataset_version,
    )

    report = Validator(one_class, arm3, EVALUATION, fixtures_root, 3, 0)(
        StoredPaths(arm3_training_data)
    )

    (scene,) = report.scenes
    other = [name != known for name in scene.sample_classes]
    assert any(other)
    assert all(scene.sample_success)
    # The other class is no class of the expert here: not covered, counted apart, and
    # without a path of its class to compare its length with.
    assert scene.expert_classes == (known,)
    assert scene.covered_classes == (known,)
    assert report.summary()["samples_of_a_class_without_an_expert_path"] == sum(other)
    lengths = np.array(
        [path_length(target) for target in arm3_training_data.train.paths.targets[of_scene]]
    )
    of_known = lengths[names[of_scene] == known]
    assert scene.length_ratio_same_class == pytest.approx(np.mean(of_known / of_known.min()))
    assert scene.length_ratio_shortest == pytest.approx(np.mean(lengths / of_known.min()))
    assert scene.length_ratio_shortest != pytest.approx(scene.length_ratio_same_class)


def test_sample_with_a_value_that_is_not_a_number_fails_without_a_label(
    arm3_training_data: TrainingData, validator: Validator
) -> None:
    stored = StoredPaths(arm3_training_data, limit=2)

    class OneBroken:
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            paths = stored.sample(x, n, seed).copy()
            paths[0, 3, 1] = np.nan
            return paths

    report = validator(OneBroken())

    for scene in report.scenes:
        assert scene.sample_success == (False, True)
        assert scene.sample_classes[0] == NOT_LABELLED
        assert scene.sample_classes[1] in PASSAGE_NAMES
    assert report.per_sample_success == 0.5
    assert report.summary()["classes"][NOT_LABELLED]["samples"] == len(report.scenes)


def test_model_is_asked_for_n_samples_with_a_seed_of_the_scene_that_stays(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path, validator: Validator
) -> None:
    model = StoredPaths(arm3_training_data)

    validator(model)
    first = list(model.calls)
    validator(model)

    count = len(validator.scene_seeds)
    assert [n for n, _ in first] == [3] * count
    seeds = [seed for _, seed in first]
    # One seed per scene, from the validation stream of the run and the seed of the scene ...
    assert seeds == [
        stream_seed(0, f"{VALIDATION_STREAM}_scene_{scene_seed}")
        for scene_seed in validator.scene_seeds
    ]
    assert len(set(seeds)) == count
    # ... the same in every pass, so that the passes of a run are comparable ...
    assert model.calls[count:] == first
    # ... and another one for another run.
    other = StoredPaths(arm3_training_data)
    Validator(expert_of(arm3_training_data), arm3, EVALUATION, fixtures_root, 3, seed=1)(other)
    assert not {seed for _, seed in other.calls} & set(seeds)


def test_fewer_samples_than_asked_for_are_accepted_and_more_are_not(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = expert_of(arm3_training_data)
    stored = StoredPaths(arm3_training_data)

    # Three stored paths per scene, two asked for: a model must not return more.
    with pytest.raises(ValueError, match=r"at most 2 paths of shape \(K, 3\)"):
        Validator(expert, arm3, EVALUATION, fixtures_root, samples=2, seed=0)(stored)
    # Asked for eight, three returned: the share of successes is over the three.
    report = Validator(expert, arm3, EVALUATION, fixtures_root, samples=8, seed=0)(stored)
    assert report.requested_samples == 8
    assert report.per_sample_success == 1.0
    assert report.summary()["returned_samples"] == 3.0

    class NoPath:
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            return np.empty((0, 10, DOF))

    empty = Validator(expert, arm3, EVALUATION, fixtures_root, samples=8, seed=0)(NoPath())
    assert empty.rates() == NO_RATE

    class OnePathNotAList:
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            return stored.sample(x, n, seed)[0]

    with pytest.raises(ValueError, match="got an array of shape"):
        Validator(expert, arm3, EVALUATION, fixtures_root, samples=8, seed=0)(OnePathNotAList())


def test_shortest_path_of_the_expert_is_taken_per_class_from_all_stored_paths(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = expert_of(arm3_training_data)
    # Every stored path twice as long on paper: every ratio halves.
    longer = dataclasses.replace(expert, lengths=2.0 * expert.lengths)
    stored = StoredPaths(arm3_training_data)

    report = Validator(expert, arm3, EVALUATION, fixtures_root, 3, 0)(stored)
    halved = Validator(longer, arm3, EVALUATION, fixtures_root, 3, 0)(stored)

    for scene, other in zip(report.scenes, halved.scenes, strict=True):
        assert other.length_ratio_same_class == pytest.approx(scene.length_ratio_same_class / 2)
        assert other.length_ratio_shortest == pytest.approx(scene.length_ratio_shortest / 2)


def test_classes_of_the_expert_come_from_every_stored_path_not_from_a_selection(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = expert_of(arm3_training_data)
    names = np.array(class_names(arm3_training_data, np.arange(len(expert.scene_seeds))))
    several = [
        int(seed)
        for seed in np.unique(expert.scene_seeds)
        if len(set(names[expert.scene_seeds == seed])) > 1
    ]
    # The fixture must have a scene with paths of more than one class for this test.
    assert several
    # A model that returns the first stored path only covers one class of such a scene.
    report = Validator(expert, arm3, EVALUATION, fixtures_root, 3, 0)(
        StoredPaths(arm3_training_data, limit=1)
    )

    assert report.any_of_n_success == 1.0
    assert report.class_coverage < 1.0
    for scene in report.scenes:
        found = sorted(set(names[expert.scene_seeds == scene.scene_seed]))
        assert list(scene.expert_classes) == found
        assert len(scene.covered_classes) == 1
        assert scene.coverage == pytest.approx(1 / len(found))


def test_validator_refuses_what_is_not_a_validation_split(
    arm3_training_data: TrainingData, arm3: RobotConfig, fixtures_root: Path
) -> None:
    expert = expert_of(arm3_training_data)

    with pytest.raises(ValueError, match="samples must be at least 1"):
        Validator(expert, arm3, EVALUATION, fixtures_root, samples=0, seed=0)
    nothing = dataclasses.replace(
        expert,
        inputs=expert.inputs[:0],
        passages=expert.passages[:0],
        scene_seeds=expert.scene_seeds[:0],
        planner_seeds=expert.planner_seeds[:0],
        lengths=expert.lengths[:0],
    )
    with pytest.raises(DatasetError, match="at least one stored path of the expert"):
        Validator(nothing, arm3, EVALUATION, fixtures_root, samples=1, seed=0)
    inputs = expert.inputs.copy()
    inputs[1, 0] += 0.1
    with pytest.raises(DatasetError, match="do not have one input"):
        Validator(dataclasses.replace(expert, inputs=inputs), arm3, EVALUATION, fixtures_root, 1, 0)


def test_wilson_interval_of_known_shares() -> None:
    # 11 of 100 at 95 %: the interval of the textbook formula, 6.3 % to 18.6 %.
    low, high = wilson_interval(0.11, 100, 0.95)
    assert (low, high) == (pytest.approx(0.06254, abs=1e-5), pytest.approx(0.18631, abs=1e-5))
    # Not symmetric about the share, unlike the normal approximation.
    assert high - 0.11 > 0.11 - low
    # Half of the cases: symmetric about one half.
    low, high = wilson_interval(0.5, 40, 0.95)
    assert low + high == pytest.approx(1.0)
    assert low == pytest.approx(0.3520, abs=1e-4)
    # No success in 15 cases: the interval starts at 0 exactly and is not empty.
    assert wilson_interval(0.0, 15, 0.95) == (0.0, pytest.approx(0.20388, abs=1e-5))
    # For some numbers of cases the formula misses 0 by rounding (1.4e-17 for 17).
    assert all(wilson_interval(0.0, total, 0.95)[0] == 0.0 for total in range(1, 60))
    assert all(wilson_interval(1.0, total, 0.95)[1] == 1.0 for total in range(1, 60))
    assert wilson_interval(1.0, 15, 0.95) == (pytest.approx(1 - 0.20388, abs=1e-5), 1.0)


def test_wilson_interval_narrows_with_more_cases_and_widens_with_the_level() -> None:
    few, many = wilson_interval(0.2, 25, 0.95), wilson_interval(0.2, 2500, 0.95)
    assert many[1] - many[0] < few[1] - few[0]
    assert few[0] < 0.2 < few[1]
    assert many[0] < 0.2 < many[1]
    cautious = wilson_interval(0.2, 25, 0.99)
    assert cautious[0] < few[0] and cautious[1] > few[1]
    # A mean of shares is taken as it is: 12.5 % of 8 cases is not a count of cases.
    assert wilson_interval(0.125, 8, 0.95)[0] < 0.125 < wilson_interval(0.125, 8, 0.95)[1]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((-0.1, 10, 0.95), "rate must lie in"),
        ((1.1, 10, 0.95), "rate must lie in"),
        ((0.5, 0, 0.95), "total must be at least 1"),
        ((0.5, 10, 1.0), "confidence_level must lie in"),
        ((0.5, 10, 0.0), "confidence_level must lie in"),
    ],
)
def test_wilson_interval_refuses_what_is_no_share(arguments: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        wilson_interval(*arguments)


def test_sampled_paths_are_the_paths_that_a_pass_judges(
    arm3_training_data: TrainingData, validator: Validator
) -> None:
    model = StoredPaths(arm3_training_data)

    report = validator(model)
    in_pass = list(model.calls)
    sampled = list(validator.sampled_paths(model))

    # The same scenes in the same order, asked with the same seeds as in the pass.
    assert [scene_seed for scene_seed, _, _ in sampled] == list(validator.scene_seeds)
    assert model.calls[len(in_pass) :] == in_pass
    paths = arm3_training_data.train.paths
    for (scene_seed, scene, sampled_of_scene), outcome in zip(sampled, report.scenes, strict=True):
        rows = np.flatnonzero(paths.scene_seeds == scene_seed)
        assert np.array_equal(sampled_of_scene, paths.targets[rows])
        assert len(sampled_of_scene) == len(outcome.sample_success)
        # The scene comes with the checker that judged its paths.
        assert scene.checker.config == EVALUATION
        assert np.array_equal(scene.scene.q_start, paths.inputs[rows[0], :DOF])
    with pytest.raises(ValueError, match="got an array of shape"):
        list(validator.sampled_paths(StraightLinesAsOnePath(arm3_training_data)))


class StraightLinesAsOnePath(StraightLines):
    """A model that returns one path where a list of paths is asked for."""

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        return super().sample(x, n, seed)[0]


def test_time_of_a_pass_is_measured_by_step(
    arm3_training_data: TrainingData,
    arm3: RobotConfig,
    fixtures_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validator = Validator(
        expert_of(arm3_training_data), arm3, EVALUATION, fixtures_root, samples=3, seed=0
    )
    stored = StoredPaths(arm3_training_data)
    paths = len(arm3_training_data.train.paths.targets)
    scenes = len(validator.scene_seeds)

    class Slow:
        def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
            time.sleep(0.01)
            return stored.sample(x, n, seed)

    assert validator.build_time > 0.0
    assert validator.last_pass_times == dict.fromkeys(PASS_STEPS, 0.0)
    assert validator.last_pass_checks == ()
    started = time.perf_counter()
    validator(Slow())
    elapsed = time.perf_counter() - started

    times = validator.last_pass_times
    assert tuple(times) == PASS_STEPS == ("sampling", "check", "labelling")
    # The sleep of the model is in the sampling, and in no other step.
    assert times["sampling"] >= 0.01 * scenes
    assert times["check"] > 0.0
    assert times["labelling"] > 0.0
    assert sum(times.values()) <= elapsed
    # One entry per judged path: its verdict and its time, which sum to the check step.
    checks = validator.last_pass_checks
    assert [success for success, _ in checks] == [True] * paths
    assert sum(seconds for _, seconds in checks) == pytest.approx(times["check"])

    # A slow judge shows in the check step, not in the labelling.
    def slow_judge(*arguments: object) -> bool:
        time.sleep(0.005)
        return path_is_valid(*arguments)

    monkeypatch.setattr(metrics_module, "path_is_valid", slow_judge)
    validator(stored)
    slowed = validator.last_pass_times
    # Bounds that hold on a loaded machine: no comparison of two passes by their clock.
    assert slowed["check"] >= 0.005 * paths
    assert slowed["labelling"] < slowed["check"]
    # The times are those of the last pass, not a sum over passes: no sleep in the model.
    assert slowed["sampling"] < times["sampling"]
    monkeypatch.undo()
    # A path outside the joint limits is refused by the judge at once and is not labelled.
    validator(Changed(arm3_training_data, 4, 1e7))
    assert validator.last_pass_times["labelling"] == 0.0
    assert validator.last_pass_times["check"] > 0.0
    assert [success for success, _ in validator.last_pass_checks] == [False] * scenes
    # A failed path that the judge was given has an entry with its verdict.
    validator(StraightLines(arm3_training_data))
    assert [success for success, _ in validator.last_pass_checks] == [False] * scenes
