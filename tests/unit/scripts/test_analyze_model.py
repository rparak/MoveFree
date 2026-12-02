"""Tests of the parts of scripts/analyze_model.py that need no stored run."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    SplitConfig,
    from_dict,
)
from movefree.learning import (
    AnalysisError,
    DatasetWorker,
    Validator,
    diagnose_pass,
    load_expert_paths,
    load_split,
    summarize_deviations,
    summarize_failures,
    write_dataset,
)

EVALUATION = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
EDGES = (-0.04, -0.02, -0.01, 0.0, 0.005)
WAYPOINTS = 10
DOF = 3


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("analyze_model")


class Stored:
    """A model that returns the stored targets of a scene, or straight lines through the box."""

    def __init__(self, inputs: np.ndarray, targets: np.ndarray, straight: bool = False) -> None:
        self.inputs, self.targets, self.straight = inputs, targets, straight

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        if self.straight:
            return np.linspace(x[:DOF], x[DOF : 2 * DOF], WAYPOINTS)[None]
        return self.targets[(self.inputs == x).all(axis=1)][:n]


class FirstOf:
    """The first path that another model returns for a scene."""

    def __init__(self, model: Stored) -> None:
        self.model = model

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        return self.model.sample(x, n, seed)[:1]


class FarOut:
    """The paths of another model with one waypoint far outside the joint limits."""

    def __init__(self, model: Stored) -> None:
        self.model = model

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        paths = self.model.sample(x, n, seed).copy()
        paths[:, 4, 0] = 1e9
        return paths


@pytest.fixture(scope="module")
def validation(
    arm3: RobotConfig,
    arm3_scenes: Callable[[], dict],
    fixtures_root: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Validator, Stored, Stored]:
    """A validator on six scenes of the test arm, with a model of free and one of blocked paths."""
    planner = RRTConnectPlannerConfig(
        time_limit=5.0,
        rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
        shortcut=ShortcutConfig(max_iterations=20),
    )
    worker = DatasetWorker(
        arm3,
        from_dict(SceneConfig, arm3_scenes()),
        EVALUATION,
        planner,
        WAYPOINTS,
        2.0 * EVALUATION.safety_margin,
        fixtures_root,
    )
    records = [record for seed in range(6) for record in worker.generate(seed, (0, 1))]
    directory = tmp_path_factory.mktemp("analysis_data")
    write_dataset(directory, records, (SplitConfig("validation", 0, 6),), WAYPOINTS, {"name": "a"})
    split = load_split(directory, "validation", waypoints=WAYPOINTS)
    validator = Validator(
        load_expert_paths(directory, "validation"), arm3, EVALUATION, fixtures_root, 2, seed=0
    )
    free = Stored(split.inputs, split.targets)
    return validator, free, Stored(split.inputs, split.targets, straight=True)


def test_failures_of_a_pass_are_diagnosed_and_agree_with_its_verdicts(
    validation: tuple[Validator, Stored, Stored],
) -> None:
    validator, free, blocked = validation

    of_free = summarize_failures(diagnose_pass(validator, free, validator(free)), EDGES, 0.01)
    of_blocked = summarize_failures(
        diagnose_pass(validator, blocked, validator(blocked)), EDGES, 0.01
    )

    assert (of_free["paths"], of_free["failed"]) == (12, 0)
    assert (of_blocked["paths"], of_blocked["failed"]) == (6, 6)
    assert of_blocked["by_reasons"] == {"obstacle": 6}
    at_box = of_blocked["obstacle"]
    assert at_box["link_through_obstacle"] + at_box["without_a_link_through"]["paths"] == 6
    assert at_box["without_a_link_through"]["not_touching"] == 0


def test_verdict_without_a_matching_reason_ends_the_analysis(
    validation: tuple[Validator, Stored, Stored],
) -> None:
    validator, free, blocked = validation
    # The verdicts of the free paths with the samples of the blocked model, and the reverse.
    successes = validator(free)
    one_each = dataclasses.replace(
        successes,
        scenes=tuple(
            dataclasses.replace(
                scene,
                sample_success=scene.sample_success[:1],
                sample_classes=scene.sample_classes[:1],
            )
            for scene in successes.scenes
        ),
    )

    with pytest.raises(AnalysisError, match="calls a path successful, the reasons found"):
        diagnose_pass(validator, blocked, one_each)
    failures = validator(blocked)
    limited = FirstOf(free)
    with pytest.raises(AnalysisError, match="calls a path failed, the reasons found"):
        diagnose_pass(validator, limited, failures)


def test_times_of_a_pass_are_reported_per_scene_and_per_path(
    script: ModuleType, validation: tuple[Validator, Stored, Stored]
) -> None:
    validator, free, blocked = validation
    report = validator(free)

    times = script.pass_times(validator, report)
    by_verdict = script.check_times(validator)

    assert (times["scenes"], times["paths"], times["judged_paths"]) == (6, 12, 12)
    assert times["rebuilding_the_scenes_s"] == validator.build_time
    assert times["rebuilding_per_scene_s"] == pytest.approx(validator.build_time / 6)
    last = validator.last_pass_times
    assert times["check_s"] == last["check"]
    assert times["check_per_path_s"] == pytest.approx(last["check"] / 12)
    assert times["labelling_per_path_s"] == pytest.approx(last["labelling"] / 12)
    assert times["sampling_per_scene_s"] == pytest.approx(last["sampling"] / 6)
    assert times["pass_s"] == pytest.approx(sum(last.values()))
    assert by_verdict["successful_paths"]["paths"] == 12
    assert by_verdict["successful_paths"]["mean_check_s"] == pytest.approx(last["check"] / 12)
    assert by_verdict["failed_paths"] == {"paths": 0, "mean_check_s": None}
    # The times are those of the checks of the pass itself, by their verdict.
    blocked_report = validator(blocked)
    of_blocked = script.check_times(validator)
    assert of_blocked["successful_paths"] == {"paths": 0, "mean_check_s": None}
    assert of_blocked["failed_paths"]["paths"] == 6
    assert of_blocked["failed_paths"]["mean_check_s"] == pytest.approx(
        validator.last_pass_times["check"] / 6
    )
    # A path outside the joint limits is failed without the judge: it is a path of the
    # pass, but not a judged one, and it is in neither mean.
    far = FarOut(blocked)
    far_report = validator(far)
    far_times = script.pass_times(validator, far_report)
    assert (far_times["paths"], far_times["judged_paths"]) == (6, 0)
    assert far_times["check_per_path_s"] is None
    assert script.check_times(validator) == {
        "successful_paths": {"paths": 0, "mean_check_s": None},
        "failed_paths": {"paths": 0, "mean_check_s": None},
    }
    assert len(blocked_report.scenes) == 6


def test_what_is_not_a_run_of_the_training_script_is_refused_without_a_folder(
    script: ModuleType, tmp_path: Path
) -> None:
    cases = {
        "analysis": ("script: analyze_model.py\ntraining: {}\nrobot: {}\ncollision: {}\n", "{}"),
        "no_collision": ("script: train.py\ntraining: {}\nrobot: {}\n", '{"selected": {}}'),
        "no_selected": ("script: train.py\ntraining: {}\nrobot: {}\ncollision: {}\n", "{}"),
        "empty": ("", '{"selected": {}}'),
        "broken": ("script: [train.py\n", '{"selected": {}}'),
    }
    for name, (config, metrics) in cases.items():
        run = tmp_path / name
        run.mkdir()
        (run / "config.yaml").write_text(config, encoding="utf-8")
        (run / "metrics.json").write_text(metrics, encoding="utf-8")

        code = script.main(
            ["--run", str(run), "--name", "analysis", "--runs-dir", str(tmp_path / "runs")]
        )

        assert code == 1, name
    assert not (tmp_path / "runs").exists()


def test_paths_of_a_model_are_compared_with_the_expert_by_how_far_they_leave_the_straight_motion(
    validation: tuple[Validator, Stored, Stored],
) -> None:
    validator, free, blocked = validation
    scene_seeds = np.array(
        [
            seed
            for seed, x in zip(validator.scene_seeds, np.unique(free.inputs, axis=0), strict=True)
            for _ in range(int((free.inputs == x).all(axis=1).sum()))
        ]
    )
    order = np.lexsort((np.arange(len(free.inputs)),))
    expert_paths = free.targets[order]
    # The scene seed of every stored path, in the order of the stored paths.
    seeds_of_paths = np.array(
        [
            validator.scene_seeds[
                next(
                    index
                    for index, (_, scene, _) in enumerate(validator.sampled_paths(free))
                    if np.array_equal(scene.scene.q_start, x[:DOF])
                    and np.array_equal(scene.scene.q_goal, x[DOF : 2 * DOF])
                )
            ]
            for x in free.inputs
        ]
    )
    assert sorted(seeds_of_paths.tolist()) == sorted(scene_seeds.tolist())

    of_expert = summarize_deviations(validator, free, validator(free), seeds_of_paths, expert_paths)
    of_straight = summarize_deviations(
        validator, blocked, validator(blocked), seeds_of_paths, expert_paths
    )

    # The model that returns the paths of the expert: every path is one of them.
    assert of_expert["all"]["paths"] == of_expert["successful"]["paths"] == 12
    assert of_expert["failed"]["paths"] == 0
    assert of_expert["failed"]["deviation_rad"] is None
    assert of_expert["expert"]["paths"] == 12
    assert of_expert["all"]["deviation_rad"] == of_expert["expert"]["deviation_rad"]
    assert of_expert["all"]["ratio_to_the_smallest_of_the_expert"]["min"] == pytest.approx(1.0)
    assert of_expert["all"]["below_every_expert_path"] == 0
    assert of_expert["all"]["deviation_rad"]["min"] > 0.0
    # The straight motion does not leave itself: a ratio of 0, below every path of the expert.
    assert of_straight["failed"]["paths"] == 6
    assert of_straight["all"]["deviation_rad"]["max"] == pytest.approx(0.0, abs=1e-12)
    assert of_straight["all"]["ratio_to_the_mean_of_the_expert"]["max"] == pytest.approx(0.0)
    assert of_straight["all"]["below_every_expert_path"] == 6
    assert of_straight["successful"]["paths"] == 0


def test_rates_of_a_stored_model_are_read_from_its_own_record(script: ModuleType) -> None:
    rates = {"any_of_n_success": 0.5, "per_sample_success": 0.25, "class_coverage": 0.4}
    other = {"any_of_n_success": 0.3, "per_sample_success": 0.3, "class_coverage": 0.2}
    metrics = {
        # The selected epoch with its full validation, the last one with its rates.
        "selected": {"epoch": 60, "validation": rates | {"scenes": 100, "classes": {}}},
        "last_epoch": {"epoch": 300, "validation": other},
    }

    assert script.recorded_rates(metrics, "selected", 60) == rates
    assert script.recorded_rates(metrics, "last_epoch", 300) == other
    # The two stored models of a run, each with its file and its record.
    assert script.CHECKPOINTS == {
        "selected": ("checkpoint.pt", "selected"),
        "last": ("checkpoint_last.pt", "last_epoch"),
    }
    # A checkpoint of another epoch than its record is not the model that was recorded.
    with pytest.raises(AnalysisError, match="epoch 300, the record 'selected' .* epoch 60"):
        script.recorded_rates(metrics, "selected", 300)
    with pytest.raises(AnalysisError, match="epoch 60, the record 'last_epoch' .* epoch 300"):
        script.recorded_rates(metrics, "last_epoch", 60)
