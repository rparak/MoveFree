"""Tests of the analysis config schema and of the shipped analysis config."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.config import (
    ClassSpreadConfig,
    CollisionConfig,
    ConfigError,
    InferenceTimingConfig,
    ModelAnalysisConfig,
    OverfitCheckConfig,
    TrainingConfig,
    from_dict,
    load_config,
)


def analysis(**changes: object) -> dict:
    return {
        "confidence_level": 0.9,
        "clearance_edges": [-0.02, 0.0],
        "candidate_counts": [1, 4, 16],
        "training_scenes": 700,
    } | changes


def test_valid_analysis_config_is_loaded() -> None:
    config = from_dict(ModelAnalysisConfig, analysis())

    assert config.confidence_level == 0.9
    assert config.clearance_edges == (-0.02, 0.0)
    assert config.candidate_counts == (1, 4, 16)
    assert config.training_scenes == 700


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"confidence_level": 1.0}, "confidence_level must lie in"),
        ({"confidence_level": 0.0}, "confidence_level must lie in"),
        ({"clearance_edges": []}, "at least one finite edge"),
        ({"clearance_edges": [0.0, -0.01]}, "must ascend"),
        ({"clearance_edges": [0.0, 0.0]}, "must ascend"),
        ({"candidate_counts": []}, "candidate_counts must list ascending numbers"),
        ({"candidate_counts": [0, 2]}, "candidate_counts must list ascending numbers"),
        ({"candidate_counts": [4, 2]}, "candidate_counts must list ascending numbers"),
        ({"candidate_counts": [2, 2]}, "candidate_counts must list ascending numbers"),
        ({"training_scenes": 0}, "training_scenes must be at least 1"),
    ],
)
def test_invalid_values_are_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ModelAnalysisConfig, analysis(**changes))


def test_shipped_analysis_config_fits_the_checker_of_the_evaluation(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "analysis" / "model.yaml", ModelAnalysisConfig)
    collision = load_config(configs / "collision" / "checker.yaml", CollisionConfig)

    # Wilson intervals at 95 %, as the owner asked for.
    assert config.confidence_level == 0.95
    # The bins end below the safety margin, and tell a penetration from a near miss.
    assert config.clearance_edges[-1] < collision.safety_margin
    assert 0.0 in config.clearance_edges
    assert config.clearance_edges[0] < 0.0


def overfit(**changes: object) -> dict:
    data = {
        "training": "training/mse.yaml",
        "analysis": "analysis/model.yaml",
        "scenes": 32,
        "expert_classes": 1,
        "epochs": 2000,
        "validation_every_epochs": 250,
    }
    return data | changes


def test_overfit_check_config_is_loaded_and_checked() -> None:
    config = from_dict(OverfitCheckConfig, overfit())

    assert config.training == Path("training/mse.yaml")
    assert (config.scenes, config.expert_classes, config.epochs) == (32, 1, 2000)
    for field in ("scenes", "expert_classes", "epochs", "validation_every_epochs"):
        with pytest.raises(ConfigError, match=f"{field} must be at least 1"):
            from_dict(OverfitCheckConfig, overfit(**{field: 0}))


def test_shipped_overfit_check_learns_scenes_of_one_class_of_the_baseline(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "analysis" / "overfit.yaml", OverfitCheckConfig)

    # One class per scene, so that nothing can be averaged within a scene.
    assert (config.scenes, config.expert_classes) == (32, 1)
    assert (configs / config.training).is_file()
    assert (configs / config.analysis).is_file()
    assert load_config(configs / config.training, TrainingConfig).model == "mse"
    # A pass after the last epoch at least, which is the one that is judged.
    assert config.validation_every_epochs <= config.epochs


def class_spread(**changes: object) -> dict:
    return {
        "robot": "robots/ur5e.yaml",
        "collision": "collision/checker.yaml",
        "analysis": "analysis/model.yaml",
        "dataset": "2026-12-01_1514_development",
        "splits": ["train", "validation"],
        "waypoints": 16,
    } | changes


def test_shipped_class_spread_measures_every_split_at_the_waypoints_of_the_training(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"

    config = load_config(configs / "analysis" / "class_spread.yaml", ClassSpreadConfig)

    training = load_config(configs / "training" / "mse.yaml", TrainingConfig)
    # The targets that are averaged are those a model is trained on: same dataset, same K.
    assert config.dataset == training.data.dataset
    assert config.waypoints == training.data.waypoints
    assert config.collision == training.collision
    assert config.splits == ("train", "validation", "test")
    for path in (config.robot, config.collision, config.analysis):
        assert (configs / path).is_file()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"splits": []}, "at least one split and none twice"),
        ({"splits": ["train", "train"]}, "at least one split and none twice"),
        ({"splits": ["train", "../test"]}, "splits must hold names"),
        ({"dataset": "data/development"}, "dataset must hold names"),
        ({"waypoints": 1}, "waypoints must be at least 2"),
    ],
)
def test_invalid_class_spread_config_is_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ClassSpreadConfig, class_spread(**changes))


def test_shipped_inference_timing_measures_the_cpu_with_one_thread_and_the_gpu(
    repo_root: Path,
) -> None:
    config = load_config(
        repo_root / "configs" / "analysis" / "inference.yaml", InferenceTimingConfig
    )

    # IL inference on the CPU and on the GPU of the Mac (owner, docs/DECISIONS.md,
    # 2026-12-08); one thread on the CPU, as in every timed run of the learned planners.
    assert config.devices == ("cpu", "mps")
    assert config.cpu_threads == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"devices": []}, "at least one device and none twice"),
        ({"devices": ["cpu", "cpu"]}, "at least one device and none twice"),
        ({"devices": ["tpu"]}, "expected one of"),
        ({"devices": ["mps", "cpu"]}, "the first device must be cpu"),
        ({"cpu_threads": 0}, "cpu_threads must be at least 1"),
        ({"warmup_scenes": 5}, "unknown key"),
    ],
)
def test_invalid_inference_timing_config_is_rejected(changes: dict, message: str) -> None:
    data = {"devices": ["cpu", "mps"], "cpu_threads": 1} | changes
    with pytest.raises(ConfigError, match=message):
        from_dict(InferenceTimingConfig, data)
