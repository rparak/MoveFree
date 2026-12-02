"""Tests of the analysis config schema and of the shipped analysis config."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    ModelAnalysisConfig,
    OverfitCheckConfig,
    TrainingConfig,
    from_dict,
    load_config,
)


def test_valid_analysis_config_is_loaded() -> None:
    config = from_dict(
        ModelAnalysisConfig, {"confidence_level": 0.9, "clearance_edges": [-0.02, 0.0]}
    )

    assert config.confidence_level == 0.9
    assert config.clearance_edges == (-0.02, 0.0)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"confidence_level": 1.0, "clearance_edges": [0.0]}, "confidence_level must lie in"),
        ({"confidence_level": 0.0, "clearance_edges": [0.0]}, "confidence_level must lie in"),
        ({"confidence_level": 0.95, "clearance_edges": []}, "at least one finite edge"),
        ({"confidence_level": 0.95, "clearance_edges": [0.0, -0.01]}, "must ascend"),
        ({"confidence_level": 0.95, "clearance_edges": [0.0, 0.0]}, "must ascend"),
    ],
)
def test_invalid_values_are_rejected(data: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ModelAnalysisConfig, data)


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
