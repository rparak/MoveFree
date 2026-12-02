"""Tests of the training config schema and of the shipped training configs."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    OptimizationConfig,
    TrainingConfig,
    from_dict,
    load_config,
    to_data,
)


def valid_training() -> dict:
    return {
        "model": "mse",
        "robot": "robots/ur5e.yaml",
        "collision": "collision/checker.yaml",
        "data": {
            "dataset": "2026-12-01_1514_development",
            "train_split": "train",
            "validation_split": "validation",
            "waypoints": 16,
            "selection": "one_per_class",
            "train_scene_fraction": 0.5,
        },
        "seed": 3,
        "device": "cpu",
        "network": {"hidden_sizes": [64, 32]},
        "optimization": {"learning_rate": 1.0e-3, "batch_size": 32, "epochs": 10},
        "validation": {"samples": 8, "every_epochs": 5},
    }


def with_value(path: tuple[str, ...], value: object) -> dict:
    data = copy.deepcopy(valid_training())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_training_config_is_loaded_and_survives_the_way_back() -> None:
    config = from_dict(TrainingConfig, valid_training())

    assert config.robot == Path("robots/ur5e.yaml")
    assert (config.data.waypoints, config.data.selection) == (16, "one_per_class")
    assert config.data.train_scene_fraction == 0.5
    assert (config.seed, config.device) == (3, "cpu")
    assert config.model == "mse"
    assert config.network.hidden_sizes == (64, 32)
    assert config.optimization == OptimizationConfig(learning_rate=1e-3, batch_size=32, epochs=10)
    assert (config.validation.samples, config.validation.every_epochs) == (8, 5)
    assert from_dict(TrainingConfig, to_data(config)) == config
    for device in ("mps", "cuda"):
        assert from_dict(TrainingConfig, with_value(("device",), device)).device == device
    for selection in ("all", "shortest_per_class"):
        config = from_dict(TrainingConfig, with_value(("data", "selection"), selection))
        assert config.data.selection == selection


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        # A path of two waypoints has no inner waypoint to predict.
        (("data", "waypoints"), 2, "waypoints must be at least 3"),
        (("data", "train_scene_fraction"), 0.0, r"train_scene_fraction must lie in \(0, 1\]"),
        (("data", "train_scene_fraction"), 1.5, r"train_scene_fraction must lie in \(0, 1\]"),
        (("data", "validation_split"), "train", "train_split and validation_split must differ"),
        (
            ("data", "selection"),
            "shortest",
            "expected one of 'all', 'one_per_class', 'shortest_per_class'",
        ),
        # A name, not a path: the folder is looked up in the data directory.
        (("data", "dataset"), "data/development", "dataset must be a name"),
        (("data", "dataset"), "../development", "dataset must be a name"),
        (("data", "train_split"), "", "train_split must be a name"),
        (("seed",), -1, "seed must not be negative"),
        (("model",), "cvae", "expected one of 'mse'"),
        (("network", "hidden_sizes"), [], "hidden_sizes must list at least one layer"),
        (("network", "hidden_sizes"), [64, 0], "hidden_sizes must list at least one layer"),
        (("optimization", "learning_rate"), 0.0, "learning_rate must be positive"),
        (("optimization", "batch_size"), 0, "batch_size must be at least 1"),
        (("optimization", "epochs"), 0, "epochs must be at least 1"),
        (("validation", "samples"), 0, "samples must be at least 1"),
        (("validation", "every_epochs"), 0, "every_epochs must be at least 1"),
        (("device",), "gpu", "expected one of 'cpu', 'mps', 'cuda'"),
    ],
)
def test_invalid_values_are_rejected(path: tuple[str, ...], value: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(TrainingConfig, with_value(path, value))


def test_shipped_mse_config_holds_the_decided_defaults(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "training" / "mse.yaml", TrainingConfig)

    # The owner's starting values (docs/DECISIONS.md, 2026-12-02): the development
    # dataset, K = 16, one path per homotopy class, all training scenes, the CPU.
    assert config.data.dataset == "2026-12-01_1514_development"
    assert (config.data.train_split, config.data.validation_split) == ("train", "validation")
    assert (config.data.waypoints, config.data.selection) == (16, "one_per_class")
    assert config.data.train_scene_fraction == 1.0
    assert config.device == "cpu"
    assert config.model == "mse"
    # Three hidden layers of 512, learning rate 1e-3, batches of 128, 300 epochs: the
    # starting values that the owner confirmed.
    assert config.network.hidden_sizes == (512, 512, 512)
    assert config.optimization == OptimizationConfig(1e-3, 128, 300)
    # N = 8 for the any-of-N success rate, and a validation pass at least every 10 epochs.
    assert config.validation.samples == 8
    assert config.validation.every_epochs <= 10
    # The targets are checked with the margin of the evaluation.
    assert (configs / config.robot).is_file()
    assert load_config(configs / config.collision, CollisionConfig).safety_margin == 0.01
