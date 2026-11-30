"""Tests of the dataset config schema and of the shipped dataset config."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import pytest

from movefree.config import ConfigError, DatasetConfig, SplitConfig, from_dict, load_config


def valid_dataset() -> dict:
    return {
        "robot": "robots/ur5e.yaml",
        "scenes": "scenes/train.yaml",
        "collision": "collision/checker.yaml",
        "planner": "planners/rrt_connect.yaml",
        "planner_seeds": 5,
        "checked_waypoints": 16,
        "expert_safety_margin": None,
        "splits": [
            {"name": "train", "first_scene_seed": 0, "scene_count": 70},
            {"name": "validation", "first_scene_seed": 70, "scene_count": 10},
            {"name": "test", "first_scene_seed": 100, "scene_count": 20},
        ],
    }


def with_value(path: tuple[str | int, ...], value: object) -> dict:
    data = copy.deepcopy(valid_dataset())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_dataset_config_is_loaded() -> None:
    config = from_dict(DatasetConfig, valid_dataset())

    assert config.scenes == Path("scenes/train.yaml")
    assert (config.planner_seeds, config.checked_waypoints) == (5, 16)
    assert config.expert_safety_margin is None
    assert (
        from_dict(DatasetConfig, with_value(("expert_safety_margin",), 0.02)).expert_safety_margin
        == 0.02
    )
    assert config.splits[1] == SplitConfig("validation", 70, 10)
    assert config.splits[1].scene_seeds == range(70, 80)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("planner_seeds",), 0, "planner_seeds must be at least 1"),
        (("checked_waypoints",), 1, "checked_waypoints must be at least 2"),
        (("checked_waypoints",), 16.0, "expected int, got float"),
        (("expert_safety_margin",), -0.01, "expert_safety_margin must not be negative"),
        (("expert_safety_margin",), "0.02", "expected float, got str"),
        (("splits",), [], "splits must list at least one set of scenes"),
        (("splits", 0, "name"), "Train", "name must consist of lowercase letters"),
        (("splits", 0, "first_scene_seed"), -1, "first_scene_seed must not be negative"),
        (("splits", 0, "scene_count"), 0, "scene_count must be at least 1"),
        (("splits", 1, "name"), "train", "the names of the splits must differ"),
        # One scene too many in the first set: seed 70 would be in two sets.
        (("splits", 0, "scene_count"), 71, "the splits 'train' and 'validation' overlap"),
        (("splits", 2, "first_scene_seed"), 79, "the splits 'validation' and 'test' overlap"),
        (("robot",), "", "path must not be empty"),
        (("seed",), 0, "unknown key"),
    ],
)
def test_invalid_dataset_values_are_rejected(
    path: tuple[str | int, ...], value: object, message: str
) -> None:
    with pytest.raises(ConfigError) as error:
        from_dict(DatasetConfig, with_value(path, value))

    assert message in str(error.value)


def test_splits_may_be_listed_in_any_order() -> None:
    data = valid_dataset()
    data["splits"].reverse()

    assert [split.name for split in from_dict(DatasetConfig, data).splits] == [
        "test",
        "validation",
        "train",
    ]


def test_shipped_development_config_is_valid(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "datasets" / "development.yaml", DatasetConfig)

    # The configs it names exist, and the development test set has 200 scenes.
    for name in ("robot", "scenes", "collision", "planner"):
        assert (configs / getattr(config, name)).is_file()
    scenes = {split.name: split.scene_count for split in config.splits}
    assert scenes["test"] == 200
    assert sum(scenes.values()) * config.planner_seeds == 5000
    # The expert plans with the margin of the evaluation.
    assert config.expert_safety_margin is None


def test_expert_margin_experiment_differs_from_the_development_config_in_the_margin_only(
    repo_root: Path,
) -> None:
    datasets = repo_root / "configs" / "datasets"
    development = load_config(datasets / "development.yaml", DatasetConfig)
    experiment = load_config(datasets / "development_expert_margin.yaml", DatasetConfig)

    assert experiment.expert_safety_margin == 0.02
    assert dataclasses.replace(experiment, expert_safety_margin=None) == development
