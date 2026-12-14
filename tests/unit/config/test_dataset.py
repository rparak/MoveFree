"""Tests of the dataset config schema and of the shipped dataset config."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    DatasetConfig,
    EvaluationConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    SplitConfig,
    from_dict,
    load_config,
)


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


def test_final_sets_start_at_100000_and_share_no_scene_seed(repo_root: Path) -> None:
    configs = repo_root / "configs"
    dataset = load_config(configs / "datasets" / "final.yaml", DatasetConfig)
    seeds = [seed for split in dataset.splits for seed in split.scene_seeds]
    for name in ("ood_size_yaw_final", "ood_place_final"):
        ood = load_config(configs / "evaluation" / f"{name}.yaml", EvaluationConfig)
        seeds += list(ood.scene_seeds)

    assert min(seeds) >= 100000
    assert len(set(seeds)) == len(seeds)


def test_final_dataset_is_the_one_of_the_published_models(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "datasets" / "final.yaml", DatasetConfig)

    for name in ("robot", "scenes", "collision", "planner"):
        assert (configs / getattr(config, name)).is_file()
    assert config.scenes == Path("scenes/train.yaml")
    assert (config.planner_seeds, config.checked_waypoints) == (20, 16)
    assert {split.name: (split.first_scene_seed, split.scene_count) for split in config.splits} == {
        "train": (100000, 20000),
        "validation": (120000, 1000),
        "test": (121000, 1000),
    }
    # The expert shortens its paths with 50 random shortcuts.
    planner = load_config(configs / config.planner, RRTConnectPlannerConfig)
    assert planner.shortcut.max_iterations == 50
    # The expert plans with twice the margin of the evaluation, and the scenes keep that
    # much at start and goal, so that it can plan in every one of them.
    collision = load_config(configs / config.collision, CollisionConfig)
    scenes = load_config(configs / config.scenes, SceneConfig)
    assert config.expert_safety_margin == 0.02 == 2.0 * collision.safety_margin
    assert scenes.endpoint_clearance >= config.expert_safety_margin
