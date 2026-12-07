"""Tests of the dataset config schema and of the shipped dataset config."""

from __future__ import annotations

import copy
import dataclasses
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


def test_shipped_development_config_is_valid(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "datasets" / "development.yaml", DatasetConfig)

    # The configs it names exist, and the development test set has 200 scenes.
    for name in ("robot", "scenes", "collision", "planner"):
        assert (configs / getattr(config, name)).is_file()
    scenes = {split.name: split.scene_count for split in config.splits}
    assert scenes["test"] == 200
    assert sum(scenes.values()) * config.planner_seeds == 5000
    # The expert plans with twice the margin of the evaluation, and the scenes keep that
    # much at start and goal, so that it can plan in every one of them.
    collision = load_config(configs / config.collision, CollisionConfig)
    scenes = load_config(configs / config.scenes, SceneConfig)
    assert config.expert_safety_margin == 0.02 == 2.0 * collision.safety_margin
    assert scenes.endpoint_clearance >= config.expert_safety_margin


@pytest.mark.parametrize("iterations", [50, 200, 500])
def test_shipped_shortcut_samples_differ_from_the_development_dataset_in_the_shortcut_only(
    repo_root: Path, iterations: int
) -> None:
    configs = repo_root / "configs"

    sample = load_config(configs / "datasets" / f"shortcut_{iterations}.yaml", DatasetConfig)
    development = load_config(configs / "datasets" / "development.yaml", DatasetConfig)

    # The same robot, scenes, checker, planner seeds, margin of the expert and checked
    # waypoints as the development dataset, on its first 200 training scenes.
    for field in ("robot", "scenes", "collision", "planner_seeds", "checked_waypoints"):
        assert getattr(sample, field) == getattr(development, field), field
    assert sample.expert_safety_margin == development.expert_safety_margin == 0.02
    (split,) = sample.splits
    (train,) = (other for other in development.splits if other.name == "train")
    assert (split.name, split.first_scene_seed) == ("train", train.first_scene_seed)
    assert split.scene_count == 200 <= train.scene_count
    # The planner is that of the development dataset but for its shortcut iterations.
    planner = load_config(configs / sample.planner, RRTConnectPlannerConfig)
    expert = load_config(configs / development.planner, RRTConnectPlannerConfig)
    assert planner.shortcut.max_iterations == iterations
    assert dataclasses.replace(planner, shortcut=expert.shortcut) == expert
    assert expert.shortcut.max_iterations == 50
    assert (sample.planner == development.planner) == (iterations == 50)


def test_shipped_development_dataset_of_step_7(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "datasets" / "development_v2.yaml", DatasetConfig)
    large = load_config(configs / "datasets" / "development_large.yaml", DatasetConfig)

    # The scenes with the box along the motion, 20 planner seeds, the expert of before.
    assert config.scenes == Path("scenes/train.yaml")
    assert config.planner_seeds == 20
    for field in ("robot", "collision", "planner", "checked_waypoints", "expert_safety_margin"):
        assert getattr(config, field) == getattr(large, field), field
    splits = {split.name: split for split in config.splits}
    assert {
        name: (split.first_scene_seed, split.scene_count) for name, split in splits.items()
    } == {
        "train": (40000, 20000),
        "validation": (60000, 1000),
        "test": (61000, 1000),
    }
    # Below the final sets and disjoint from the seeds of every other shipped dataset.
    seeds = [seed for split in config.splits for seed in split.scene_seeds]
    assert len(set(seeds)) == len(seeds) and max(seeds) < 100000
    for other in sorted((configs / "datasets").glob("*.yaml")):
        if other.name == "development_v2.yaml":
            continue
        dataset = load_config(other, DatasetConfig)
        used = {seed for split in dataset.splits for seed in split.scene_seeds}
        assert used.isdisjoint(seeds), other.name


@pytest.mark.parametrize(
    ("dataset", "evaluation"),
    [("ood_size_yaw_development", "ood_size_yaw"), ("ood_place_development", "ood_place")],
)
def test_ood_development_datasets_hold_the_scenes_of_their_benchmark(
    repo_root: Path, dataset: str, evaluation: str
) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "datasets" / f"{dataset}.yaml", DatasetConfig)
    benchmark = load_config(configs / "evaluation" / f"{evaluation}.yaml", EvaluationConfig)
    development = load_config(configs / "datasets" / "development_v2.yaml", DatasetConfig)

    # The scenes of the benchmark: the same scene config, robot, checker and seeds.
    for field in ("scenes", "robot", "collision"):
        assert getattr(config, field) == getattr(benchmark, field), field
    (split,) = config.splits
    assert (split.first_scene_seed, split.scene_count) == (
        benchmark.first_scene_seed,
        benchmark.scene_count,
    )
    # The expert of development_v2, with the five planner seeds of the surveys.
    for field in ("planner", "checked_waypoints", "expert_safety_margin"):
        assert getattr(config, field) == getattr(development, field), field
    assert config.planner_seeds == 5


def test_final_dataset_has_the_expert_of_development_v2_on_scenes_of_its_own(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "datasets" / "final.yaml", DatasetConfig)
    development = load_config(configs / "datasets" / "development_v2.yaml", DatasetConfig)

    # The scenes, expert and planner seeds of development_v2; 20,000 training scenes
    # (docs/DECISIONS.md, 2026-12-06).
    for field in (
        "robot",
        "scenes",
        "collision",
        "planner",
        "planner_seeds",
        "checked_waypoints",
        "expert_safety_margin",
    ):
        assert getattr(config, field) == getattr(development, field), field
    assert {split.name: (split.first_scene_seed, split.scene_count) for split in config.splits} == {
        "train": (100000, 20000),
        "validation": (120000, 1000),
        "test": (121000, 1000),
    }


def test_final_sets_start_at_100000_and_share_no_scene_seed(repo_root: Path) -> None:
    configs = repo_root / "configs" / "datasets"
    final = ("final.yaml", "ood_size_yaw_final.yaml", "ood_place_final.yaml")
    seeds = {
        name: [
            seed
            for split in load_config(configs / name, DatasetConfig).splits
            for seed in split.scene_seeds
        ]
        for name in final
    }

    every = [seed for found in seeds.values() for seed in found]
    assert min(every) >= 100000
    assert len(set(every)) == len(every)
    for other in sorted(configs.glob("*.yaml")):
        if other.name in final:
            continue
        dataset = load_config(other, DatasetConfig)
        used = {seed for split in dataset.splits for seed in split.scene_seeds}
        assert used.isdisjoint(every), other.name


@pytest.mark.parametrize("name", ["ood_size_yaw", "ood_place"])
def test_final_ood_datasets_hold_the_scenes_of_their_benchmark(repo_root: Path, name: str) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "datasets" / f"{name}_final.yaml", DatasetConfig)
    development = load_config(configs / "datasets" / f"{name}_development.yaml", DatasetConfig)
    benchmark = load_config(configs / "evaluation" / f"{name}_final.yaml", EvaluationConfig)

    # The development set of the same kind on the seeds of the final benchmark.
    (split,) = config.splits
    assert split.name == "test"
    assert (split.first_scene_seed, split.scene_count) == (
        benchmark.first_scene_seed,
        benchmark.scene_count,
    )
    for field in ("scenes", "robot", "collision"):
        assert getattr(config, field) == getattr(benchmark, field), field
    assert config == dataclasses.replace(development, splits=config.splits)
