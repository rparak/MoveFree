"""Tests of the evaluation config schema and of the shipped evaluation config."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import pytest

from movefree.config import (
    METHODS,
    ConfigError,
    DatasetConfig,
    EvaluationConfig,
    PostProcessingConfig,
    from_dict,
    load_config,
)


def valid_evaluation() -> dict:
    return {
        "method": "rrt_connect",
        "robot": "robots/ur5e.yaml",
        "scenes": "scenes/train.yaml",
        "collision": "collision/checker.yaml",
        "planner": "planners/rrt_connect.yaml",
        "postprocessing": "planners/postprocessing.yaml",
        "first_scene_seed": 800,
        "scene_count": 200,
        "planner_seed": 0,
        "warmup_queries": 5,
        "goal_tolerance": 1e-9,
        "trajectory_check_time_step": 0.00037,
    }


def with_value(name: str, value: object) -> dict:
    data = copy.deepcopy(valid_evaluation())
    data[name] = value
    return data


def test_valid_evaluation_config_is_loaded() -> None:
    config = from_dict(EvaluationConfig, valid_evaluation())

    assert config.method == "rrt_connect"
    assert config.postprocessing == Path("planners/postprocessing.yaml")
    assert config.scene_seeds == range(800, 1000)
    assert (config.warmup_queries, config.goal_tolerance) == (5, 1e-9)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("method", "prm", "expected one of 'rrt_connect'"),
        ("trajectory_check_time_step", 0.0, "trajectory_check_time_step must be positive"),
        ("first_scene_seed", -1, "first_scene_seed and planner_seed must not be negative"),
        ("planner_seed", -1, "first_scene_seed and planner_seed must not be negative"),
        ("scene_count", 0, "scene_count must be at least 1"),
        ("warmup_queries", -1, "warmup_queries must not be negative"),
        ("goal_tolerance", -1e-9, "goal_tolerance must be finite and not negative"),
        ("scene_count", 200.0, "expected int, got float"),
        ("time_limit", 5.0, "unknown key"),
    ],
)
def test_invalid_evaluation_values_are_rejected(name: str, value: object, message: str) -> None:
    with pytest.raises(ConfigError) as error:
        from_dict(EvaluationConfig, with_value(name, value))

    assert message in str(error.value)


def test_shipped_config_is_the_development_test_set(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "evaluation" / "development.yaml", EvaluationConfig)

    for name in ("robot", "scenes", "collision", "planner", "postprocessing"):
        assert (configs / getattr(config, name)).is_file()
    # The scenes of the test split of the development dataset, from the same scene config.
    dataset = load_config(configs / "datasets" / "development.yaml", DatasetConfig)
    (test_split,) = (split for split in dataset.splits if split.name == "test")
    assert config.scene_seeds == test_split.scene_seeds
    assert config.scenes == dataset.scenes
    assert config.scene_count == 200
    assert config.method in METHODS
    # The evaluation checks a trajectory at other samples than the post-processing did:
    # at a finer step that is not a whole part of that one.
    postprocessing = load_config(configs / config.postprocessing, PostProcessingConfig)
    ratio = postprocessing.time_parametrization.check_time_step / config.trajectory_check_time_step
    assert ratio > 1.0
    assert abs(ratio - round(ratio)) > 0.1


@pytest.mark.parametrize(
    ("name", "scenes", "first_scene_seed"),
    [
        ("development_v2", "scenes/train.yaml", 61000),
        ("ood_size_yaw", "scenes/ood.yaml", 0),
        ("ood_place", "scenes/ood_place.yaml", 0),
    ],
)
def test_shipped_sets_of_step_7_differ_from_the_first_in_their_scenes_only(
    repo_root: Path, name: str, scenes: str, first_scene_seed: int
) -> None:
    configs = repo_root / "configs" / "evaluation"
    first = load_config(configs / "development.yaml", EvaluationConfig)

    config = load_config(configs / f"{name}.yaml", EvaluationConfig)

    # 1,000 scenes each (owner, docs/DECISIONS.md, 2026-12-04); everything else as before.
    assert (config.scenes, config.first_scene_seed, config.scene_count) == (
        Path(scenes),
        first_scene_seed,
        1000,
    )
    assert config == dataclasses.replace(
        first,
        scenes=config.scenes,
        first_scene_seed=first_scene_seed,
        scene_count=config.scene_count,
    )


def test_development_test_set_of_step_7_is_the_test_split_of_its_dataset(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "evaluation" / "development_v2.yaml", EvaluationConfig)
    dataset = load_config(configs / "datasets" / "development_v2.yaml", DatasetConfig)

    (test_split,) = (split for split in dataset.splits if split.name == "test")
    assert config.scene_seeds == test_split.scene_seeds
    assert config.scenes == dataset.scenes


@pytest.mark.parametrize(
    ("name", "scenes", "first_scene_seed"),
    [
        ("final_test", "scenes/train.yaml", 121000),
        ("ood_size_yaw_final", "scenes/ood.yaml", 130000),
        ("ood_place_final", "scenes/ood_place.yaml", 140000),
    ],
)
def test_final_sets_differ_from_the_development_test_in_their_scenes_only(
    repo_root: Path, name: str, scenes: str, first_scene_seed: int
) -> None:
    configs = repo_root / "configs" / "evaluation"
    development = load_config(configs / "development_v2.yaml", EvaluationConfig)

    config = load_config(configs / f"{name}.yaml", EvaluationConfig)

    assert config == dataclasses.replace(
        development, scenes=Path(scenes), first_scene_seed=first_scene_seed, scene_count=1000
    )


def test_final_test_set_is_the_test_split_of_the_final_dataset(repo_root: Path) -> None:
    configs = repo_root / "configs"
    config = load_config(configs / "evaluation" / "final_test.yaml", EvaluationConfig)
    dataset = load_config(configs / "datasets" / "final.yaml", DatasetConfig)

    (test_split,) = (split for split in dataset.splits if split.name == "test")
    assert config.scene_seeds == test_split.scene_seeds
    assert config.scenes == dataset.scenes
