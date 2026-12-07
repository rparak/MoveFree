"""Tests of the scene and collision config schemas and of the shipped config files."""

from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    Interval,
    SceneConfig,
    from_dict,
    load_config,
)


def valid_scene() -> dict:
    return {
        "obstacle": {
            "thickness": [{"min": 0.02, "max": 0.10}],
            "width": [{"min": 0.2, "max": 0.5}],
            "height": [{"min": 0.2, "max": 0.5}],
            "yaw": [{"min": -0.5, "max": 0.5}],
            "path_fraction": [{"min": 0.2, "max": 0.35}, {"min": 0.65, "max": 0.8}],
            "max_center_offset": 0.5,
        },
        "endpoint_clearance": 0.02,
        "reject_unreachable_goal": True,
        "max_pair_attempts": 100,
        "max_size_attempts": 5,
    }


def with_value(path: tuple[str | int, ...], value: object) -> dict:
    data = copy.deepcopy(valid_scene())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_scene_config_is_loaded() -> None:
    config = from_dict(SceneConfig, valid_scene())

    assert config.obstacle.path_fraction == (Interval(0.2, 0.35), Interval(0.65, 0.8))
    assert config.obstacle.path_fraction[0].length == pytest.approx(0.15)
    assert config.obstacle.max_center_offset == 0.5
    assert config.reject_unreachable_goal is True
    assert config.endpoint_clearance == 0.02
    assert (config.max_pair_attempts, config.max_size_attempts) == (100, 5)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("obstacle", "thickness"), [], "thickness must list at least one interval"),
        (("obstacle", "width", 0, "min"), 0.0, "width must be positive"),
        (("obstacle", "height", 0, "min"), -0.1, "height must be positive"),
        (("obstacle", "height", 0), {"min": 0.5, "max": 0.2}, r"min \(0.5\) must not be larger"),
        (("obstacle", "yaw", 0, "max"), 4.0, r"yaw must lie within \[-pi, pi\]"),
        (("obstacle", "path_fraction", 0, "min"), 0.0, "path_fraction must lie strictly between"),
        (("obstacle", "path_fraction", 1, "max"), 1.0, "path_fraction must lie strictly between"),
        (("obstacle", "path_fraction"), [], "path_fraction must list at least one interval"),
        (("obstacle", "max_center_offset"), 1.0, r"max_center_offset must lie within \[0, 1\)"),
        (("obstacle", "max_center_offset"), -0.1, r"max_center_offset must lie within \[0, 1\)"),
        (("obstacle", "distance_from_base"), [{"min": 0.3, "max": 0.6}], "unknown key"),
        (("reject_unreachable_goal",), "yes", "expected bool, got str"),
        (("max_pair_attempts",), 0, "max_pair_attempts must be at least 1"),
        (("max_size_attempts",), 0, "max_size_attempts must be at least 1"),
        (("endpoint_clearance",), -0.01, "endpoint_clearance must be finite and not negative"),
        (("endpoint_clearance",), float("inf"), "expected a finite number"),
        (("max_size_attempts",), 2.5, "expected int, got float"),
        (("obstacle_count",), {"min": 1, "max": 3}, "unknown key"),
    ],
)
def test_invalid_scene_value_is_rejected(
    path: tuple[str | int, ...], value: object, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(SceneConfig, with_value(path, value))


def test_box_may_be_centered_on_the_tool_position() -> None:
    config = from_dict(SceneConfig, with_value(("obstacle", "max_center_offset"), 0.0))

    assert config.obstacle.max_center_offset == 0.0


def test_interval_may_fix_a_value() -> None:
    assert Interval(0.3, 0.3).length == 0.0


def test_valid_collision_config_is_loaded() -> None:
    config = from_dict(
        CollisionConfig,
        {"max_joint_step": 0.01, "safety_margin": 0.0, "clearance_cutoff": 0.5},
    )

    assert config == CollisionConfig(max_joint_step=0.01, safety_margin=0.0, clearance_cutoff=0.5)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("max_joint_step", 0.0, "max_joint_step must be positive"),
        ("max_joint_step", -0.01, "max_joint_step must be positive"),
        ("safety_margin", -0.001, "safety_margin must not be negative"),
        ("clearance_cutoff", 0.01, "clearance_cutoff .* must be larger than safety_margin"),
        ("clearance_cutoff", 0.0, "clearance_cutoff .* must be larger than safety_margin"),
    ],
)
def test_invalid_collision_value_is_rejected(key: str, value: float, message: str) -> None:
    data = {"max_joint_step": 0.01, "safety_margin": 0.01, "clearance_cutoff": 0.5}

    with pytest.raises(ConfigError, match=message):
        from_dict(CollisionConfig, data | {key: value})


def test_shipped_collision_config_checks_segments_in_half_degree_steps(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "collision" / "checker.yaml", CollisionConfig)

    assert config.max_joint_step == pytest.approx(math.radians(0.5))
    assert config.safety_margin >= 0.0


def intervals_deg(intervals: tuple[Interval, ...]) -> list[tuple[float, float]]:
    return [(math.degrees(interval.min), math.degrees(interval.max)) for interval in intervals]


def test_shipped_train_config_matches_the_documented_ranges(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "scenes" / "train.yaml", SceneConfig)

    # docs/PROJECT.md, "In-distribution vs. OOD scenes".
    assert config.obstacle.thickness == (Interval(0.02, 0.10),)
    assert config.obstacle.width == (Interval(0.20, 0.50),)
    assert config.obstacle.height == (Interval(0.20, 0.50),)
    assert intervals_deg(config.obstacle.yaw) == [pytest.approx((-30.0, 30.0))]
    # Along the direct motion since phase 3, step 7 (docs/DECISIONS.md, 2026-12-04).
    assert config.obstacle.path_fraction == (Interval(0.2, 0.8),)
    assert config.obstacle.max_center_offset == 0.5
    assert config.reject_unreachable_goal is True


def test_scenes_before_step_7_are_those_of_training_with_the_box_at_the_middle(
    repo_root: Path,
) -> None:
    scenes = repo_root / "configs" / "scenes"
    train = load_config(scenes / "train.yaml", SceneConfig)
    middle = load_config(scenes / "train_middle.yaml", SceneConfig)

    assert middle.obstacle.path_fraction == (Interval(0.5, 0.5),)
    at_the_middle = dataclasses.replace(train.obstacle, path_fraction=(Interval(0.5, 0.5),))
    assert middle == dataclasses.replace(train, obstacle=at_the_middle)
    # The configs of the datasets and the evaluation made with these scenes name them.
    for kind, name in [
        ("datasets", "development"),
        ("datasets", "development_large"),
        ("datasets", "shortcut_50"),
        ("datasets", "shortcut_200"),
        ("datasets", "shortcut_500"),
        ("evaluation", "development"),
    ]:
        text = (repo_root / "configs" / kind / f"{name}.yaml").read_text(encoding="utf-8")
        assert "\nscenes: scenes/train_middle.yaml\n" in text, name


def test_shipped_ood_config_matches_the_documented_ranges(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "scenes" / "ood.yaml", SceneConfig)

    assert config.obstacle.thickness == (Interval(0.10, 0.20),)
    assert config.obstacle.width == (Interval(0.50, 0.70),)
    assert config.obstacle.height == (Interval(0.50, 0.70),)
    assert intervals_deg(config.obstacle.yaw) == [
        pytest.approx((-60.0, -30.0)),
        pytest.approx((30.0, 60.0)),
    ]
    assert config.obstacle.path_fraction == (Interval(0.2, 0.8),)
    assert config.reject_unreachable_goal is True


def test_ood_boxes_lie_outside_the_training_ranges(repo_root: Path) -> None:
    train = load_config(repo_root / "configs" / "scenes" / "train.yaml", SceneConfig)
    ood = load_config(repo_root / "configs" / "scenes" / "ood.yaml", SceneConfig)

    for extent in ("thickness", "width", "height"):
        largest_in_training = max(interval.max for interval in getattr(train.obstacle, extent))
        smallest_out = min(interval.min for interval in getattr(ood.obstacle, extent))
        assert smallest_out >= largest_in_training
    # At the places of training: "OOD size and yaw" differs in the box size and yaw only.
    assert ood.obstacle.path_fraction == train.obstacle.path_fraction
    assert ood.obstacle.max_center_offset == train.obstacle.max_center_offset
    # Everything else is sampled alike.
    assert dataclasses.replace(ood, obstacle=train.obstacle) == train


def test_place_ood_differs_from_training_in_the_place_only(repo_root: Path) -> None:
    scenes = repo_root / "configs" / "scenes"
    train = load_config(scenes / "train.yaml", SceneConfig)
    ood_place = load_config(scenes / "ood_place.yaml", SceneConfig)

    # Nearer to the start or the goal than any place of training, within 0.1 to 0.9.
    assert ood_place.obstacle.path_fraction == (Interval(0.1, 0.2), Interval(0.8, 0.9))
    (training_place,) = train.obstacle.path_fraction
    for interval in ood_place.obstacle.path_fraction:
        assert interval.max <= training_place.min or interval.min >= training_place.max
    same_box = dataclasses.replace(train.obstacle, path_fraction=ood_place.obstacle.path_fraction)
    assert ood_place == dataclasses.replace(train, obstacle=same_box)


def test_place_survey_covers_the_motion_in_bins_and_changes_nothing_else(repo_root: Path) -> None:
    scenes = repo_root / "configs" / "scenes"
    # The survey was made with the scenes of before step 7, the box at the middle.
    train = load_config(scenes / "train_middle.yaml", SceneConfig)
    files = sorted((scenes / "place_survey").glob("*.yaml"))

    bins = []
    for file in files:
        config = load_config(file, SceneConfig)
        (place,) = config.obstacle.path_fraction
        bins.extend([place.min, place.max])
        # The training scenes but for the place of the box on the direct motion.
        training_place = dataclasses.replace(train.obstacle, path_fraction=(place,))
        assert config == dataclasses.replace(train, obstacle=training_place), file.name
    # From 0.1 to 0.9 in bins of 0.1, without a gap.
    edges = [value / 10 for index in range(1, 9) for value in (index, index + 1)]
    assert bins == pytest.approx(edges)


@pytest.mark.parametrize(("low", "high"), [(math.nan, 1.0), (0.0, math.nan), (0.0, math.inf)])
def test_interval_built_in_code_must_be_finite(low: float, high: float) -> None:
    with pytest.raises(ValueError, match="min and max must be finite"):
        Interval(low, high)


@pytest.mark.parametrize(
    ("max_joint_step", "safety_margin", "clearance_cutoff"),
    [(math.inf, 0.01, 1.0), (math.nan, 0.01, 1.0), (0.01, math.nan, 1.0), (0.01, 0.01, math.inf)],
)
def test_collision_config_built_in_code_must_be_finite(
    max_joint_step: float, safety_margin: float, clearance_cutoff: float
) -> None:
    with pytest.raises(ValueError, match="all values must be finite"):
        CollisionConfig(
            max_joint_step=max_joint_step,
            safety_margin=safety_margin,
            clearance_cutoff=clearance_cutoff,
        )
