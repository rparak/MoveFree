"""Tests of the scene and collision config schemas and of the shipped config files."""

from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path

import pytest

from movefree.config import (
    MAX_OBSTACLES,
    CollisionConfig,
    ConfigError,
    Interval,
    SceneConfig,
    from_dict,
    load_config,
)


def valid_scene() -> dict:
    return {
        "obstacle_count": {"min": 1, "max": 3},
        "obstacle": {
            "thickness": [{"min": 0.02, "max": 0.10}],
            "width": [{"min": 0.2, "max": 0.5}],
            "height": [{"min": 0.2, "max": 0.5}],
            "distance_from_base": [{"min": 0.25, "max": 0.35}, {"min": 0.6, "max": 0.7}],
            "azimuth": [{"min": -math.pi, "max": math.pi}],
            "yaw": [{"min": -0.5, "max": 0.5}],
        },
        "direct_path": "blocked",
        "reject_unreachable_goal": False,
        "max_tool_angle_from_obstacle": 1.5,
        "max_layout_attempts": 10,
        "max_start_goal_attempts": 100,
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

    assert (config.obstacle_count.min, config.obstacle_count.max) == (1, 3)
    assert config.obstacle.distance_from_base == (Interval(0.25, 0.35), Interval(0.6, 0.7))
    assert config.obstacle.distance_from_base[0].length == pytest.approx(0.1)
    assert config.direct_path == "blocked"
    assert config.max_tool_angle_from_obstacle == 1.5


@pytest.mark.parametrize("direct_path", ["blocked", "free", "any"])
def test_every_direct_path_filter_is_accepted(direct_path: str) -> None:
    assert from_dict(SceneConfig, with_value(("direct_path",), direct_path)).direct_path == (
        direct_path
    )


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("obstacle_count", "min"), 0, "expected 1 <= min <= max <= 3"),
        (("obstacle_count", "max"), MAX_OBSTACLES + 1, "expected 1 <= min <= max <= 3"),
        (("obstacle_count",), {"min": 3, "max": 2}, "expected 1 <= min <= max <= 3"),
        (("obstacle", "width"), [], "width must list at least one interval"),
        (("obstacle", "yaw"), [], "yaw must list at least one interval"),
        (("obstacle", "width", 0), {"min": 0.5, "max": 0.2}, "must not be larger than max"),
        (("obstacle", "thickness", 0, "min"), 0.0, "thickness must be positive"),
        (("obstacle", "height", 0, "min"), -0.1, "height must be positive"),
        (("obstacle", "distance_from_base", 0, "min"), 0.0, "distance_from_base must be positive"),
        (("obstacle", "azimuth", 0, "max"), 4.0, r"azimuth must lie within \[-pi, pi\]"),
        (("obstacle", "yaw", 0, "min"), -4.0, r"yaw must lie within \[-pi, pi\]"),
        (("direct_path",), "easy", "expected one of 'blocked', 'free', 'any'"),
        (("direct_path",), True, "expected one of 'blocked', 'free', 'any'"),
        (("reject_unreachable_goal",), "yes", "expected bool, got str"),
        (("max_tool_angle_from_obstacle",), 0.0, r"must lie within \(0, pi\]"),
        (("max_tool_angle_from_obstacle",), -1.0, r"must lie within \(0, pi\]"),
        (("max_tool_angle_from_obstacle",), 3.2, r"must lie within \(0, pi\]"),
        (("max_layout_attempts",), 0, "max_layout_attempts must be at least 1"),
        (("max_start_goal_attempts",), 0, "max_start_goal_attempts must be at least 1"),
    ],
)
def test_invalid_scene_value_is_rejected(
    path: tuple[str | int, ...], value: object, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(SceneConfig, with_value(path, value))


def test_tool_angle_of_half_a_turn_allows_any_direction() -> None:
    config = from_dict(SceneConfig, with_value(("max_tool_angle_from_obstacle",), math.pi))

    assert config.max_tool_angle_from_obstacle == math.pi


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

    assert config.obstacle.thickness == (Interval(0.02, 0.10),)
    assert config.obstacle.width == (Interval(0.20, 0.50),)
    assert config.obstacle.height == (Interval(0.20, 0.50),)
    assert config.obstacle.distance_from_base == (Interval(0.35, 0.60),)
    assert intervals_deg(config.obstacle.yaw) == [pytest.approx((-30.0, 30.0))]
    assert intervals_deg(config.obstacle.azimuth) == [pytest.approx((-180.0, 180.0))]
    assert config.direct_path == "blocked"
    assert config.max_tool_angle_from_obstacle == pytest.approx(math.radians(90.0))


def test_shipped_ood_config_matches_the_documented_ranges(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "scenes" / "ood.yaml", SceneConfig)

    assert config.obstacle.width == (Interval(0.50, 0.70),)
    assert config.obstacle.height == (Interval(0.50, 0.70),)
    assert config.obstacle.distance_from_base == (Interval(0.25, 0.35), Interval(0.60, 0.70))
    assert intervals_deg(config.obstacle.yaw) == [
        pytest.approx((-60.0, -30.0)),
        pytest.approx((30.0, 60.0)),
    ]
    assert config.direct_path == "blocked"


def test_ood_differs_from_training_only_in_the_obstacle_parameters(repo_root: Path) -> None:
    train = load_config(repo_root / "configs" / "scenes" / "train.yaml", SceneConfig)
    ood = load_config(repo_root / "configs" / "scenes" / "ood.yaml", SceneConfig)

    assert ood.obstacle != train.obstacle
    assert dataclasses.replace(ood, obstacle=train.obstacle) == train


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
