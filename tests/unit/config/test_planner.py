"""Tests of the planner config schema and of the shipped planner config."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from movefree.config import (
    ConfigError,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    ShortcutConfig,
    from_dict,
    load_config,
)


def valid_planner() -> dict:
    return {
        "time_limit": 5.0,
        "rrt_connect": {"max_extension": 0.2, "max_iterations": 1000},
        "shortcut": {"max_iterations": 50},
    }


def with_value(path: tuple[str, ...], value: object) -> dict:
    data = copy.deepcopy(valid_planner())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_planner_config_is_loaded() -> None:
    config = from_dict(RRTConnectPlannerConfig, valid_planner())

    assert config.time_limit == 5.0
    assert config.rrt_connect == RRTConnectConfig(max_extension=0.2, max_iterations=1000)
    assert config.shortcut == ShortcutConfig(max_iterations=50)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("time_limit",), 0.0, "time_limit must be positive and finite"),
        (("time_limit",), -1.0, "time_limit must be positive and finite"),
        (("time_limit",), "5", "expected float, got str"),
        (("rrt_connect", "max_extension"), 0.0, "max_extension must be positive and finite"),
        (("rrt_connect", "max_extension"), -0.1, "max_extension must be positive and finite"),
        (("rrt_connect", "max_iterations"), 0, "max_iterations must be at least 1"),
        (("rrt_connect", "max_iterations"), 10.0, "expected int, got float"),
        (("rrt_connect", "goal_bias"), 0.1, "unknown key"),
        (("shortcut", "max_iterations"), -1, "max_iterations must not be negative"),
        (("shortcut", "max_iterations"), 1.5, "expected int, got float"),
    ],
)
def test_invalid_planner_value_is_rejected(
    path: tuple[str, ...], value: object, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(RRTConnectPlannerConfig, with_value(path, value))


@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_planner_config_built_in_code_must_be_finite(value: float) -> None:
    with pytest.raises(ValueError, match="max_extension must be positive and finite"):
        RRTConnectConfig(max_extension=value, max_iterations=10)
    with pytest.raises(ValueError, match="time_limit must be positive and finite"):
        RRTConnectPlannerConfig(
            time_limit=value, rrt_connect=RRTConnectConfig(0.2, 10), shortcut=ShortcutConfig(10)
        )


def test_shipped_planner_config_has_the_time_limit_of_the_project(repo_root: Path) -> None:
    config = load_config(
        repo_root / "configs" / "planners" / "rrt_connect.yaml", RRTConnectPlannerConfig
    )

    # docs/PROJECT.md, "Compared Methods": 5 s per query for every method.
    assert config.time_limit == 5.0
    assert config.rrt_connect.max_extension > 0.0
    assert config.rrt_connect.max_iterations >= 1
    assert config.shortcut.max_iterations >= 1
