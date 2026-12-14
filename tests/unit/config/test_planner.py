"""Tests of the planner config schema and of the shipped planner config."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from movefree.config import (
    ConfigError,
    ILHybridPlannerConfig,
    ILPlannerConfig,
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

    # docs/decisions/0005-expert-pipeline-and-fair-comparison.md: 5 s per query for every
    # method.
    assert config.time_limit == 5.0
    assert config.rrt_connect.max_extension > 0.0
    assert config.rrt_connect.max_iterations >= 1
    assert config.shortcut.max_iterations >= 1


def valid_il_planner() -> dict:
    return {
        "time_limit": 5.0,
        "training_run": "runs/2026-12-06_1632_final_cvae_s0_base_s0",
        "checkpoint": "selected",
        "candidates": 8,
        "torch_threads": 1,
    }


def test_valid_il_planner_config_is_loaded() -> None:
    config = from_dict(ILPlannerConfig, valid_il_planner())

    assert config.training_run == Path("runs/2026-12-06_1632_final_cvae_s0_base_s0")
    assert (config.checkpoint, config.candidates, config.torch_threads) == ("selected", 8, 1)
    assert from_dict(ILPlannerConfig, valid_il_planner() | {"checkpoint": "last"}).checkpoint == (
        "last"
    )


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("time_limit", 0.0, "time_limit must be positive and finite"),
        ("time_limit", math.inf, "expected a finite number"),
        ("checkpoint", "best", "expected one of"),
        ("candidates", 0, "candidates must be at least 1"),
        ("candidates", 8.0, "expected int, got float"),
        ("torch_threads", 0, "torch_threads must be at least 1"),
        ("device", "cpu", "unknown key"),
    ],
)
def test_invalid_il_planner_value_is_rejected(key: str, value: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ILPlannerConfig, valid_il_planner() | {key: value})


def test_shipped_il_planner_config_uses_the_final_cvae_of_seed_0(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "planners" / "il.yaml", ILPlannerConfig)
    rrt = load_config(
        repo_root / "configs" / "planners" / "rrt_connect.yaml", RRTConnectPlannerConfig
    )

    # The same limit for every method, one thread for PyTorch in every timed run, and
    # the final model of training seed 0 (docs/decisions/0001-imitation-learning-with-a-cvae.md).
    assert config.time_limit == rrt.time_limit == 5.0
    assert config.torch_threads == 1
    assert config.training_run == Path("runs/2026-12-06_1632_final_cvae_s0_base_s0")
    assert config.checkpoint == "selected"
    # N as chosen on the validation scenes (docs/decisions/0007-il-hybrid-repair-and-fallback.md).
    assert config.candidates == 16


def valid_il_hybrid_planner() -> dict:
    return valid_il_planner() | {
        "repair_budget": 0.1,
        "rrt_connect": {"max_extension": 0.2, "max_iterations": 1000},
        "shortcut": {"max_iterations": 50},
    }


def test_valid_il_hybrid_planner_config_is_loaded() -> None:
    config = from_dict(ILHybridPlannerConfig, valid_il_hybrid_planner())

    assert config.repair_budget == 0.1
    assert config.rrt_connect == RRTConnectConfig(max_extension=0.2, max_iterations=1000)
    assert config.shortcut == ShortcutConfig(max_iterations=50)
    assert (config.candidates, config.torch_threads) == (8, 1)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("repair_budget", 0.0, "repair_budget must be positive and at most the time limit"),
        ("repair_budget", 5.5, "repair_budget must be positive and at most the time limit"),
        ("repair_budget", math.inf, "expected a finite number"),
        ("candidates", 0, "candidates must be at least 1"),
        ("torch_threads", 0, "torch_threads must be at least 1"),
        ("time_limit", -1.0, "time_limit must be positive and finite"),
        ("fallback", {}, "unknown key"),
    ],
)
def test_invalid_il_hybrid_planner_value_is_rejected(key: str, value: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ILHybridPlannerConfig, valid_il_hybrid_planner() | {key: value})


def test_shipped_il_hybrid_config_falls_back_to_the_baseline_and_shares_the_model_of_il(
    repo_root: Path,
) -> None:
    planners = repo_root / "configs" / "planners"
    hybrid = load_config(planners / "il_hybrid.yaml", ILHybridPlannerConfig)
    il = load_config(planners / "il.yaml", ILPlannerConfig)
    rrt = load_config(planners / "rrt_connect.yaml", RRTConnectPlannerConfig)

    # The fallback is the RRT-Connect baseline, with its search and its shortcut, and the
    # repair searches as it does (docs/decisions/0007-il-hybrid-repair-and-fallback.md).
    assert hybrid.rrt_connect == rrt.rrt_connect
    assert hybrid.shortcut == rrt.shortcut
    assert hybrid.time_limit == rrt.time_limit == 5.0
    # The same model and the same N as MoveFree-IL, whose N is that of MoveFree-IL-Hybrid.
    assert (hybrid.training_run, hybrid.checkpoint) == (il.training_run, il.checkpoint)
    assert hybrid.candidates == il.candidates
    assert hybrid.torch_threads == 1
    # The repair budget as chosen on the validation scenes
    # (docs/decisions/0007-il-hybrid-repair-and-fallback.md).
    assert hybrid.repair_budget == 0.05
