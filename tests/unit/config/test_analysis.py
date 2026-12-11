"""Tests of the analysis config schema and of the shipped analysis config."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    InferenceTimingConfig,
    ModelAnalysisConfig,
    from_dict,
    load_config,
)


def analysis(**changes: object) -> dict:
    return {
        "confidence_level": 0.9,
        "clearance_edges": [-0.02, 0.0],
    } | changes


def test_valid_analysis_config_is_loaded() -> None:
    config = from_dict(ModelAnalysisConfig, analysis())

    assert config.confidence_level == 0.9
    assert config.clearance_edges == (-0.02, 0.0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"confidence_level": 1.0}, "confidence_level must lie in"),
        ({"confidence_level": 0.0}, "confidence_level must lie in"),
        ({"clearance_edges": []}, "at least one finite edge"),
        ({"clearance_edges": [0.0, -0.01]}, "must ascend"),
        ({"clearance_edges": [0.0, 0.0]}, "must ascend"),
    ],
)
def test_invalid_values_are_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ModelAnalysisConfig, analysis(**changes))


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


def test_shipped_inference_timing_measures_the_cpu_with_one_thread_and_the_gpu(
    repo_root: Path,
) -> None:
    config = load_config(
        repo_root / "configs" / "analysis" / "inference.yaml", InferenceTimingConfig
    )

    # IL inference on the CPU and on the GPU of the Mac (owner, docs/DECISIONS.md,
    # 2026-12-08); one thread on the CPU, as in every timed run of the learned planners.
    assert config.devices == ("cpu", "mps")
    assert config.cpu_threads == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"devices": []}, "at least one device and none twice"),
        ({"devices": ["cpu", "cpu"]}, "at least one device and none twice"),
        ({"devices": ["tpu"]}, "expected one of"),
        ({"devices": ["mps", "cpu"]}, "the first device must be cpu"),
        ({"cpu_threads": 0}, "cpu_threads must be at least 1"),
        ({"warmup_scenes": 5}, "unknown key"),
    ],
)
def test_invalid_inference_timing_config_is_rejected(changes: dict, message: str) -> None:
    data = {"devices": ["cpu", "mps"], "cpu_threads": 1} | changes
    with pytest.raises(ConfigError, match=message):
        from_dict(InferenceTimingConfig, data)
