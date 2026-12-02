"""Tests of the analysis config schema and of the shipped analysis config."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    ModelAnalysisConfig,
    from_dict,
    load_config,
)


def test_valid_analysis_config_is_loaded() -> None:
    config = from_dict(
        ModelAnalysisConfig, {"confidence_level": 0.9, "clearance_edges": [-0.02, 0.0]}
    )

    assert config.confidence_level == 0.9
    assert config.clearance_edges == (-0.02, 0.0)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"confidence_level": 1.0, "clearance_edges": [0.0]}, "confidence_level must lie in"),
        ({"confidence_level": 0.0, "clearance_edges": [0.0]}, "confidence_level must lie in"),
        ({"confidence_level": 0.95, "clearance_edges": []}, "at least one finite edge"),
        ({"confidence_level": 0.95, "clearance_edges": [0.0, -0.01]}, "must ascend"),
        ({"confidence_level": 0.95, "clearance_edges": [0.0, 0.0]}, "must ascend"),
    ],
)
def test_invalid_values_are_rejected(data: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(ModelAnalysisConfig, data)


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
