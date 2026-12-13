"""Tests of the post-processing config schema and of the shipped config."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from movefree.config import (
    ConfigError,
    PostProcessingConfig,
    SplineConfig,
    TimeParametrizationConfig,
    from_dict,
    load_config,
    to_data,
)


def valid_postprocessing() -> dict:
    return {
        "spline": {"max_refit_rounds": 8, "min_waypoint_distance": 1e-4},
        "time_parametrization": {
            "discretization": "interpolation",
            "gridpoints": 200,
            "limit_margin": 0.05,
            "check_time_step": 0.002,
            "max_slow_downs": 5,
        },
    }


def with_value(path: tuple[str, ...], value: object) -> dict:
    data = copy.deepcopy(valid_postprocessing())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_postprocessing_config_is_loaded() -> None:
    config = from_dict(PostProcessingConfig, valid_postprocessing())

    assert config.spline == SplineConfig(max_refit_rounds=8, min_waypoint_distance=1e-4)
    assert config.time_parametrization == TimeParametrizationConfig(
        discretization="interpolation",
        gridpoints=200,
        limit_margin=0.05,
        check_time_step=0.002,
        max_slow_downs=5,
    )
    assert from_dict(PostProcessingConfig, to_data(config)) == config


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("spline", "max_refit_rounds"), -1, "max_refit_rounds must not be negative"),
        (("spline", "max_refit_rounds"), 2.0, "expected int, got float"),
        (("spline", "min_waypoint_distance"), 0.0, "min_waypoint_distance must be positive"),
        (("time_parametrization", "max_slow_downs"), 0, "max_slow_downs must be at least 1"),
        # A path of two waypoints needs a gridpoint between its ends to be timed at all.
        (("time_parametrization", "gridpoints"), 2, "gridpoints must be at least 3"),
        (("time_parametrization", "discretization"), "exact", "expected one of"),
        (("time_parametrization", "limit_margin"), -0.01, "limit_margin must lie within [0, 1)"),
        (("time_parametrization", "limit_margin"), 1.0, "limit_margin must lie within [0, 1)"),
        (("time_parametrization", "check_time_step"), 0.0, "check_time_step must be positive"),
        (("time_parametrization", "solver"), "seidel", "unknown key"),
    ],
)
def test_invalid_postprocessing_values_are_rejected(
    path: tuple[str, ...], value: object, message: str
) -> None:
    with pytest.raises(ConfigError) as error:
        from_dict(PostProcessingConfig, with_value(path, value))

    assert message in str(error.value)


def test_discretization_is_checked_also_when_the_config_is_built_in_code() -> None:
    with pytest.raises(ValueError, match="discretization must be one of"):
        TimeParametrizationConfig(
            discretization="exact",
            gridpoints=200,
            limit_margin=0.05,
            check_time_step=0.002,
            max_slow_downs=5,
        )


def test_a_spline_may_be_given_up_at_once_and_a_margin_may_be_zero() -> None:
    data = with_value(("spline", "max_refit_rounds"), 0)
    data["time_parametrization"]["limit_margin"] = 0.0

    config = from_dict(PostProcessingConfig, data)

    assert config.spline.max_refit_rounds == 0
    assert config.time_parametrization.limit_margin == 0.0


def test_shipped_postprocessing_config_meets_the_requirements(repo_root: Path) -> None:
    config = load_config(
        repo_root / "configs" / "planners" / "postprocessing.yaml", PostProcessingConfig
    )

    # The requirements of the post-processing: the interpolation discretization, a
    # configurable gridpoint count and a margin on the limits
    # (configs/planners/postprocessing.yaml).
    timing = config.time_parametrization
    assert timing.discretization == "interpolation"
    assert timing.gridpoints >= 100
    assert 0.0 < timing.limit_margin < 0.2
    assert timing.check_time_step <= 0.001
    # Far below the joint step of the collision checker (0.5 degrees).
    assert config.spline.min_waypoint_distance < 1e-3
    assert config.spline.max_refit_rounds >= 1
