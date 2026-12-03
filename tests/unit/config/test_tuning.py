"""Tests of the tuning config schema and of the shipped tuning configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from movefree.config import (
    ConfigError,
    FixedValue,
    GridAxis,
    ModelAnalysisConfig,
    TrainingConfig,
    TuningConfig,
    from_dict,
    load_config,
    to_data,
)


def tuning(**changes: object) -> dict:
    return {
        "base": "training/cvae.yaml",
        "analysis": "analysis/model.yaml",
        "fixed": [{"key": "optimization.epochs", "value": 100}],
        "grid": [
            {"key": "cvae.beta", "values": [0.02, 0.5]},
            {"key": "data.selection", "values": ["all", "one_per_class"]},
        ],
        "seeds": [0, 1],
    } | changes


def test_valid_tuning_config_is_loaded_and_survives_the_way_back() -> None:
    config = from_dict(TuningConfig, tuning())

    assert config.base == Path("training/cvae.yaml")
    assert config.fixed == (FixedValue("optimization.epochs", 100),)
    assert config.grid == (
        GridAxis("cvae.beta", (0.02, 0.5)),
        GridAxis("data.selection", ("all", "one_per_class")),
    )
    assert config.seeds == (0, 1)
    # An integer stays an integer and a number with a point a float: a latent size or a
    # number of epochs must not become 4.0.
    assert type(config.fixed[0].value) is int
    assert type(config.grid[0].values[0]) is float
    assert config.settings == ()
    assert from_dict(TuningConfig, to_data(config)) == config
    # Settings that are named one by one, in place of the grid.
    listed = from_dict(
        TuningConfig,
        tuning(
            grid=[],
            settings=[
                [{"key": "cvae.beta", "value": 0.02}, {"key": "cvae.latent_size", "value": 4}],
                [{"key": "cvae.beta", "value": 0.5}, {"key": "cvae.latent_size", "value": 2}],
            ],
        ),
    )
    assert listed.settings[1] == (FixedValue("cvae.beta", 0.5), FixedValue("cvae.latent_size", 2))
    assert from_dict(TuningConfig, to_data(listed)) == listed


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"seeds": []}, "seeds must list at least one seed"),
        ({"seeds": [0, 0]}, "seeds must list at least one seed"),
        ({"seeds": [-1]}, "seeds must list at least one seed"),
        ({"grid": [{"key": "cvae.beta", "values": []}]}, "at least one value and none twice"),
        ({"grid": [{"key": "cvae.beta", "values": [0.1, 0.1]}]}, "at least one value and none"),
        ({"grid": [{"key": "cvae beta", "values": [0.1]}]}, "key must be the dotted name"),
        ({"fixed": [{"key": "Cvae.beta", "value": 0.1}]}, "key must be the dotted name"),
        # Settings by a grid or one by one, each changing the same keys, none twice.
        (
            {"settings": [[{"key": "cvae.latent_size", "value": 2}]]},
            "by a grid or one by one, not both",
        ),
        (
            {
                "grid": [],
                "settings": [
                    [{"key": "cvae.beta", "value": 0.1}],
                    [{"key": "cvae.latent_size", "value": 2}],
                ],
            },
            "every setting must change the same keys",
        ),
        ({"grid": [], "settings": [[]]}, "every setting must change the same keys"),
        (
            {
                "grid": [],
                "settings": [[{"key": "cvae.beta", "value": 0.1}]] * 2,
            },
            "a setting is listed once",
        ),
        (
            {"grid": [], "settings": [[{"key": "optimization.epochs", "value": 5}]]},
            "fixed or varied once",
        ),
        # A value is fixed or varied once, and the seed is set through the seeds.
        ({"fixed": [{"key": "cvae.beta", "value": 0.1}]}, "fixed or varied once"),
        ({"grid": [{"key": "seed", "values": [0, 1]}]}, "the seed through seeds only"),
    ],
)
def test_invalid_tuning_config_is_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(TuningConfig, tuning(**changes))


def test_shipped_tuning_configs_name_configs_that_exist(repo_root: Path) -> None:
    configs = repo_root / "configs"
    shipped = sorted((configs / "tuning").glob("*.yaml"))

    assert shipped
    for file in shipped:
        config = load_config(file, TuningConfig)
        load_config(configs / config.base, TrainingConfig)
        load_config(configs / config.analysis, ModelAnalysisConfig)


def test_shipped_grid_is_the_one_the_owner_set(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "tuning" / "cvae_beta_latent.yaml", TuningConfig)

    # Beta in {0.02, 0.1, 0.5, 2.0} and latent size in {2, 4}, one seed, nothing else changed.
    assert config.base == Path("training/cvae.yaml")
    assert config.fixed == ()
    assert {axis.key: axis.values for axis in config.grid} == {
        "cvae.beta": (0.02, 0.1, 0.5, 2.0),
        "cvae.latent_size": (2, 4),
    }
    assert config.seeds == (0,)
