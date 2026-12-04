"""Tests of the settings of a tuning run and of the table of their results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from movefree.config import (
    ConfigError,
    TrainingConfig,
    TuningConfig,
    from_dict,
    load_config,
    load_yaml,
)
from movefree.learning import Setting, aggregate, expand_settings, summarize_model

BASE = {
    "model": "cvae",
    "robot": "robots/ur5e.yaml",
    "collision": "collision/checker.yaml",
    "data": {
        "dataset": "2026-12-01_1514_development",
        "train_split": "train",
        "validation_split": "validation",
        "waypoints": 16,
        "selection": "one_per_class",
        "train_scene_fraction": 1.0,
    },
    "seed": 7,
    "device": "cpu",
    "network": {"hidden_sizes": [64]},
    "optimization": {"learning_rate": 1.0e-3, "batch_size": 32, "epochs": 10},
    "validation": {"samples": 8, "every_epochs": 5},
    "cvae": {
        "latent_size": 4,
        "encoder_hidden_sizes": [64],
        "beta": 0.02,
        "beta_warmup_epochs": 5,
    },
}


def tuning(**changes: object) -> TuningConfig:
    data = {
        "base": "training/cvae.yaml",
        "analysis": "analysis/model.yaml",
        "fixed": [],
        "grid": [
            {"key": "cvae.beta", "values": [0.02, 2.0]},
            {"key": "cvae.latent_size", "values": [2, 4]},
        ],
        "seeds": [0, 3],
    } | changes
    return from_dict(TuningConfig, data)


def test_settings_are_every_combination_of_the_grid_with_every_seed() -> None:
    settings = expand_settings(BASE, tuning(), "cvae.yaml")

    # The last axis varies fastest, and the seeds of a setting stand together.
    assert [setting.name for setting in settings] == [
        "beta0p02_latent_size2_s0",
        "beta0p02_latent_size2_s3",
        "beta0p02_latent_size4_s0",
        "beta0p02_latent_size4_s3",
        "beta2p0_latent_size2_s0",
        "beta2p0_latent_size2_s3",
        "beta2p0_latent_size4_s0",
        "beta2p0_latent_size4_s3",
    ]
    last = settings[-1]
    assert last.values == {"cvae.beta": 2.0, "cvae.latent_size": 4}
    assert (last.training.cvae.beta, last.training.cvae.latent_size) == (2.0, 4)
    # The seeds of the tuning config replace that of the base config; nothing else changes.
    assert last.training.seed == 3
    assert last.training.optimization.epochs == 10
    assert last.training.cvae.encoder_hidden_sizes == (64,)
    # The base config itself is left as it was.
    assert BASE["seed"] == 7 and BASE["cvae"]["beta"] == 0.02


def test_fixed_values_change_every_setting_and_no_grid_gives_the_base_setting() -> None:
    config = tuning(
        fixed=[
            {"key": "cvae.beta", "value": 0.5},
            {"key": "data.train_scene_fraction", "value": 0.25},
        ],
        grid=[],
        seeds=[0, 1, 2],
    )

    settings = expand_settings(BASE, config, "cvae.yaml")

    assert [setting.name for setting in settings] == ["base_s0", "base_s1", "base_s2"]
    assert all(setting.values == {} for setting in settings)
    assert {setting.training.cvae.beta for setting in settings} == {0.5}
    assert {setting.training.data.train_scene_fraction for setting in settings} == {0.25}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # A key that the base config does not have: a typing error would otherwise add a
        # value that nothing reads.
        ({"grid": [{"key": "cvae.betta", "values": [0.1]}]}, "no value for the key 'cvae.betta'"),
        ({"grid": [{"key": "vae.beta", "values": [0.1]}]}, "no section for the key 'vae.beta'"),
        ({"fixed": [{"key": "seed.value", "value": 1}]}, "no section for the key 'seed.value'"),
        # A value that makes no training config.
        ({"grid": [{"key": "cvae.latent_size", "values": [0]}]}, "latent_size must be at least 1"),
        ({"grid": [{"key": "cvae.latent_size", "values": [2.5]}]}, "expected int"),
        # Two values with one label, and a value that gives no name of a run.
        ({"grid": [{"key": "data.dataset", "values": ["a", "A"]}]}, "two settings have the same"),
        ({"grid": [{"key": "data.dataset", "values": ["a b"]}]}, "has no name of lowercase"),
    ],
)
def test_setting_that_is_no_training_config_is_refused(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        expand_settings(BASE, tuning(**changes), "cvae.yaml")


def test_settings_can_be_named_one_by_one_instead_of_a_grid() -> None:
    config = tuning(
        grid=[],
        settings=[
            [{"key": "cvae.beta", "value": 0.02}, {"key": "cvae.latent_size", "value": 4}],
            [{"key": "cvae.beta", "value": 0.5}, {"key": "cvae.latent_size", "value": 2}],
        ],
        seeds=[0, 1],
    )

    settings = expand_settings(BASE, config, "cvae.yaml")

    # The two points that are named, not the four of their product, each with every seed.
    assert [setting.name for setting in settings] == [
        "beta0p02_latent_size4_s0",
        "beta0p02_latent_size4_s1",
        "beta0p5_latent_size2_s0",
        "beta0p5_latent_size2_s1",
    ]
    assert settings[2].values == {"cvae.beta": 0.5, "cvae.latent_size": 2}
    assert (settings[2].training.cvae.beta, settings[2].training.cvae.latent_size) == (0.5, 2)


def test_shipped_tuning_configs_make_settings_of_their_base(repo_root: Path) -> None:
    configs = repo_root / "configs"
    for file in sorted((configs / "tuning").glob("*.yaml")):
        config = load_config(file, TuningConfig)

        settings = expand_settings(load_yaml(configs / config.base), config, file.name)

        assert settings, file.name
        base = load_config(configs / config.base, TrainingConfig)
        for setting in settings:
            # Network size, learning rate, batch size and K are those of the base config. The
            # number of epochs may differ: the owner put training length in scope (2026-12-04);
            # a network of another size has a base config of its own.
            assert setting.training.network == base.network, file.name
            optimization = setting.training.optimization
            assert optimization.learning_rate == base.optimization.learning_rate, file.name
            assert optimization.batch_size == base.optimization.batch_size, file.name
            assert setting.training.data.waypoints == base.data.waypoints, file.name


def rate(value: float, count: int = 0, total: int = 100) -> dict[str, Any]:
    return {"rate": value, "count": count, "total": total, "interval": [value - 0.1, value + 0.1]}


def metrics_of(any_of_n: float, kl: float | None) -> tuple[dict, dict]:
    """The metrics of a training run and of its analysis, as far as a row reads them."""
    training = {"selected": {"epoch": 120}, "validation_passes": {"mean_time_s": 3.5}}
    rates = {"any_of_n_success": rate(any_of_n), "per_sample_success": rate(any_of_n / 2)}
    analysis: dict[str, Any] = {
        "validation_scenes": {
            **rates,
            "scenes": 900,
            "held_out": True,
            "obstacle_of_another_scene": {
                "other_obstacle": {
                    "any_of_n_success": rate(any_of_n - 0.05),
                    "per_sample_success": rate(any_of_n / 2 + 0.05),
                },
                "largest_waypoint_shift_rad": {"median": 0.44},
            },
            "class_coverage": rate(0.4),
            "classes": {
                "left": {"coverage": {"count": 5, "total": 20}},
                # A class that only samples have: no scene of the expert to cover.
                "not_labelled": {"coverage": {"count": 0, "total": 0}},
            },
            "deviation_from_the_straight_motion": {
                "all": {"ratio_to_the_mean_of_the_expert": {"median": 0.9}}
            },
            "failures": {"paths": 800, "obstacle": {"link_through_obstacle": 200}},
        },
        "training_scenes": {
            "scenes": 700,
            "any_of_n_success": rate(any_of_n + 0.1),
            "per_sample_success": rate(any_of_n / 2 + 0.1),
        },
    }
    analysis["selection_scenes"] = {
        "any_of_n_success": rate(any_of_n + 0.02),
        "per_sample_success": rate(any_of_n / 2 + 0.02),
    }
    if kl is not None:
        analysis["validation_scenes"]["candidates"] = [
            {
                "candidates": count,
                "any_of_n_success": rate(any_of_n * count / 8),
                "check_time_all_s": 0.004 * count,
                "check_time_to_first_success_s": 0.003 * count,
                "candidates_checked_to_first_success": 0.9 * count,
            }
            for count in (1, 8)
        ]
        analysis["latent"] = {
            "kl_from_the_posterior_to_the_prior": {
                "training_paths": {"total_nats": kl, "per_dimension_nats": [kl / 2, kl / 2]},
                "validation_paths": {"total_nats": kl - 0.5},
            },
            "samples_of_a_scene": {
                "mean_largest_joint_difference_rad": {
                    "samples": {"median": 0.6},
                    "ratio_of_samples_to_expert": None,
                },
                "scenes_with_one_path": 2,
                "mean_sample_classes": 2.5,
                "mean_successful_sample_classes": 0.7,
                "mean_expert_classes": 1.75,
            },
            "decoder_at_the_posterior_mean": {
                "training_scenes": {
                    "any_of_n_success": rate(0.9),
                    "per_sample_success": rate(0.7),
                    "paths": {"count": 68, "total": 100, "rate": 0.68},
                    "returned_samples": 1.74,
                },
                "validation_scenes": {
                    "any_of_n_success": rate(0.4),
                    "per_sample_success": rate(0.3),
                    "paths": {"count": 29, "total": 100, "rate": 0.29},
                    "returned_samples": 1.75,
                },
            },
        }
    return training, analysis


def test_row_of_a_model_is_read_from_its_training_and_its_analysis() -> None:
    row = summarize_model(*metrics_of(0.5, kl=10.0))

    assert json.loads(json.dumps(row)) == row
    assert row["selected_epoch"] == 120
    assert (row["validation_any_of_n"], row["validation_per_sample"]) == (0.5, 0.25)
    assert row["validation_any_of_n_interval"] == [0.4, 0.6]
    assert row["training_per_sample"] == pytest.approx(0.35)
    assert row["training_per_sample_interval"] == pytest.approx([0.25, 0.45])
    # The classes that the expert found, by their scenes; no entry for a class without one.
    assert (row["covered_left"], row["expert_scenes_left"]) == (5, 20)
    assert not any("not_labelled" in name for name in row)
    assert row["deviation_ratio_to_the_expert"] == 0.9
    assert row["share_of_samples_with_a_link_through_the_box"] == 0.25
    assert row["validation_pass_time_s"] == 3.5
    # Which scenes the rates are of: 900 that the selection did not see, and 700 that the
    # model was trained on.
    assert (row["validation_scenes"], row["validation_held_out"]) == (900, True)
    assert row["training_scenes_rated"] == 700
    # The rates on the scenes that the model was selected on, which settings are compared by.
    assert row["selection_any_of_n"] == pytest.approx(0.52)
    assert row["selection_per_sample_interval"] == pytest.approx([0.17, 0.37])
    # Without held-out scenes they are the rates on all validation scenes.
    training, analysis = metrics_of(0.5, kl=None)
    del analysis["selection_scenes"]
    plain = summarize_model(training, analysis)
    assert plain["selection_any_of_n"] == plain["validation_any_of_n"] == 0.5
    # The model shown the box of another scene, judged against the true one.
    assert row["box_swap_any_of_n"] == pytest.approx(0.45)
    assert row["box_swap_per_sample"] == pytest.approx(0.30)
    assert row["box_swap_per_sample_interval"] == pytest.approx([0.2, 0.4])
    assert row["box_swap_shift_rad"] == 0.44
    # The latent variable: divergence in total and by dimension, spread and classes.
    assert (row["kl_training_nats"], row["kl_validation_nats"]) == (10.0, 9.5)
    assert (row["kl_training_dimension_1_nats"], row["kl_training_dimension_2_nats"]) == (5.0, 5.0)
    assert row["sample_spread_rad"] == 0.6
    assert row["sample_spread_ratio_to_the_expert"] is None
    assert row["scenes_with_one_path"] == 2
    assert (row["mean_sample_classes"], row["mean_expert_classes"]) == (2.5, 1.75)
    # The decoder at the mean of the posterior: the mean share of a scene, which compares
    # with the per-sample rate of the samples, the share of all paths, and the scenes with
    # a valid path among the 1.74 that a scene has, not among 8.
    assert row["posterior_mean_training_share_per_scene"] == 0.7
    assert row["posterior_mean_training_share_per_scene_interval"] == pytest.approx([0.6, 0.8])
    assert row["posterior_mean_training_share_of_paths"] == 0.68
    assert row["posterior_mean_training_paths_per_scene"] == 1.74
    assert row["posterior_mean_validation_any"] == 0.4
    assert row["posterior_mean_validation_share_of_paths"] == 0.29
    # The sweep over the number of candidates, one number per N.
    assert (row["any_of_1"], row["any_of_8"]) == (pytest.approx(0.0625), 0.5)
    assert row["check_time_to_first_success_8_s"] == pytest.approx(0.024)
    assert row["check_time_all_8_s"] == pytest.approx(0.032)
    assert row["candidates_checked_to_first_success_8"] == pytest.approx(7.2)
    # The baseline has no latent variable and none of these values.
    baseline = summarize_model(*metrics_of(0.1, kl=None))
    assert baseline["validation_any_of_n"] == 0.1
    assert not any(
        name.startswith(("kl_", "posterior_", "sample_", "any_of_")) for name in baseline
    )
    # A model without a finite sample has no deviation, and its row says so.
    training, analysis = metrics_of(0.0, kl=None)
    analysis["validation_scenes"]["deviation_from_the_straight_motion"]["all"][
        "ratio_to_the_mean_of_the_expert"
    ] = None
    assert summarize_model(training, analysis)["deviation_ratio_to_the_expert"] is None


def test_rows_of_the_seeds_of_a_setting_become_mean_and_range() -> None:
    settings = expand_settings(BASE, tuning(), "cvae.yaml")[:4]
    rows = [
        (setting, summarize_model(*metrics_of(value, kl=kl)))
        for setting, value, kl in zip(
            settings, (0.4, 0.6, 0.2, 0.3), (10.0, 12.0, 0.5, 0.1), strict=True
        )
    ]

    table = aggregate(rows)

    assert json.loads(json.dumps(table)) == table
    assert list(table) == ["beta0p02_latent_size2", "beta0p02_latent_size4"]
    first = table["beta0p02_latent_size2"]
    assert first["values"] == {"cvae.beta": 0.02, "cvae.latent_size": 2}
    assert first["seeds"] == [0, 3]
    assert first["validation_any_of_n"] == {
        "mean": pytest.approx(0.5),
        "min": 0.4,
        "max": 0.6,
        "values": [0.4, 0.6],
    }
    assert first["kl_training_nats"]["mean"] == pytest.approx(11.0)
    assert table["beta0p02_latent_size4"]["kl_training_nats"]["max"] == 0.5
    # The sweep and the classes are numbers of their own, so they have a mean and a range.
    assert first["any_of_8"]["values"] == [0.4, 0.6]
    assert first["covered_left"]["mean"] == 5.0
    assert first["kl_training_dimension_1_nats"]["max"] == 6.0
    # What is no number in every row has no mean: intervals and missing values.
    assert "validation_any_of_n_interval" not in first
    assert "sample_spread_ratio_to_the_expert" not in first
    assert isinstance(settings[0], Setting)
