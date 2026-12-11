"""Tests of the tuning config schema and of the shipped tuning configs."""

from __future__ import annotations

import dataclasses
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
    load_yaml,
    to_data,
)
from movefree.learning import expand_settings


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
    # A YAML boolean stays a boolean, and an integer does not become one.
    switches = from_dict(
        TuningConfig,
        tuning(
            fixed=[
                {"key": "data.hide_obstacles", "value": True},
                {"key": "cvae.latent_size", "value": 1},
            ]
        ),
    )
    assert type(switches.fixed[0].value) is bool
    assert type(switches.fixed[1].value) is int
    assert from_dict(TuningConfig, to_data(switches)) == switches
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
        # Every model of the run has a valid training config.
        assert expand_settings(load_yaml(configs / config.base), config, str(file))


def test_tuning_configs_of_stored_runs_still_select_from_the_first_pass(repo_root: Path) -> None:
    configs = repo_root / "configs"
    # The configs of the end of phase 3 and of the final training wait for the warm-up.
    shipped = sorted(
        file
        for file in (configs / "tuning").rglob("*.yaml")
        if file.parent.name not in {"scene_curve", "final", "final_scenes"}
    )
    base = {name: load_yaml(configs / "training" / name) for name in ("cvae.yaml", "mse.yaml")}

    # The shipped models wait for the end of the warm-up (docs/DECISIONS.md, 2026-12-05);
    # every tuning config made before that still describes its stored runs.
    assert {data["validation"]["selection_start"] for data in base.values()} == {"after_warmup"}
    assert len(shipped) > 20
    for file in shipped:
        config = load_config(file, TuningConfig)
        for setting in expand_settings(load_yaml(configs / config.base), config, str(file)):
            assert setting.training.validation.selection_start == "first_pass", file


def test_shipped_no_box_control_hides_the_obstacles_and_changes_nothing_else(
    repo_root: Path,
) -> None:
    tuning_dir = repo_root / "configs" / "tuning"
    control = load_config(tuning_dir / "large_no_box_cvae.yaml", TuningConfig)
    curve = load_config(tuning_dir / "large_curve_cvae.yaml", TuningConfig)
    base = load_yaml(repo_root / "configs" / control.base)

    hidden = expand_settings(base, control, "control")
    seen = {setting.name: setting for setting in expand_settings(base, curve, "curve")}

    # 700 and 20,000 scenes, one seed, each the model of the curve but for the obstacles.
    assert [setting.name for setting in hidden] == [
        "train_scene_fraction0p035_s0",
        "train_scene_fraction1p0_s0",
    ]
    for setting in hidden:
        assert setting.training.data.hide_obstacles
        reference = seen[setting.name].training
        assert setting.training == dataclasses.replace(
            reference, data=dataclasses.replace(reference.data, hide_obstacles=True)
        )
    assert not any(setting.training.data.hide_obstacles for setting in seen.values())


def test_shipped_grid_is_the_one_the_owner_set(repo_root: Path) -> None:
    config = load_config(repo_root / "configs" / "tuning" / "cvae_beta_latent.yaml", TuningConfig)

    # Beta in {0.02, 0.1, 0.5, 2.0} and latent size in {2, 4}, one seed, one path per class
    # and selection from the first pass as when it was run, nothing else changed.
    assert config.base == Path("training/cvae.yaml")
    assert config.fixed == (
        FixedValue("validation.selection_start", "first_pass"),
        FixedValue("data.selection", "one_per_class"),
    )
    assert {axis.key: axis.values for axis in config.grid} == {
        "cvae.beta": (0.02, 0.1, 0.5, 2.0),
        "cvae.latent_size": (2, 4),
    }
    assert config.seeds == (0,)


def test_paths_per_scene_compare_settings_at_equal_steps_warm_up_and_passes(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"
    files = sorted((configs / "tuning" / "paths_per_scene").glob("*.yaml"))
    trainings = {}
    for file in files:
        config = load_config(file, TuningConfig)
        (setting,) = expand_settings(load_yaml(configs / config.base), config, file.name)
        trainings[file.stem] = setting.training

    names = ("k5", "k10", "k20", "scenes5000_k20")
    assert sorted(trainings) == sorted(f"{name}_s{seed}" for name in names for seed in range(3))
    for name in names:
        # The three files of a setting differ in the training seed only.
        first = trainings[f"{name}_s0"]
        for seed in range(3):
            assert trainings[f"{name}_s{seed}"] == dataclasses.replace(first, seed=seed)
        # On development_v2, base encoding, every path of the first k planner seeds,
        # selected on 100 validation scenes.
        assert first.data.dataset == "2026-12-04_1436_development_v2"
        assert (first.data.encoding, first.data.selection) == ("base", "all")
        assert first.validation.scenes == 100 and first.model == "cvae"
    # k paths of every scene for 1,500 / k epochs: the same optimizer steps as k = 5 at 300
    # epochs, with the warm-up of the KL weight scaled alike (13 for 12.5 at k = 20) and as
    # many validation passes as the interval allows (30, 30 and 25).
    for k, warm_up, passes in ((5, 50, 30), (10, 25, 30), (20, 13, 25)):
        training = trainings[f"k{k}_s0"]
        assert training.data.planner_seeds == k
        assert training.data.train_scene_fraction == 1.0
        assert training.optimization.epochs * k == 1500
        assert training.cvae.beta_warmup_epochs == warm_up
        assert training.optimization.epochs // training.validation.every_epochs == passes
    # A quarter of the scenes with k = 20: as many paths as k = 5 on all of them.
    other = trainings["scenes5000_k20_s0"]
    assert (other.data.planner_seeds, other.data.train_scene_fraction) == (20, 0.25)
    assert other == dataclasses.replace(
        trainings["k5_s0"],
        data=dataclasses.replace(
            trainings["k5_s0"].data, planner_seeds=20, train_scene_fraction=0.25
        ),
    )


def test_encodings_at_k20_differ_from_the_base_runs_in_what_the_model_is_shown(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"

    def training_of(file: Path) -> object:
        config = load_config(file, TuningConfig)
        (setting,) = expand_settings(load_yaml(configs / config.base), config, file.name)
        return setting.training

    files = sorted((configs / "tuning" / "encodings_k20").glob("*.yaml"))
    assert [file.stem for file in files] == [
        f"{kind}_s{seed}" for kind in ("no_box", "tool_frame") for seed in range(3)
    ]
    for seed in range(3):
        # The base runs of item 4 are the runs of k = 20 of the measurement.
        base = training_of(configs / "tuning" / "paths_per_scene" / f"k20_s{seed}.yaml")
        for kind, change in (
            ("tool_frame", {"encoding": "tool_frame"}),
            ("no_box", {"hide_obstacles": True}),
        ):
            training = training_of(configs / "tuning" / "encodings_k20" / f"{kind}_s{seed}.yaml")
            assert training == dataclasses.replace(
                base, data=dataclasses.replace(base.data, **change)
            ), kind


def test_scene_curve_trains_every_size_for_equal_steps_and_selects_after_the_warm_up(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"
    files = sorted((configs / "tuning" / "scene_curve").glob("*.yaml"))
    trainings = {}
    for file in files:
        config = load_config(file, TuningConfig)
        (setting,) = expand_settings(load_yaml(configs / config.base), config, file.name)
        trainings[file.stem] = setting.training

    # The chain that the owner set on 2026-12-05: 20,000 scenes with seeds 0-2 and the
    # MSE baseline with seed 0, 10,000 scenes with seeds 0-2, 5,000 scenes with seed 0.
    assert sorted(trainings) == sorted(
        [f"cvae_scenes20000_s{seed}" for seed in range(3)]
        + ["mse_scenes20000_s0", "cvae_scenes5000_s0"]
        + [f"cvae_scenes10000_s{seed}" for seed in range(3)]
    )
    for name, training in trainings.items():
        scenes = int(name.split("scenes")[1].split("_")[0])
        assert training.data.dataset == "2026-12-04_1436_development_v2"
        assert training.data.planner_seeds == 20
        assert training.data.train_scene_fraction * 20_000 == scenes
        # The optimizer steps of 20,000 scenes at 75 epochs, and 25 validation passes.
        assert training.optimization.epochs * training.data.train_scene_fraction == 75
        assert training.optimization.epochs // training.validation.every_epochs == 25
        assert training.validation.scenes == 300
        assert training.validation.selection_start == "after_warmup"
        assert training.seed == int(name[-1])
        if training.cvae is not None:
            assert training.cvae.beta_warmup_epochs * training.data.train_scene_fraction == 13
    # The baseline is the CVAE of the same scenes but for the model.
    cvae, mse = trainings["cvae_scenes20000_s0"], trainings["mse_scenes20000_s0"]
    assert mse.model == "mse" and mse.cvae is None
    assert to_data(mse) == to_data(cvae) | {"model": "mse", "cvae": None}


def test_final_training_is_the_curve_at_20000_scenes_and_the_baseline_trains_longer(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"

    def training_of(file: Path) -> object:
        config = load_config(file, TuningConfig)
        # The dataset of the final runs is given by tune.py --dataset, as it is generated
        # after the config.
        if file.parent.name == "final":
            assert "data.dataset" not in {value.key for value in config.fixed}, file.name
        (setting,) = expand_settings(load_yaml(configs / config.base), config, file.name)
        return setting.training

    files = sorted((configs / "tuning" / "final").glob("*.yaml"))
    assert sorted(file.stem for file in files) == sorted(
        f"{kind}_s{seed}" for kind in ("cvae", "mse", "mse_long") for seed in range(3)
    )
    curve = configs / "tuning" / "scene_curve"
    for seed in range(3):
        cvae = training_of(configs / "tuning" / "final" / f"cvae_s{seed}.yaml")
        reference = training_of(curve / f"cvae_scenes20000_s{seed}.yaml")
        assert to_data(cvae)["data"] | {"dataset": None} == to_data(reference)["data"] | {
            "dataset": None
        }
        assert to_data(cvae) | {"data": None} == to_data(reference) | {"data": None}
        baseline = training_of(curve / "mse_scenes20000_s0.yaml")
        for kind, epochs, every in (("mse", 300, 12), ("mse_long", 600, 24)):
            mse = training_of(configs / "tuning" / "final" / f"{kind}_s{seed}.yaml")
            assert (mse.optimization.epochs, mse.validation.every_epochs) == (epochs, every)
            assert mse.optimization.epochs // mse.validation.every_epochs == 25
            assert mse.seed == seed
            assert to_data(mse) | {
                "data": None,
                "optimization": None,
                "validation": None,
                "seed": None,
            } == (
                to_data(baseline)
                | {"data": None, "optimization": None, "validation": None, "seed": None}
            )
            assert to_data(mse)["validation"] == to_data(baseline)["validation"] | {
                "every_epochs": every
            }
            # The same data and optimizer as the baseline of the curve, on another dataset.
            assert to_data(mse)["data"] | {"dataset": None} == to_data(baseline)["data"] | {
                "dataset": None
            }
            assert to_data(mse)["optimization"] == to_data(baseline)["optimization"] | {
                "epochs": epochs
            }


def test_ablation_of_the_dataset_size_is_the_final_training_on_fewer_scenes(
    repo_root: Path,
) -> None:
    configs = repo_root / "configs"

    def training_of(file: Path) -> object:
        config = load_config(file, TuningConfig)
        # The dataset is given by tune.py --dataset, as for the final training.
        assert "data.dataset" not in {value.key for value in config.fixed}, file.name
        (setting,) = expand_settings(load_yaml(configs / config.base), config, file.name)
        return setting.training

    files = sorted((configs / "tuning" / "final_scenes").glob("*.yaml"))
    # 5,000 and 10,000 scenes, three seeds each (owner, docs/DECISIONS.md, 2026-12-08).
    assert sorted(file.stem for file in files) == sorted(
        f"cvae_scenes{scenes}_s{seed}" for scenes in (5000, 10000) for seed in range(3)
    )
    for file in files:
        scenes = int(file.stem.split("scenes")[1].split("_")[0])
        seed = int(file.stem[-1])
        training = training_of(file)
        final = training_of(configs / "tuning" / "final" / f"cvae_s{seed}.yaml")
        share = training.data.train_scene_fraction
        assert share * 20_000 == scenes
        # The optimizer steps of the final training, with 25 validation passes and a
        # warm-up of the same share of the training.
        assert training.optimization.epochs * share == final.optimization.epochs == 75
        assert training.optimization.epochs // training.validation.every_epochs == 25
        assert training.cvae.beta_warmup_epochs * share == final.cvae.beta_warmup_epochs
        # Everything else is the final training of the same seed.
        assert to_data(training) | {
            "data": None,
            "optimization": None,
            "validation": None,
            "cvae": None,
        } == to_data(final) | {"data": None, "optimization": None, "validation": None, "cvae": None}
        assert to_data(training)["data"] == to_data(final)["data"] | {"train_scene_fraction": share}
        assert to_data(training)["validation"] == to_data(final)["validation"] | {
            "every_epochs": training.validation.every_epochs
        }
        assert to_data(training)["cvae"] == to_data(final)["cvae"] | {
            "beta_warmup_epochs": training.cvae.beta_warmup_epochs
        }
        assert to_data(training)["optimization"] == to_data(final)["optimization"] | {
            "epochs": training.optimization.epochs
        }
