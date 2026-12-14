"""Tests of the training config schema and of the shipped training configs."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from movefree.config import (
    CollisionConfig,
    ConfigError,
    CvaeConfig,
    OptimizationConfig,
    TrainingConfig,
    from_dict,
    load_config,
    to_data,
)

CVAE = {
    "latent_size": 4,
    "encoder_hidden_sizes": [64, 64],
    "beta": 0.02,
    "beta_warmup_epochs": 5,
}


def valid_training() -> dict:
    return {
        "model": "mse",
        "robot": "robots/ur5e.yaml",
        "collision": "collision/checker.yaml",
        "data": {
            "dataset": "2026-12-01_1514_development",
            "train_split": "train",
            "validation_split": "validation",
            "waypoints": 16,
            "selection": "one_per_class",
            "train_scene_fraction": 0.5,
        },
        "seed": 3,
        "device": "cpu",
        "network": {"hidden_sizes": [64, 32]},
        "optimization": {"learning_rate": 1.0e-3, "batch_size": 32, "epochs": 10},
        "validation": {"samples": 8, "every_epochs": 5},
    }


def with_value(path: tuple[str, ...], value: object) -> dict:
    data = copy.deepcopy(valid_training())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_valid_training_config_is_loaded_and_survives_the_way_back() -> None:
    config = from_dict(TrainingConfig, valid_training())

    assert config.robot == Path("robots/ur5e.yaml")
    assert (config.data.waypoints, config.data.selection) == (16, "one_per_class")
    assert config.data.train_scene_fraction == 0.5
    assert (config.seed, config.device) == (3, "cpu")
    assert config.model == "mse"
    assert config.network.hidden_sizes == (64, 32)
    assert config.optimization == OptimizationConfig(learning_rate=1e-3, batch_size=32, epochs=10)
    assert (config.validation.samples, config.validation.every_epochs) == (8, 5)
    assert from_dict(TrainingConfig, to_data(config)) == config
    for device in ("mps", "cuda"):
        assert from_dict(TrainingConfig, with_value(("device",), device)).device == device
    for selection in ("all", "shortest_per_class"):
        config = from_dict(TrainingConfig, with_value(("data", "selection"), selection))
        assert config.data.selection == selection


def test_paths_of_every_planner_seed_are_used_unless_the_config_names_the_first_k() -> None:
    default = from_dict(TrainingConfig, valid_training())
    first = from_dict(TrainingConfig, with_value(("data", "planner_seeds"), 5))

    # A config that was stored before the value existed uses every stored planner seed.
    assert "planner_seeds" not in valid_training()["data"]
    assert (default.data.planner_seeds, first.data.planner_seeds) == (None, 5)
    assert to_data(default)["data"]["planner_seeds"] is None
    assert from_dict(TrainingConfig, to_data(first)) == first
    with pytest.raises(ConfigError):
        from_dict(TrainingConfig, with_value(("data", "planner_seeds"), True))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        # A path of two waypoints has no inner waypoint to predict.
        (("data", "waypoints"), 2, "waypoints must be at least 3"),
        (("data", "train_scene_fraction"), 0.0, r"train_scene_fraction must lie in \(0, 1\]"),
        (("data", "train_scene_fraction"), 1.5, r"train_scene_fraction must lie in \(0, 1\]"),
        (("data", "validation_split"), "train", "train_split and validation_split must differ"),
        (
            ("data", "selection"),
            "shortest",
            "expected one of 'all', 'one_per_class', 'shortest_per_class'",
        ),
        # A name, not a path: the folder is looked up in the data directory.
        (("data", "dataset"), "data/development", "dataset must be a name"),
        (("data", "dataset"), "../development", "dataset must be a name"),
        (("data", "train_split"), "", "train_split must be a name"),
        (("data", "planner_seeds"), 0, "planner_seeds must be at least 1"),
        (("seed",), -1, "seed must not be negative"),
        (("model",), "vae", "expected one of 'mse', 'cvae'"),
        # The model cvae needs its section, and the baseline has none.
        (("model",), "cvae", "the model is 'cvae' and the section is missing"),
        (("cvae",), CVAE, "the model is 'mse' and the section is present"),
        (("network", "hidden_sizes"), [], "hidden_sizes must list at least one layer"),
        (("network", "hidden_sizes"), [64, 0], "hidden_sizes must list at least one layer"),
        (("optimization", "learning_rate"), 0.0, "learning_rate must be positive"),
        (("optimization", "batch_size"), 0, "batch_size must be at least 1"),
        (("optimization", "epochs"), 0, "epochs must be at least 1"),
        (("validation", "samples"), 0, "samples must be at least 1"),
        (("validation", "every_epochs"), 0, "every_epochs must be at least 1"),
        (("device",), "gpu", "expected one of 'cpu', 'mps', 'cuda'"),
    ],
)
def test_invalid_values_are_rejected(path: tuple[str, ...], value: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(TrainingConfig, with_value(path, value))


@pytest.mark.parametrize("model", ["mse", "cvae"])
def test_documented_config_is_the_published_model_of_seed_0(repo_root: Path, model: str) -> None:
    # The commented config that a user starts from trains the published model of
    # training seed 0, whose resolved config is configs/training/final/<model>_s0.yaml.
    training = repo_root / "configs" / "training"
    documented = load_config(training / f"{model}.yaml", TrainingConfig)

    assert documented == load_config(training / "final" / f"{model}_s0.yaml", TrainingConfig)
    assert documented.model == model
    assert documented.data.dataset == "2026-12-06_0818_final"
    assert documented.device == "cpu"
    # The targets are checked with the margin of the evaluation.
    assert (repo_root / "configs" / documented.robot).is_file()
    collision = load_config(repo_root / "configs" / documented.collision, CollisionConfig)
    assert collision.safety_margin == 0.01


def test_cvae_has_a_section_of_its_own_and_the_baseline_has_none() -> None:
    baseline = from_dict(TrainingConfig, valid_training())
    cvae = from_dict(TrainingConfig, valid_training() | {"model": "cvae", "cvae": CVAE})

    assert baseline.cvae is None
    assert cvae.cvae == CvaeConfig(
        latent_size=4, encoder_hidden_sizes=(64, 64), beta=0.02, beta_warmup_epochs=5
    )
    # Both survive the way back; a config of the baseline that was stored before the
    # section existed has no such key and is read as it was.
    for config in (baseline, cvae):
        assert from_dict(TrainingConfig, to_data(config)) == config
    assert to_data(baseline)["cvae"] is None
    assert from_dict(TrainingConfig, valid_training()) == baseline


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"latent_size": 0}, "latent_size must be at least 1"),
        ({"encoder_hidden_sizes": []}, "encoder_hidden_sizes must list at least one layer"),
        ({"encoder_hidden_sizes": [64, 0]}, "encoder_hidden_sizes must list at least one layer"),
        ({"beta": -0.1}, "beta must be finite and not negative"),
        ({"beta_warmup_epochs": -1}, "beta_warmup_epochs must not be negative"),
    ],
)
def test_invalid_values_of_the_cvae_are_rejected(changes: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(TrainingConfig, valid_training() | {"model": "cvae", "cvae": CVAE | changes})


def test_documented_models_differ_in_the_model_and_its_schedule_only(repo_root: Path) -> None:
    training = repo_root / "configs" / "training"

    cvae = load_config(training / "cvae.yaml", TrainingConfig)
    baseline = load_config(training / "mse.yaml", TrainingConfig)

    assert cvae.cvae is not None and baseline.cvae is None
    # The same data, seed, device, decoder size, learning rate, batches and validation
    # samples; the CVAE takes fewer epochs, with its passes scaled to the same number.
    same = to_data(cvae) | {"model": "mse", "cvae": None}
    same["optimization"]["epochs"] = baseline.optimization.epochs
    same["validation"]["every_epochs"] = baseline.validation.every_epochs
    assert same == to_data(baseline)
    # A pass runs every few epochs and after the last one: with whole intervals,
    # the epochs over the interval.
    for model in (cvae, baseline):
        assert model.optimization.epochs % model.validation.every_epochs == 0
    passes = cvae.optimization.epochs // cvae.validation.every_epochs
    assert passes == baseline.optimization.epochs // baseline.validation.every_epochs
    # A KL weight that is not zero, reached after a warm-up within the training.
    assert cvae.cvae.beta > 0.0
    assert 0 < cvae.cvae.beta_warmup_epochs < cvae.optimization.epochs


def test_target_of_a_model_is_joint_angles_unless_the_config_asks_for_offsets() -> None:
    default = from_dict(TrainingConfig, valid_training())
    offsets = from_dict(TrainingConfig, with_value(("data", "target"), "offsets"))

    # A config that was stored before the value existed predicts joint angles.
    assert "target" not in valid_training()["data"]
    assert (default.data.target, offsets.data.target) == ("absolute", "offsets")
    assert to_data(default)["data"]["target"] == "absolute"
    assert from_dict(TrainingConfig, to_data(offsets)) == offsets
    with pytest.raises(ConfigError, match="expected one of 'absolute', 'offsets'"):
        from_dict(TrainingConfig, with_value(("data", "target"), "relative"))


def test_validation_passes_run_on_all_scenes_unless_some_are_set_apart() -> None:
    default = from_dict(TrainingConfig, valid_training())
    apart = from_dict(TrainingConfig, with_value(("validation", "scenes"), 100))

    # A config that was stored before the value existed selects on all validation scenes.
    assert "scenes" not in valid_training()["validation"]
    assert (default.validation.scenes, apart.validation.scenes) == (None, 100)
    assert to_data(default)["validation"]["scenes"] is None
    assert from_dict(TrainingConfig, to_data(apart)) == apart
    with pytest.raises(ConfigError, match="scenes must be at least 1 or null"):
        from_dict(TrainingConfig, with_value(("validation", "scenes"), 0))


def test_model_is_selected_from_the_first_pass_unless_the_config_waits_for_the_warm_up() -> None:
    default = from_dict(TrainingConfig, valid_training())
    after = from_dict(TrainingConfig, with_value(("validation", "selection_start"), "after_warmup"))

    # A config that was stored before the value existed selected from the first pass.
    assert "selection_start" not in valid_training()["validation"]
    assert default.validation.selection_start == "first_pass"
    assert after.validation.selection_start == "after_warmup"
    assert to_data(default)["validation"]["selection_start"] == "first_pass"
    assert from_dict(TrainingConfig, to_data(after)) == after
    with pytest.raises(ConfigError, match="expected one of 'first_pass', 'after_warmup'"):
        from_dict(TrainingConfig, with_value(("validation", "selection_start"), "last_epoch"))


@pytest.mark.parametrize(("warmup", "refused"), [(9, False), (10, True), (11, True)])
def test_selection_after_the_warm_up_needs_a_warm_up_shorter_than_the_training(
    warmup: int, refused: bool
) -> None:
    data = with_value(("validation", "selection_start"), "after_warmup")
    data |= {"model": "cvae", "cvae": CVAE | {"beta_warmup_epochs": warmup}}
    assert data["optimization"]["epochs"] == 10

    if refused:
        with pytest.raises(ConfigError, match="needs a warm-up shorter than the training"):
            from_dict(TrainingConfig, data)
    else:
        assert from_dict(TrainingConfig, data).cvae.beta_warmup_epochs == warmup
    # From the first pass on, any warm-up is accepted, as before.
    data["validation"]["selection_start"] = "first_pass"
    assert from_dict(TrainingConfig, data).cvae.beta_warmup_epochs == warmup
