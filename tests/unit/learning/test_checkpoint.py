"""Tests of the checkpoint of a trained model."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from movefree.config import (
    CvaeConfig,
    NetworkConfig,
    OptimizationConfig,
    RobotConfig,
    ValidationConfig,
)
from movefree.learning import (
    CHECKPOINT_FORMAT,
    DERIVED_SIZE,
    CheckpointError,
    MseModel,
    Normalization,
    SceneOutcome,
    ToolFrame,
    TrainingData,
    ValidationReport,
    build_cvae_model,
    build_mse_model,
    load_checkpoint,
    save_checkpoint,
    train,
)

CPU = torch.device("cpu")
WAYPOINTS = 10
UNSOLVED = ValidationReport(1, (SceneOutcome(0, (False,), ("left",), ("left",), (), None, None),))
TRAINING_CONFIG = {"model": "mse", "seed": 4, "data": {"waypoints": WAYPOINTS}}
RATES = {"any_of_n_success": 0.25, "per_sample_success": 0.125, "class_coverage": 0.2}


@pytest.fixture(scope="module")
def trained(arm3_training_data: TrainingData) -> MseModel:
    model = build_mse_model(
        NetworkConfig(hidden_sizes=(24, 12)), WAYPOINTS, arm3_training_data.normalization, 4, CPU
    )
    train(
        model,
        arm3_training_data,
        OptimizationConfig(1e-3, 16, 3),
        ValidationConfig(samples=1, every_epochs=3),
        lambda candidate: UNSOLVED,
        seed=4,
    )
    return model


STORED = {
    "epoch": 3,
    "validation": RATES,
    "training_config": TRAINING_CONFIG,
    "dataset_name": "2026-12-01_1514_development",
    "dataset_version": "abc123",
    "git_commit": "0123456789abcdef0123456789abcdef01234567",
    "work_tree_modified": False,
}


def save(path: Path, model: MseModel) -> None:
    save_checkpoint(path, model, **STORED)


def test_stored_model_gives_the_same_paths_without_the_dataset(
    tmp_path: Path, trained: MseModel, arm3_training_data: TrainingData
) -> None:
    save(tmp_path / "checkpoint.pt", trained)

    checkpoint = load_checkpoint(tmp_path / "checkpoint.pt", CPU)

    model = checkpoint.model
    # Where the model came from: epoch and validation, config, dataset, code, PyTorch.
    assert (checkpoint.epoch, checkpoint.validation) == (3, RATES)
    assert checkpoint.training_config == TRAINING_CONFIG
    assert checkpoint.dataset_name == "2026-12-01_1514_development"
    assert checkpoint.dataset_version == "abc123"
    assert checkpoint.git_commit == "0123456789abcdef0123456789abcdef01234567"
    assert checkpoint.work_tree_modified is False
    assert checkpoint.torch_version == str(torch.__version__)
    assert type(checkpoint.torch_version) is str
    assert not model.training
    assert model.network.hidden_sizes == (24, 12)
    assert (model.network.waypoints, model.network.dof) == (WAYPOINTS, 3)
    for name, values in trained.state_dict().items():
        assert torch.equal(model.state_dict()[name], values)
    # The normalization comes back in float64, value for value.
    for field in ("joint_mean", "joint_std", "obstacle_mean", "obstacle_std"):
        stored = getattr(model.normalization, field)
        assert stored.dtype == np.float64
        assert np.array_equal(stored, getattr(arm3_training_data.normalization, field))
    for x in arm3_training_data.validation.paths.inputs:
        assert np.array_equal(model.sample(x, 1, seed=0), trained.sample(x, 1, seed=0))


def test_checkpoint_is_read_without_running_code_of_the_file(
    tmp_path: Path, trained: MseModel
) -> None:
    save(tmp_path / "checkpoint.pt", trained)

    content = torch.load(tmp_path / "checkpoint.pt", weights_only=True)

    assert content["format"] == CHECKPOINT_FORMAT
    assert content["model"] == "mse"
    assert content["network"] == {
        "input_size": 33,
        "hidden_sizes": [24, 12],
        "waypoints": WAYPOINTS,
        "dof": 3,
    }
    assert sorted(content) == [
        "dataset_name",
        "dataset_version",
        "epoch",
        "format",
        "git_commit",
        "model",
        "network",
        "normalization",
        "state",
        "torch_version",
        "training_config",
        "validation",
        "work_tree_modified",
    ]
    assert content["torch_version"] == str(torch.__version__)


def test_model_that_is_shown_no_obstacle_stays_so_after_it_is_stored(
    tmp_path: Path, trained: MseModel, arm3_training_data: TrainingData
) -> None:
    hidden = MseModel(
        copy.deepcopy(trained.network),
        dataclasses.replace(trained.normalization, hide_obstacles=True),
    )
    save(tmp_path / "seen.pt", trained)
    save(tmp_path / "hidden.pt", hidden)

    model = load_checkpoint(tmp_path / "hidden.pt", CPU).model

    assert model.normalization.hide_obstacles
    assert not load_checkpoint(tmp_path / "seen.pt", CPU).model.normalization.hide_obstacles
    # The flag is written only for such a model: the file of any other is as before.
    assert (
        "hide_obstacles" not in torch.load(tmp_path / "seen.pt", weights_only=True)["normalization"]
    )
    # Its paths do not depend on the obstacles of a scene.
    x = arm3_training_data.validation.paths.inputs[0]
    without = x.copy()
    without[6:] = 0.0
    assert x[6:].any()
    assert np.array_equal(model.sample(x, 1, seed=0), model.sample(without, 1, seed=0))
    assert np.array_equal(model.sample(x, 1, seed=0), hidden.sample(x, 1, seed=0))
    content = torch.load(tmp_path / "hidden.pt", weights_only=True)
    for name, flag in {
        "false.pt": torch.tensor(False),
        "number.pt": torch.tensor(1),
        "plain.pt": True,
        "two.pt": torch.tensor([True, True]),
    }.items():
        torch.save(
            content | {"normalization": content["normalization"] | {"hide_obstacles": flag}},
            tmp_path / name,
        )
        with pytest.raises(CheckpointError, match="hide_obstacles must be a true boolean"):
            load_checkpoint(tmp_path / name, CPU)


def test_checkpoint_is_never_overwritten(tmp_path: Path, trained: MseModel) -> None:
    save(tmp_path / "checkpoint.pt", trained)
    before = (tmp_path / "checkpoint.pt").read_bytes()

    with pytest.raises(CheckpointError, match="exists already; a checkpoint is never overwritten"):
        save(tmp_path / "checkpoint.pt", trained)

    assert (tmp_path / "checkpoint.pt").read_bytes() == before


def test_what_is_not_a_checkpoint_of_this_format_is_refused(
    tmp_path: Path, trained: MseModel
) -> None:
    with pytest.raises(CheckpointError, match="does not exist"):
        load_checkpoint(tmp_path / "missing.pt", CPU)
    (tmp_path / "text.pt").write_text("not a checkpoint", encoding="utf-8")
    with pytest.raises(CheckpointError, match="cannot read .* as a checkpoint"):
        load_checkpoint(tmp_path / "text.pt", CPU)
    torch.save([1, 2, 3], tmp_path / "list.pt")
    with pytest.raises(CheckpointError, match=r"list.pt: not a checkpoint of format 2"):
        load_checkpoint(tmp_path / "list.pt", CPU)

    save(tmp_path / "checkpoint.pt", trained)
    content = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    not_finite = {name: values.clone() for name, values in content["state"].items()}
    next(iter(not_finite.values())).fill_(float("nan"))
    changes = {
        "newer.pt": ({"format": CHECKPOINT_FORMAT + 1}, r"its format is 3"),
        # The format before this one, which lacked the commit and the PyTorch version.
        "older.pt": ({"format": 1}, r"not a checkpoint of format 2 \(its format is 1\)"),
        "kind.pt": ({"model": "diffusion"}, "a model of the unknown kind 'diffusion'"),
        "sizes.pt": (
            {"network": content["network"] | {"hidden_sizes": [24, 13]}},
            "the content is not what a checkpoint holds",
        ),
        "robot.pt": (
            {"network": content["network"] | {"dof": 2}},
            r"joint_mean must be finite with the shape \(2,\), got the shape \(3,\)",
        ),
        # A normalization of another shape would fail only when a path is sampled.
        "statistics.pt": (
            {"normalization": content["normalization"] | {"obstacle_mean": torch.zeros(2)}},
            r"obstacle_mean must be finite with the shape \(6,\), got the shape \(2,\)",
        ),
        "nan_statistics.pt": (
            {
                "normalization": content["normalization"]
                | {"joint_std": torch.full((3,), float("nan"), dtype=torch.float64)}
            },
            "joint_std must be finite",
        ),
        "epoch.pt": ({"epoch": "three"}, "the value epoch must be of the type int"),
        "true.pt": ({"epoch": True}, "the value epoch must be of the type int"),
        "version.pt": ({"dataset_version": 7}, "dataset_version must be of the type str"),
        "config.pt": ({"training_config": [1, 2]}, "training_config must be of the type dict"),
        "commit.pt": ({"git_commit": None}, "git_commit must be of the type str"),
        "modified.pt": ({"work_tree_modified": "no"}, "work_tree_modified must be of the type"),
        "rates.pt": ({"validation": None}, "validation must be of the type dict"),
        "no_rates.pt": ({"validation": {}}, "the validation must hold the rates"),
        "nan_rate.pt": (
            {"validation": RATES | {"any_of_n_success": float("nan")}},
            "the validation must hold the rates",
        ),
        "large_rate.pt": (
            {"validation": RATES | {"class_coverage": 1.5}},
            "as numbers from 0 to 1",
        ),
        "other_rate.pt": (
            {"validation": RATES | {"loss": 0.5}},
            "the validation must hold the rates",
        ),
        "epoch_zero.pt": ({"epoch": 0}, "the epoch must be at least 1, got 0"),
        "weights.pt": ({"state": not_finite}, "the weights of the model are not all finite"),
    }
    for name, (change, message) in changes.items():
        torch.save(content | change, tmp_path / name)
        with pytest.raises(CheckpointError, match=message):
            load_checkpoint(tmp_path / name, CPU)
    for missing in ("normalization", "git_commit", "torch_version", "dataset_name"):
        incomplete = {key: value for key, value in content.items() if key != missing}
        torch.save(incomplete, tmp_path / f"without_{missing}.pt")
        with pytest.raises(CheckpointError, match="the content is not what a checkpoint holds"):
            load_checkpoint(tmp_path / f"without_{missing}.pt", CPU)


@pytest.mark.parametrize(
    "arguments",
    [
        # Values that are stored without an error but cannot be read back without unpickling.
        {"training_config": {"robot": Path("robots/ur5e.yaml")}},
        {"training_config": {"learning_rate": np.float64(1e-3)}},
        {"epoch": np.int64(3)},
        {"validation": {"any_of_n_success": np.float64(0.5)}},
        # Values that the checks of a checkpoint refuse.
        {"epoch": "three"},
        {"dataset_version": None},
        {"git_commit": None},
        {"epoch": 0},
        {"validation": {}},
        {"validation": RATES | {"per_sample_success": float("nan")}},
    ],
)
def test_content_that_could_not_be_loaded_again_is_not_written(
    tmp_path: Path, trained: MseModel, arguments: dict
) -> None:
    stored = dict(STORED)

    with pytest.raises(CheckpointError, match="the content of a checkpoint cannot be stored"):
        save_checkpoint(tmp_path / "checkpoint.pt", trained, **(stored | arguments))

    # No file, not even a partial one that would block the next attempt.
    assert list(tmp_path.iterdir()) == []
    save_checkpoint(tmp_path / "checkpoint.pt", trained, **stored)
    assert load_checkpoint(tmp_path / "checkpoint.pt", CPU).epoch == 3


def test_plain_values_of_a_training_config_come_back_as_they_were(
    tmp_path: Path, trained: MseModel
) -> None:
    config = {
        "data": {"waypoints": 16, "selection": "one_per_class", "train_scene_fraction": 0.25},
        "network": {"hidden_sizes": [512, 512]},
        "expert_safety_margin": None,
        "deterministic": True,
    }

    save_checkpoint(tmp_path / "checkpoint.pt", trained, **(STORED | {"training_config": config}))

    assert load_checkpoint(tmp_path / "checkpoint.pt", CPU).training_config == config


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_device_that_the_machine_lacks_is_not_reported_as_a_broken_file(
    tmp_path: Path, trained: MseModel
) -> None:
    save(tmp_path / "checkpoint.pt", trained)

    with pytest.raises((AssertionError, RuntimeError)) as error:
        load_checkpoint(tmp_path / "checkpoint.pt", torch.device("cuda"))

    assert not isinstance(error.value, CheckpointError)


def test_model_of_the_tool_frame_encoding_is_read_back_with_the_config_of_its_robot(
    tmp_path: Path, arm3: RobotConfig, fixtures_root: Path, arm3_training_data: TrainingData
) -> None:
    normalization = Normalization.fit(
        arm3_training_data.train.paths, tool_frame=ToolFrame(arm3, fixtures_root, 0.02)
    )
    cvae = CvaeConfig(latent_size=2, encoder_hidden_sizes=(8,), beta=0.1, beta_warmup_epochs=1)
    models = {
        "mse.pt": build_mse_model(NetworkConfig((16,)), WAYPOINTS, normalization, 1, CPU),
        "cvae.pt": build_cvae_model(NetworkConfig((16,)), cvae, WAYPOINTS, normalization, 1, CPU),
    }
    inputs = arm3_training_data.validation.paths.inputs
    for name, model in models.items():
        # The model takes the 33 values of an encoding and is given 33 + 24.
        assert model.normalization.input_size == 33 + DERIVED_SIZE
        save(tmp_path / name, model)

        loaded = load_checkpoint(tmp_path / name, CPU, arm3, fixtures_root).model

        assert loaded.normalization.encoding == "tool_frame"
        assert loaded.normalization.tool_frame.min_horizontal_distance == 0.02
        for field in ("tool_mean", "tool_std", "frame_mean", "frame_std"):
            assert np.array_equal(
                getattr(loaded.normalization, field), getattr(normalization, field)
            )
        for x in inputs[:3]:
            assert np.array_equal(loaded.sample(x, 2, seed=5), model.sample(x, 2, seed=5))
        with pytest.raises(CheckpointError, match="read with the config of its robot"):
            load_checkpoint(tmp_path / name, CPU)
    content = torch.load(tmp_path / "mse.pt", weights_only=True)
    stored = content["normalization"]
    changes = {
        "negative.pt": (
            stored
            | {"tool_frame_min_horizontal_distance": torch.tensor(-0.1, dtype=torch.float64)},
            "must be a positive length",
        ),
        "single.pt": (
            stored | {"tool_frame_min_horizontal_distance": torch.tensor(0.02)},
            "must be a positive length",
        ),
        "no_statistics.pt": (
            {key: value for key, value in stored.items() if key != "frame_std"},
            r"lacks the value\(s\) \['frame_std'\]",
        ),
        "no_distance.pt": (
            {
                key: value
                for key, value in stored.items()
                if key != "tool_frame_min_horizontal_distance"
            },
            "statistics of derived values without",
        ),
        "shape.pt": (stored | {"tool_mean": torch.zeros(3, dtype=torch.float64)}, r"\(9,\)"),
    }
    for name, (normalization_content, message) in changes.items():
        torch.save(content | {"normalization": normalization_content}, tmp_path / name)
        with pytest.raises(CheckpointError, match=message):
            load_checkpoint(tmp_path / name, CPU, arm3, fixtures_root)
    # The file of a model of the base encoding holds nothing of the tool frame.
    save(
        tmp_path / "base.pt",
        build_mse_model(NetworkConfig((16,)), WAYPOINTS, arm3_training_data.normalization, 1, CPU),
    )
    base = torch.load(tmp_path / "base.pt", weights_only=True)["normalization"]
    assert sorted(base) == ["joint_mean", "joint_std", "obstacle_mean", "obstacle_std"]
