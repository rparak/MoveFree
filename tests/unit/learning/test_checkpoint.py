"""Tests of the checkpoint of a trained model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from movefree.config import NetworkConfig, OptimizationConfig
from movefree.learning import (
    CHECKPOINT_FORMAT,
    CheckpointError,
    MseModel,
    TrainingData,
    build_mse_model,
    load_checkpoint,
    save_checkpoint,
    train,
)

CPU = torch.device("cpu")
WAYPOINTS = 10
TRAINING_CONFIG = {"model": "mse", "seed": 4, "data": {"waypoints": WAYPOINTS}}


@pytest.fixture(scope="module")
def trained(arm3_training_data: TrainingData) -> MseModel:
    model = build_mse_model(
        NetworkConfig(hidden_sizes=(24, 12)), WAYPOINTS, arm3_training_data.normalization, 4, CPU
    )
    train(model, arm3_training_data, OptimizationConfig(1e-3, 16, 3), seed=4)
    return model


def save(path: Path, model: MseModel) -> None:
    save_checkpoint(path, model, epoch=3, dataset_version="abc123", training_config=TRAINING_CONFIG)


def test_stored_model_gives_the_same_paths_without_the_dataset(
    tmp_path: Path, trained: MseModel, arm3_training_data: TrainingData
) -> None:
    save(tmp_path / "checkpoint.pt", trained)

    checkpoint = load_checkpoint(tmp_path / "checkpoint.pt", CPU)

    model = checkpoint.model
    assert (checkpoint.epoch, checkpoint.dataset_version) == (3, "abc123")
    assert checkpoint.training_config == TRAINING_CONFIG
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
        "dataset_version",
        "epoch",
        "format",
        "model",
        "network",
        "normalization",
        "state",
        "training_config",
    ]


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
    with pytest.raises(CheckpointError, match=r"list.pt: not a checkpoint of format 1"):
        load_checkpoint(tmp_path / "list.pt", CPU)

    save(tmp_path / "checkpoint.pt", trained)
    content = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    not_finite = {name: values.clone() for name, values in content["state"].items()}
    next(iter(not_finite.values())).fill_(float("nan"))
    changes = {
        "newer.pt": ({"format": CHECKPOINT_FORMAT + 1}, r"its format is 2"),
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
        "epoch.pt": ({"epoch": "three"}, "the epoch must be an integer"),
        "version.pt": ({"dataset_version": 7}, "the dataset version a string"),
        "config.pt": ({"training_config": [1, 2]}, "the training config must be a mapping"),
        "weights.pt": ({"state": not_finite}, "the weights of the model are not all finite"),
    }
    for name, (change, message) in changes.items():
        torch.save(content | change, tmp_path / name)
        with pytest.raises(CheckpointError, match=message):
            load_checkpoint(tmp_path / name, CPU)
    incomplete = {key: value for key, value in content.items() if key != "normalization"}
    torch.save(incomplete, tmp_path / "incomplete.pt")
    with pytest.raises(CheckpointError, match="the content is not what a checkpoint holds"):
        load_checkpoint(tmp_path / "incomplete.pt", CPU)


@pytest.mark.parametrize(
    "arguments",
    [
        # Values that are stored without an error but cannot be read back without unpickling.
        {"training_config": {"robot": Path("robots/ur5e.yaml")}},
        {"training_config": {"learning_rate": np.float64(1e-3)}},
        {"epoch": np.int64(3)},
        # Values that the checks of a checkpoint refuse.
        {"epoch": "three"},
        {"dataset_version": None},
    ],
)
def test_content_that_could_not_be_loaded_again_is_not_written(
    tmp_path: Path, trained: MseModel, arguments: dict
) -> None:
    stored = {"epoch": 3, "dataset_version": "abc123", "training_config": TRAINING_CONFIG}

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

    save_checkpoint(
        tmp_path / "checkpoint.pt", trained, epoch=1, dataset_version="abc", training_config=config
    )

    assert load_checkpoint(tmp_path / "checkpoint.pt", CPU).training_config == config


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_device_that_the_machine_lacks_is_not_reported_as_a_broken_file(
    tmp_path: Path, trained: MseModel
) -> None:
    save(tmp_path / "checkpoint.pt", trained)

    with pytest.raises((AssertionError, RuntimeError)) as error:
        load_checkpoint(tmp_path / "checkpoint.pt", torch.device("cuda"))

    assert not isinstance(error.value, CheckpointError)
