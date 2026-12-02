"""The training script end to end, on a small UR5e dataset made by the dataset script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from movefree.config import RobotConfig
from movefree.learning import load_checkpoint, load_split

# Eight training scenes and three validation scenes with two planner seeds each. The
# expert plans at 0.02 m, as for the development dataset, so that every target passes
# the check at the margin of the evaluation when it is loaded.
DATASET = {
    "robot": "robots/ur5e.yaml",
    "scenes": "scenes/train.yaml",
    "collision": "collision/checker.yaml",
    "planner": "planners/rrt_connect.yaml",
    "planner_seeds": 2,
    "checked_waypoints": 16,
    "expert_safety_margin": 0.02,
    "splits": [
        {"name": "train", "first_scene_seed": 0, "scene_count": 8},
        {"name": "validation", "first_scene_seed": 20, "scene_count": 3},
    ],
}
EPOCHS = 4


def run_script(repo_root: Path, script: str, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / script), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module")
def data_dir(ur5e: RobotConfig, repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data directory with one small dataset, made by ``scripts/generate_dataset.py``."""
    root = tmp_path_factory.mktemp("train_script")
    config = root / "dataset.yaml"
    config.write_text(yaml.safe_dump(DATASET), encoding="utf-8")
    done = run_script(
        repo_root,
        "generate_dataset.py",
        *("--config", str(config), "--name", "tiny", "--data-dir", str(root / "data")),
        *("--workers", "2"),
    )
    assert done.returncode == 0, done.stderr
    return root / "data"


def training_config(tmp_path: Path, dataset: str, **changes: object) -> Path:
    config = {
        "model": "mse",
        "robot": "robots/ur5e.yaml",
        "collision": "collision/checker.yaml",
        "data": {
            "dataset": dataset,
            "train_split": "train",
            "validation_split": "validation",
            "waypoints": 16,
            "selection": "one_per_class",
            "train_scene_fraction": 1.0,
        },
        "seed": 1,
        "device": "cpu",
        "network": {"hidden_sizes": [32, 32]},
        "optimization": {"learning_rate": 1.0e-3, "batch_size": 4, "epochs": EPOCHS},
    } | changes
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_run_holds_the_model_the_dataset_version_and_the_losses(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    (dataset_dir,) = data_dir.iterdir()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    config_file = training_config(tmp_path, dataset_dir.name)
    arguments = (
        *("--config", str(config_file), "--name", "train_tiny"),
        *("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir)),
    )

    done = run_script(repo_root, "train.py", *arguments)

    assert done.returncode == 0, done.stderr
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert run_dir.name.endswith("_train_tiny")
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "checkpoint.pt",
        "config.yaml",
        "dataset_version.txt",
        "environment.json",
        "git_commit.txt",
        "metrics.json",
    ]
    # The run records the dataset it used: content hash and folder.
    assert (run_dir / "dataset_version.txt").read_text(encoding="utf-8").split() == [
        manifest["content_hash"],
        dataset_dir.name,
    ]
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert config["script"] == "train.py"
    assert config["dataset"] == {
        "name": dataset_dir.name,
        "content_hash": manifest["content_hash"],
    }
    assert config["training"]["data"]["waypoints"] == 16
    assert config["training"]["seed"] == 1
    assert config["collision"]["safety_margin"] == 0.01
    assert config["robot"]["name"] == "ur5e"
    assert config["torch_threads"] >= 1
    train = load_split(dataset_dir, "train", waypoints=16, selection="one_per_class")
    validation = load_split(dataset_dir, "validation", waypoints=16, selection="one_per_class")
    assert config["paths"] == {
        "train": {"paths": len(train.targets), "scenes": 8},
        "validation": {"paths": len(validation.targets), "scenes": 3},
    }

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["epochs"] == EPOCHS
    assert [record["epoch"] for record in metrics["history"]] == list(range(1, EPOCHS + 1))
    assert metrics["stored_model"] == metrics["history"][-1]
    assert metrics["lowest_validation_loss"] in metrics["history"]
    assert metrics["history"][-1]["train_loss"] < metrics["history"][0]["train_loss"]
    assert metrics["parameters"] == (39 * 32 + 32) + (32 * 32 + 32) + (32 * 14 * 6 + 14 * 6)
    assert metrics["loading_time_s"] > 0.0
    assert metrics["training_time_s"] > 0.0

    # The stored model is the one of the last epoch, and it plans a path for a scene.
    checkpoint = load_checkpoint(run_dir / "checkpoint.pt", torch.device("cpu"))
    assert checkpoint.epoch == EPOCHS
    assert checkpoint.dataset_version == manifest["content_hash"]
    assert checkpoint.training_config == config["training"]
    x = validation.inputs[0]
    paths = checkpoint.model.sample(x, 4, seed=0)
    assert paths.shape == (1, 16, 6)
    assert np.array_equal(paths[0, 0], x[:6])
    assert np.array_equal(paths[0, -1], x[6:12])
    with torch.no_grad():
        loss = checkpoint.model.loss(
            torch.as_tensor(
                checkpoint.model.normalization.normalize_inputs(validation.inputs),
                dtype=torch.float32,
            ),
            torch.as_tensor(
                checkpoint.model.normalization.normalize_joints(validation.targets[:, 1:-1]),
                dtype=torch.float32,
            ),
        ).item()
    assert loss == pytest.approx(metrics["stored_model"]["validation_loss"], rel=1e-5)


def test_two_runs_of_one_config_give_the_same_model(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    (dataset_dir,) = data_dir.iterdir()
    config_file = training_config(tmp_path, dataset_dir.name)
    states = []
    histories = []
    for name in ("first", "second"):
        done = run_script(
            repo_root,
            "train.py",
            *("--config", str(config_file), "--name", name),
            *("--runs-dir", str(tmp_path / name), "--data-dir", str(data_dir)),
        )
        assert done.returncode == 0, done.stderr
        (run_dir,) = (tmp_path / name).iterdir()
        states.append(load_checkpoint(run_dir / "checkpoint.pt", torch.device("cpu")).model)
        histories.append(json.loads((run_dir / "metrics.json").read_text())["history"])

    for name, values in states[0].state_dict().items():
        assert torch.equal(values, states[1].state_dict()[name])
    assert histories[0] == histories[1]


def test_run_that_cannot_load_its_data_leaves_no_folder(
    repo_root: Path, tmp_path: Path, data_dir: Path
) -> None:
    (dataset_dir,) = data_dir.iterdir()
    runs = ("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(data_dir))

    missing = run_script(
        repo_root,
        "train.py",
        *("--config", str(training_config(tmp_path, "no_such_dataset")), "--name", "missing"),
        *runs,
    )
    assert missing.returncode == 1
    assert "is not a finished dataset" in missing.stderr

    # A path of the dataset has more waypoints than a target of three can keep.
    data = yaml.safe_load(training_config(tmp_path, dataset_dir.name).read_text())["data"]
    too_few = run_script(
        repo_root,
        "train.py",
        *("--name", "too_few"),
        *(
            "--config",
            str(training_config(tmp_path, dataset_dir.name, data=data | {"waypoints": 3})),
        ),
        *runs,
    )
    assert too_few.returncode == 1
    assert "which a target of 3 cannot keep" in too_few.stderr

    assert not (tmp_path / "runs").exists()
