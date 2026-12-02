"""Tests of the pure part of scripts/train.py."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from types import ModuleType

import pytest
import torch

from movefree.learning import EpochRecord


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("train")


def test_metrics_name_the_stored_model_and_the_lowest_validation_loss(script: ModuleType) -> None:
    history = [
        EpochRecord(1, 0.9, 0.8),
        EpochRecord(2, 0.5, 0.3),
        EpochRecord(3, 0.2, 0.4),
    ]

    metrics = script.summarize_training(
        history, parameters=1234, loading_time=2.5, training_time=7.0
    )

    assert metrics["epochs"] == 3
    assert metrics["parameters"] == 1234
    # The stored model is the one after the last epoch, not the one with the lowest loss.
    assert metrics["stored_model"] == {"epoch": 3, "train_loss": 0.2, "validation_loss": 0.4}
    assert metrics["lowest_validation_loss"] == {
        "epoch": 2,
        "train_loss": 0.5,
        "validation_loss": 0.3,
    }
    assert (metrics["loading_time_s"], metrics["training_time_s"]) == (2.5, 7.0)
    assert [record["epoch"] for record in metrics["history"]] == [1, 2, 3]
    assert json.loads(json.dumps(metrics)) == metrics


@pytest.fixture
def deterministic_setting() -> Iterator[None]:
    """Puts the process-wide switch that the script sets back after a test."""
    before = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(before)


@pytest.mark.usefixtures("deterministic_setting")
def test_command_fails_without_a_run_for_a_config_that_is_not_one(
    script: ModuleType, tmp_path_factory: pytest.TempPathFactory
) -> None:
    root = tmp_path_factory.mktemp("train")
    config = root / "training.yaml"
    config.write_text("model: mse\n", encoding="utf-8")
    torch.use_deterministic_algorithms(False)

    code = script.main(
        ["--config", str(config), "--name", "broken", "--runs-dir", str(root / "runs")]
    )

    assert code == 1
    assert not (root / "runs").exists()
    # The script asks PyTorch for deterministic algorithms before anything else.
    assert torch.are_deterministic_algorithms_enabled()
