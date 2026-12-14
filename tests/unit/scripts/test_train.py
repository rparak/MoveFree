"""Tests of scripts/train.py, the command line of movefree.learning.run_training."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from movefree.config import TrainingConfig, load_config
from movefree.learning import TrainingError


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("train")


def test_command_fails_without_a_run_for_a_config_that_is_not_one(
    script: ModuleType, tmp_path: Path
) -> None:
    config = tmp_path / "training.yaml"
    config.write_text("model: mse\n", encoding="utf-8")

    code = script.main(
        ["--config", str(config), "--name", "broken", "--runs-dir", str(tmp_path / "runs")]
    )

    assert code == 1
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("dataset", [None, "2027-01-01_0000_final"])
def test_command_trains_the_config_with_the_dataset_option_and_its_folders(
    script: ModuleType,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: str | None,
) -> None:
    config = repo_root / "configs" / "training" / "mse.yaml"
    calls: list[tuple[TrainingConfig, str, dict]] = []
    monkeypatch.setattr(
        script,
        "run_training",
        lambda training, name, **folders: calls.append((training, name, folders)),
    )

    code = script.main(
        [
            *("--config", str(config), "--name", "wiring"),
            *("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(tmp_path / "data")),
            *(("--dataset", dataset) if dataset else ()),
        ]
    )

    assert code == 0
    ((training, name, folders),) = calls
    shipped = load_config(config, TrainingConfig)
    assert training.data.dataset == (shipped.data.dataset if dataset is None else dataset)
    assert training.optimization == shipped.optimization
    assert name == "wiring"
    assert folders == {
        "runs_dir": tmp_path / "runs",
        "data_dir": tmp_path / "data",
        "root": repo_root,
        "configs_dir": repo_root / "configs",
    }


def test_command_reports_a_failed_training_with_exit_code_1(
    script: ModuleType, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*arguments: object, **options: object) -> None:
        raise TrainingError("the loss is not finite")

    monkeypatch.setattr(script, "run_training", fail)

    code = script.main(
        ["--config", str(repo_root / "configs" / "training" / "mse.yaml"), "--name", "broken"]
    )

    assert code == 1
