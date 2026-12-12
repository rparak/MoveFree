"""Tests of the pure part of scripts/train.py."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from movefree.config import CollisionConfig, TrainingConfig, load_config, to_data
from movefree.learning import (
    EpochRecord,
    SceneOutcome,
    TargetCheck,
    TrainingResult,
    ValidationReport,
)


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("train")


def epoch_record(
    epoch: int, train_loss: float, validation_loss: float, rates: dict | None
) -> EpochRecord:
    """An epoch of the baseline: its loss is its reconstruction, and it has no KL term."""
    return EpochRecord(
        epoch=epoch,
        train_loss=train_loss,
        validation_loss=validation_loss,
        validation=rates,
        train_reconstruction=train_loss,
        train_kl=0.0,
        validation_reconstruction=validation_loss,
        validation_kl=0.0,
        kl_weight=0.0,
    )


def report(*solved: bool) -> ValidationReport:
    """A hand-made validation pass with one sample per scene."""
    return ValidationReport(
        requested_samples=8,
        scenes=tuple(
            SceneOutcome(
                scene_seed=seed,
                sample_success=(success,),
                sample_classes=("left",),
                expert_classes=("left", "over"),
                covered_classes=("left",) if success else (),
                length_ratio_same_class=1.25 if success else None,
                length_ratio_shortest=1.5 if success else None,
            )
            for seed, success in enumerate(solved)
        ),
    )


def test_metrics_hold_the_selected_epoch_with_its_validation_and_every_epoch(
    script: ModuleType,
) -> None:
    selected = report(True, False, True, True)
    history = [
        epoch_record(1, 0.9, 0.8, None),
        epoch_record(2, 0.5, 0.3, selected.rates()),
        epoch_record(3, 0.2, 0.4, None),
        epoch_record(4, 0.1, 0.5, report(True, False, False, False).rates()),
    ]
    result = TrainingResult(
        history,
        selected_epoch=2,
        selected_report=selected,
        last_report=report(True, False, False, False),
        last_state={},
    )

    metrics = script.summarize_training(
        result, parameters=1234, loading_time=2.5, training_time=7.0, validation_times=[0.4, 0.6]
    )

    assert metrics["epochs"] == 4
    assert metrics["parameters"] == 1234
    # The selected epoch is the stored model: its record, its full validation, its scenes.
    assert metrics["selected"]["epoch"] == 2
    assert (metrics["selected"]["train_loss"], metrics["selected"]["validation_loss"]) == (0.5, 0.3)
    assert metrics["selected"]["validation"] == selected.summary()
    assert metrics["selected"]["validation"]["any_of_n_success"] == 0.75
    assert metrics["selected"]["scenes"] == selected.scene_records()
    assert len(metrics["selected"]["scenes"]) == 4
    # The last epoch is there for information; it is not the stored model here.
    assert metrics["last_epoch"]["epoch"] == 4
    assert metrics["last_epoch"]["validation"]["any_of_n_success"] == 0.25
    assert metrics["validation_passes"] == {
        "count": 2,
        "total_time_s": 1.0,
        "mean_time_s": 0.5,
    }
    assert (metrics["loading_time_s"], metrics["training_time_s"]) == (2.5, 7.0)
    assert [record["epoch"] for record in metrics["history"]] == [1, 2, 3, 4]
    assert [record["validation"] is not None for record in metrics["history"]] == [
        False,
        True,
        False,
        True,
    ]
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


@pytest.mark.usefixtures("deterministic_setting")
@pytest.mark.parametrize("dataset", [None, "2027-01-01_0000_final"])
def test_script_validates_with_the_checker_and_the_seed_of_its_config_and_stores_the_selected(
    script: ModuleType,
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: str | None,
) -> None:
    # The wiring of the script, without a dataset: what it gives to the validator and
    # what it stores, with the parts that need data replaced.
    # The shipped config, with its passes on every validation scene of the three below.
    shipped = yaml.safe_load(
        (repo_root / "configs" / "training" / "mse.yaml").read_text(encoding="utf-8")
    )
    shipped["validation"]["scenes"] = None
    config_path = tmp_path / "mse.yaml"
    config_path.write_text(yaml.safe_dump(shipped), encoding="utf-8")
    training = load_config(config_path, TrainingConfig)
    collision = load_config(repo_root / "configs" / training.collision, CollisionConfig)
    selected, last = report(True, True, False, False), report(True, False, False, False)
    history = [
        epoch_record(1, 0.9, 0.8, selected.rates()),
        epoch_record(2, 0.5, 0.3, last.rates()),
    ]
    seen: dict[str, object] = {}

    class Data:
        dataset_version = "abc123"
        target_checks = {"train": TargetCheck("k1", reused=True)}
        # A normalization of the base encoding, which has no tool frame.
        normalization = SimpleNamespace(tool_frame=None)
        validation_expert = SimpleNamespace(scene_seeds=np.array([5, 5, 6, 7]))
        train = validation = SimpleNamespace(
            paths=SimpleNamespace(
                targets=np.zeros((4, 16, 6)),
                scene_seeds=np.array([0, 0, 1, 2]),
                planner_seeds=np.array([0, 3, 0, 1]),
            )
        )

    class Model:
        loaded: object = None

        def parameters(self) -> list[torch.Tensor]:
            return [torch.zeros(3, 2)]

        def load_state_dict(self, state: object) -> None:
            self.loaded = state

    def validator(*arguments: object) -> Callable[[object], ValidationReport]:
        seen["validator"] = arguments
        return lambda model: selected

    def train(*arguments: object, cvae: object) -> TrainingResult:
        seen["train"] = arguments
        seen["cvae"] = cvae
        # One validation pass, through what the script gave the loop to validate with.
        assert arguments[4](arguments[0]) is selected
        return TrainingResult(
            history,
            selected_epoch=1,
            selected_report=selected,
            last_report=last,
            last_state={"last": torch.ones(1)},
        )

    def load(*arguments: object, cache_dir: Path) -> Data:
        seen["cache_dir"] = cache_dir
        seen["data"] = arguments[0]
        return Data()

    monkeypatch.setattr(script, "load_training_data", load)
    monkeypatch.setattr(script, "Validator", validator)
    monkeypatch.setattr(script, "build_model", lambda *arguments: Model())
    monkeypatch.setattr(script, "train", train)
    saved: list[dict] = []
    monkeypatch.setattr(
        script,
        "save_checkpoint",
        lambda path, model, **stored: saved.append(stored | {"path": path, "state": model.loaded}),
    )

    code = script.main(
        [
            *("--config", str(config_path)),
            *("--name", "wiring", "--runs-dir", str(tmp_path / "runs")),
            *("--data-dir", str(tmp_path / "data")),
            *(("--dataset", dataset) if dataset else ()),
        ]
    )

    assert code == 0
    # --dataset names the folder that is loaded and stored, in place of that of the config.
    used = training.data.dataset if dataset is None else dataset
    assert seen["data"].dataset == used
    # The records of passed target checks live in the data directory, next to the datasets.
    assert seen["cache_dir"] == tmp_path / "data" / "target_checks"
    # The validator gets the expert paths, the checker config of the evaluation as the
    # training config names it, N and the seed of the run.
    expert, robot, checker, root, samples, seed = seen["validator"]
    assert expert is Data.validation_expert
    assert robot.name == "ur5e"
    assert checker == collision
    assert checker.safety_margin == 0.01
    assert root == repo_root
    assert (samples, seed) == (training.validation.samples, training.seed) == (8, 0)
    assert seen["train"][2:4] == (training.optimization, training.validation)
    assert seen["train"][5] == training.seed
    # The checkpoint holds the selected epoch with the rates of its pass, not the last one.
    (run_dir,) = (tmp_path / "runs").iterdir()
    first, second = saved
    assert first["path"] == run_dir / "checkpoint.pt"
    assert (first["epoch"], first["validation"]) == (1, selected.rates())
    assert first["validation"] != last.rates()
    # The weights of the selected epoch are in the model when it is stored first.
    assert first["state"] is None
    # Then the model after the last epoch, in a file of its own, with its own pass.
    assert second["path"] == run_dir / "checkpoint_last.pt"
    assert (second["epoch"], second["validation"]) == (2, last.rates())
    assert list(second["state"]) == ["last"]
    commit, state = (run_dir / "git_commit.txt").read_text(encoding="utf-8").split("\n")[:2]
    for stored in saved:
        assert (stored["dataset_name"], stored["dataset_version"]) == (used, "abc123")
        assert stored["training_config"] == to_data(script.with_dataset(training, dataset))
        assert (stored["git_commit"], stored["work_tree_modified"]) == (
            commit,
            state != "work tree clean",
        )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["selected"]["epoch"] == 1
    assert metrics["selected"]["validation"]["any_of_n_success"] == 0.5
    assert metrics["parameters"] == 6
    assert metrics["validation_passes"]["count"] == 1
    assert metrics["target_checks"] == {"train": {"key": "k1", "reused": True}}
    assert (run_dir / "dataset_version.txt").read_text(encoding="utf-8").split() == [
        "abc123",
        used,
    ]
    # The run records the paths it trains and validates with, and their planner seeds.
    stored_config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    for name in ("train", "validation"):
        assert stored_config["paths"][name]["paths"] == 4
        assert stored_config["paths"][name]["planner_seeds"] == [0, 1, 3]
    assert stored_config["training"]["data"]["planner_seeds"] == training.data.planner_seeds
    assert stored_config["training"]["data"]["dataset"] == used
    assert stored_config["dataset"]["name"] == used


def test_dataset_option_replaces_only_the_dataset_folder(script: ModuleType) -> None:
    training = load_config(
        Path(__file__).resolve().parents[3] / "configs" / "training" / "final" / "cvae_s0.yaml",
        TrainingConfig,
    )

    renamed = script.with_dataset(training, "2027-01-01_0000_final")

    assert renamed.data.dataset == "2027-01-01_0000_final"
    assert dataclasses.replace(renamed, data=training.data) == training
    assert dataclasses.replace(renamed.data, dataset=training.data.dataset) == training.data
    assert script.with_dataset(training, None) is training
