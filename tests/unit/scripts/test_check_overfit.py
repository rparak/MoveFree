"""Tests of scripts/check_overfit.py: what it judges and what it reports."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from movefree.learning import (
    EpochRecord,
    SceneOutcome,
    TargetCheck,
    TrainingResult,
    ValidationReport,
)


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("check_overfit")


@pytest.fixture
def deterministic_setting() -> Iterator[None]:
    """Puts the process-wide switch that the script sets back after a test."""
    before = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(before)


def report(*solved: bool) -> ValidationReport:
    """A hand-made validation pass with one sample per scene."""
    return ValidationReport(
        requested_samples=8,
        scenes=tuple(
            SceneOutcome(
                scene_seed=seed,
                sample_success=(success,),
                sample_classes=("left",),
                expert_classes=("left",),
                covered_classes=("left",) if success else (),
                length_ratio_same_class=1.0 if success else None,
                length_ratio_shortest=1.0 if success else None,
            )
            for seed, success in enumerate(solved)
        ),
    )


NO_FAILURE = {"paths": 4, "failed": 0}


def result_of(*passes: tuple[int, float, ValidationReport]) -> TrainingResult:
    """A training with a validation pass at some epochs: epoch, training loss and pass."""
    last_epoch = passes[-1][0]
    by_epoch = {epoch: (loss, pass_report) for epoch, loss, pass_report in passes}
    history = [
        EpochRecord(
            epoch=epoch,
            train_loss=by_epoch[epoch][0] if epoch in by_epoch else 0.5,
            validation_loss=0.5,
            validation=by_epoch[epoch][1].rates() if epoch in by_epoch else None,
            train_reconstruction=by_epoch[epoch][0] if epoch in by_epoch else 0.5,
            train_kl=0.0,
            validation_reconstruction=0.5,
            validation_kl=0.0,
            kl_weight=0.0,
        )
        for epoch in range(1, last_epoch + 1)
    ]
    return TrainingResult(
        history,
        selected_epoch=passes[0][0],
        selected_report=passes[0][2],
        last_report=passes[-1][2],
        last_state={"last": torch.ones(1)},
    )


def test_metrics_are_those_of_the_last_epoch_not_of_the_best_pass(script: ModuleType) -> None:
    every, most = report(True, True, True, True), report(True, True, True, False)
    # Every path passes at epoch 2 and 3; at the last epoch, on a spike of the loss, one fails.
    result = result_of((2, 1e-6, every), (3, 1e-7, every), (5, 1e-2, most))

    metrics = script.summarize_check(result, NO_FAILURE, 0.95, training_time=3.0)

    assert metrics["epochs"] == 5
    assert metrics["learned_scenes"]["per_sample_success"]["rate"] == 0.75
    assert metrics["learned_scenes"]["any_of_n_success"]["count"] == 3
    assert metrics["learned_scenes"]["scenes"] == 4
    assert metrics["first_pass_with_every_path"] == 2
    assert [entry["epoch"] for entry in metrics["passes"]] == [2, 3, 5]
    assert metrics["passes"][2] == {"epoch": 5, "train_loss": 1e-2, **most.rates()}
    # The loss of the judged epoch next to the lowest of the run, which can differ.
    assert metrics["train_loss"] == {"first_epoch": 0.5, "last_epoch": 1e-2, "lowest": 1e-7}
    assert metrics["failures"] == NO_FAILURE
    assert metrics["training_time_s"] == 3.0
    assert json.loads(json.dumps(metrics)) == metrics


def test_metrics_say_when_no_pass_had_every_path(script: ModuleType) -> None:
    most = report(True, False)

    metrics = script.summarize_check(result_of((1, 0.1, most), (2, 0.05, most)), {}, 0.95, 1.0)

    assert metrics["first_pass_with_every_path"] is None
    assert metrics["learned_scenes"]["per_sample_success"]["rate"] == 0.5


@pytest.mark.usefixtures("deterministic_setting")
def test_script_judges_the_model_after_the_last_epoch_on_the_learned_scenes(
    script: ModuleType, repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The wiring of the script, without a dataset: the parts that need data are replaced.
    selected, last = report(True, True, True), report(True, False, False)
    seen: dict[str, object] = {}

    class Data:
        dataset_version = "abc123"
        target_checks = {"train": TargetCheck("k1", reused=False)}
        normalization = object()
        validation_expert = object()
        train = SimpleNamespace(
            paths=SimpleNamespace(targets=np.zeros((3, 16, 6)), scene_seeds=np.array([4, 7, 9]))
        )

    class Model:
        loaded: object = None

        def load_state_dict(self, state: object) -> None:
            self.loaded = state

    def memorization_data(*arguments: object, **options: object) -> Data:
        seen["data"] = (arguments, options)
        return Data()

    def validator(*arguments: object) -> str:
        seen["validator"] = arguments
        return "the validator"

    def train(*arguments: object, cvae: object) -> TrainingResult:
        seen["train"] = arguments
        seen["cvae"] = cvae
        return result_of((250, 1e-5, selected), (2000, 1e-9, last))

    def diagnose(validator_used: object, model: Model, pass_report: ValidationReport) -> list:
        seen["diagnosed"] = (validator_used, model.loaded, pass_report)
        return []

    monkeypatch.setattr(script, "load_memorization_data", memorization_data)
    monkeypatch.setattr(script, "Validator", validator)
    monkeypatch.setattr(script, "build_model", lambda *arguments: Model())
    monkeypatch.setattr(script, "train", train)
    monkeypatch.setattr(script, "diagnose_pass", diagnose)

    code = script.main(
        [
            *("--name", "wiring", "--runs-dir", str(tmp_path / "runs")),
            *("--data-dir", str(tmp_path / "data")),
        ]
    )

    assert code == 0
    # 32 scenes of one class, as the shipped config says, with the records of passed
    # target checks in the data directory.
    assert seen["data"][1] == {
        "scenes": 32,
        "expert_classes": 1,
        "cache_dir": tmp_path / "data" / "target_checks",
    }
    # The validator is on the expert paths of the learned scenes, with the checker of
    # the evaluation, N and the seed of the training config.
    expert, robot, collision, root, samples, seed = seen["validator"]
    assert expert is Data.validation_expert
    assert (collision.safety_margin, root, samples, seed) == (0.01, repo_root, 8, 0)
    # 2,000 epochs with a pass every 250, validated by that validator.
    optimization, validation = seen["train"][2:4]
    assert (optimization.epochs, validation.every_epochs, validation.samples) == (2000, 250, 8)
    assert seen["train"][4] == "the validator"
    # The model that is judged is the one after the last epoch, with the pass of that epoch.
    assert seen["diagnosed"][0] == "the validator"
    assert list(seen["diagnosed"][1]) == ["last"]
    assert seen["diagnosed"][2] is last
    (run_dir,) = (tmp_path / "runs").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["learned_scenes"]["per_sample_success"]["rate"] == pytest.approx(1 / 3)
    assert metrics["first_pass_with_every_path"] == 250
    assert metrics["target_checks"] == {"train": {"key": "k1", "reused": False}}
    assert (run_dir / "dataset_version.txt").read_text(encoding="utf-8").split()[0] == "abc123"
