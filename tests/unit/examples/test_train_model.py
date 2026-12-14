"""Tests of examples/train_model.py."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from movefree.config import ILHybridPlannerConfig, TrainingConfig, load_config
from movefree.learning import load_trained_run


@pytest.fixture(scope="module")
def example(load_example: Callable[[str], ModuleType]) -> ModuleType:
    return load_example("train_model")


def test_it_stores_a_selected_model_of_the_example_dataset(
    example_run: SimpleNamespace,
) -> None:
    manifest = json.loads((example_run.dataset / "manifest.json").read_text(encoding="utf-8"))
    run = load_trained_run(example_run.training_run)
    assert run.training.model == "cvae"
    assert run.training.data.dataset == example_run.dataset.name
    stored = (example_run.training_run / "dataset_version.txt").read_text(encoding="utf-8")
    assert manifest["content_hash"] in stored
    metrics = json.loads((example_run.training_run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["selected"]["validation"]["requested_samples"] == 8
    # Recorded as the published models are, so planners and the benchmark read it alike.
    config = (example_run.training_run / "config.yaml").read_text(encoding="utf-8")
    assert "script: train.py" in config


def test_the_mse_model_trains_for_the_epochs_asked_for(example_run: SimpleNamespace) -> None:
    run = load_trained_run(example_run.mse_run)
    assert run.training.model == "mse"
    metrics = json.loads((example_run.mse_run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["epochs"] == 10


def test_it_prints_the_selection_and_the_next_commands_with_its_run(
    example_run: SimpleNamespace, repo_root: Path
) -> None:
    output = example_run.training_output
    run = example_run.training_run.resolve()
    assert re.search(r"^Selected model: epoch \d+; in .* validation scenes", output, re.MULTILINE)
    released = load_config(
        repo_root / "configs/planners/il_hybrid.yaml", ILHybridPlannerConfig
    ).training_run
    assert f"python examples/plan_scene.py --training-run {run}\n" in output
    assert (
        f"python examples/benchmark.py --training-run {run} --training-run {released}\n" in output
    )
    assert "scripts/train.py --config configs/training/cvae.yaml" in output


def test_a_missing_dataset_ends_with_a_one_line_error_naming_the_dataset_example(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = example.main(
        ["--data-dir", str(tmp_path / "data"), "--runs-dir", str(tmp_path / "runs")]
    )

    assert code == 1
    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert error.startswith("error: no dataset of examples/make_dataset.py in ")
    assert "run python examples/make_dataset.py first" in error
    assert not (tmp_path / "runs").exists()


def test_an_unfinished_dataset_is_refused(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unfinished = tmp_path / "data" / "2027-01-01_0000_example"
    unfinished.mkdir(parents=True)

    code = example.main(["--dataset", str(unfinished), "--runs-dir", str(tmp_path / "runs")])

    assert code == 1
    assert "is not a finished dataset: manifest.json is missing" in capsys.readouterr().err


def test_epochs_within_the_warm_up_are_refused_before_training(
    example: ModuleType,
    example_run: SimpleNamespace,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = example.main(
        [
            *("--dataset", str(example_run.dataset), "--epochs", "5"),
            *("--runs-dir", str(tmp_path / "runs")),
        ]
    )

    assert code == 1
    assert "--epochs 5 does not fit the config" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_the_newest_finished_dataset_is_the_default(example: ModuleType, tmp_path: Path) -> None:
    for name, finished in (
        ("2027-01-01_0000_example", True),
        ("2027-01-02_0000_example", True),
        ("2027-01-03_0000_example", False),
        ("2027-01-04_0000_other", True),
    ):
        folder = tmp_path / name
        folder.mkdir()
        if finished:
            (folder / "manifest.json").write_text("{}", encoding="utf-8")

    assert example.newest_dataset(tmp_path) == tmp_path / "2027-01-02_0000_example"


@pytest.mark.parametrize("model", ["cvae", "mse"])
def test_the_training_config_takes_the_keys_of_the_published_one(
    repo_root: Path, model: str
) -> None:
    example = load_config(repo_root / f"configs/examples/{model}.yaml", TrainingConfig)
    published = load_config(repo_root / f"configs/training/{model}.yaml", TrainingConfig)
    # The same model and data; smaller and shorter only.
    assert example.model == published.model
    assert example.data.waypoints == published.data.waypoints
    assert example.data.selection == published.data.selection
    assert example.data.encoding == published.data.encoding
    assert example.validation.samples == published.validation.samples
    if model == "cvae":
        assert example.cvae.latent_size == published.cvae.latent_size
        assert example.cvae.beta == published.cvae.beta


def test_a_dataset_outside_the_data_directory_is_read_from_its_own_folder(
    example: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "elsewhere" / "2027-01-01_0000_example"
    dataset.mkdir(parents=True)
    (dataset / "manifest.json").write_text("{}", encoding="utf-8")
    calls: list[dict] = []

    def run_training(training: TrainingConfig, name: str, **folders: Path) -> None:
        calls.append({"dataset": training.data.dataset, "name": name, **folders})
        raise example.ExampleError("stop here")

    monkeypatch.setattr(example, "run_training", run_training)

    code = example.main(
        ["--dataset", str(dataset), "--data-dir", str(tmp_path / "data"), "--runs-dir", "runs"]
    )

    assert code == 1
    ((call),) = calls
    assert call["dataset"] == dataset.name
    assert call["data_dir"] == dataset.parent
    assert call["name"] == "example_cvae"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        ("RunError", "run already exists"),
        ("TrainingError", "the loss is not finite"),
        ("DeviceError", "cuda is not available"),
    ],
)
def test_a_failed_training_ends_in_one_line(
    example: ModuleType,
    example_run: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: str,
    message: str,
) -> None:
    def fail(*arguments: object, **options: object) -> None:
        raise getattr(example, error)(message)

    monkeypatch.setattr(example, "run_training", fail)

    code = example.main(["--dataset", str(example_run.dataset), "--runs-dir", str(tmp_path)])

    assert code == 1
    assert capsys.readouterr().err == f"error: {message}\n"
