"""Tests of examples/make_dataset.py."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from movefree.bench import RunError, WorkerError
from movefree.config import DatasetConfig, EvaluationConfig, load_config

DEFAULT_SCENES = 24
DEFAULT_SEED = 900000


@pytest.fixture(scope="module")
def example(load_example: Callable[[str], ModuleType]) -> ModuleType:
    return load_example("make_dataset")


def test_the_default_dataset_has_its_training_and_validation_scenes(
    example_run: SimpleNamespace,
) -> None:
    manifest = json.loads((example_run.dataset / "manifest.json").read_text(encoding="utf-8"))
    seeds = {name: split["scene_seeds"] for name, split in manifest["splits"].items()}
    # One validation scene for every four training scenes, right after them.
    assert seeds["train"]["count"] == DEFAULT_SCENES
    assert seeds["validation"]["count"] == DEFAULT_SCENES // 4
    config = manifest["config"]["dataset"]
    assert config["splits"] == [
        {"name": "train", "first_scene_seed": DEFAULT_SEED, "scene_count": DEFAULT_SCENES},
        {
            "name": "validation",
            "first_scene_seed": DEFAULT_SEED + DEFAULT_SCENES,
            "scene_count": DEFAULT_SCENES // 4,
        },
    ]
    # Made by the same library functions as the published dataset, so it is recorded alike.
    assert manifest["config"]["script"] == "generate_dataset.py"


def test_it_prints_where_the_dataset_is_and_what_comes_next(example_run: SimpleNamespace) -> None:
    output = example_run.dataset_output
    assert f"Wrote the dataset {example_run.dataset.resolve()}" in output
    assert f"train: {2 * DEFAULT_SCENES} paths of {DEFAULT_SCENES} scenes" in output
    assert "Next: python examples/train_model.py" in output
    assert "scripts/generate_dataset.py --config configs/datasets/final.yaml" in output
    assert "--resume" in output


def test_scenes_and_seed_set_the_splits(
    example: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[DatasetConfig] = []

    def new_dataset(config: DatasetConfig, *arguments: object) -> Path:
        made.append(config)
        return tmp_path / "dataset"

    monkeypatch.setattr(example, "new_dataset", new_dataset)
    monkeypatch.setattr(example, "generate_dataset", lambda *arguments, workers: {"splits": {}})

    assert example.main(["--scenes", "5", "--seed", "910000", "--data-dir", str(tmp_path)]) == 0

    (config,) = made
    # At least two validation scenes, whatever the number of training scenes.
    assert [(split.name, split.scene_seeds) for split in config.splits] == [
        ("train", range(910000, 910005)),
        ("validation", range(910005, 910007)),
    ]
    # The expert of the example config; only the scenes change.
    shipped = load_config(example.EXAMPLE_CONFIG, DatasetConfig)
    assert config.planner == shipped.planner
    assert config.expert_safety_margin == shipped.expert_safety_margin


@pytest.mark.parametrize("arguments", [("--scenes", "0"), ("--seed", "-1"), ("--workers", "0")])
def test_arguments_out_of_range_are_refused(
    example: ModuleType, tmp_path: Path, arguments: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit) as refused:
        example.main([*arguments, "--data-dir", str(tmp_path / "data")])

    assert refused.value.code == 2
    assert not (tmp_path / "data").exists()


def test_the_default_seeds_are_apart_from_every_published_set(repo_root: Path) -> None:
    configs = repo_root / "configs"
    published = [
        split.scene_seeds
        for path in sorted((configs / "datasets").glob("*.yaml"))
        for split in load_config(path, DatasetConfig).splits
    ] + [
        load_config(path, EvaluationConfig).scene_seeds
        for path in sorted((configs / "evaluation").glob("*.yaml"))
    ]
    highest = max(seeds.stop - 1 for seeds in published)
    # Every seed of the example, whatever --scenes, is above every published seed.
    assert highest < DEFAULT_SEED


def test_a_dataset_folder_that_exists_ends_in_one_line(
    example: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def exists(*arguments: object) -> Path:
        raise RunError("run data/2027-01-01_0000_example already exists")

    monkeypatch.setattr(example, "new_dataset", exists)

    assert example.main(["--data-dir", str(tmp_path)]) == 1
    assert capsys.readouterr().err == "error: run data/2027-01-01_0000_example already exists\n"


def test_a_failed_generation_ends_in_one_line_with_how_to_continue(
    example: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(*arguments: object, workers: int) -> None:
        raise WorkerError("a worker process ended")

    monkeypatch.setattr(example, "new_dataset", lambda *arguments: tmp_path / "dataset")
    monkeypatch.setattr(example, "generate_dataset", fail)

    assert example.main(["--data-dir", str(tmp_path)]) == 1
    error = capsys.readouterr().err.splitlines()
    assert error == [
        "error: a worker process ended",
        f"continue with: python scripts/generate_dataset.py --resume {tmp_path / 'dataset'}",
    ]


def test_a_seed_of_the_published_range_is_warned_about(
    example: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(example, "new_dataset", lambda *arguments: tmp_path / "dataset")
    monkeypatch.setattr(example, "generate_dataset", lambda *arguments, workers: {"splits": {}})

    assert example.main(["--seed", "121000", "--data-dir", str(tmp_path)]) == 0
    assert "warning: scene seeds below 900000" in capsys.readouterr().err
