"""Tests of examples/dataset_and_training.py with its default configs."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from movefree.config import DatasetConfig, TrainingConfig, load_config


def test_it_stores_a_dataset_and_a_selected_model(
    example_run: SimpleNamespace, repo_root: Path
) -> None:
    manifest = json.loads((example_run.dataset / "manifest.json").read_text(encoding="utf-8"))
    config = load_config(repo_root / "configs/examples/dataset.yaml", DatasetConfig)
    assert {name: split["scene_seeds"]["count"] for name, split in manifest["splits"].items()} == {
        split.name: split.scene_count for split in config.splits
    }
    assert (example_run.training_run / "checkpoint.pt").is_file()
    stored = (example_run.training_run / "dataset_version.txt").read_text(encoding="utf-8")
    assert manifest["content_hash"] in stored
    selected = json.loads((example_run.training_run / "metrics.json").read_text(encoding="utf-8"))[
        "selected"
    ]
    assert selected["validation"]["requested_samples"] == 8


def test_it_prints_the_selection_and_how_to_plan_with_the_model(
    example_run: SimpleNamespace,
) -> None:
    lines = example_run.output.splitlines()
    assert any(line.startswith("Dataset: train ") for line in lines)
    assert any(line.startswith("Selected model: epoch ") for line in lines)
    assert f"--training-run {example_run.training_run.resolve()}" in example_run.output


def test_the_training_config_takes_the_keys_of_the_published_one(repo_root: Path) -> None:
    example = load_config(repo_root / "configs/examples/cvae.yaml", TrainingConfig)
    published = load_config(repo_root / "configs/training/cvae.yaml", TrainingConfig)
    # The same model and data; smaller and shorter only.
    assert example.model == published.model
    assert example.data.waypoints == published.data.waypoints
    assert example.data.selection == published.data.selection
    assert example.data.encoding == published.data.encoding
    assert example.cvae.latent_size == published.cvae.latent_size
    assert example.cvae.beta == published.cvae.beta
    assert example.validation.samples == published.validation.samples


def test_the_dataset_seeds_are_apart_from_the_published_sets(repo_root: Path) -> None:
    example = load_config(repo_root / "configs/examples/dataset.yaml", DatasetConfig)
    published = load_config(repo_root / "configs/datasets/final.yaml", DatasetConfig)
    assert example.scenes == published.scenes
    used = {
        seed
        for split in published.splits
        for seed in range(split.first_scene_seed, split.first_scene_seed + split.scene_count)
    }
    for split in example.splits:
        seeds = range(split.first_scene_seed, split.first_scene_seed + split.scene_count)
        assert used.isdisjoint(seeds)


def test_a_failing_script_stops_the_example(
    load_example: Callable[[str], ModuleType],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    example = load_example("dataset_and_training")
    missing = tmp_path / "missing.yaml"

    code = example.main(
        [
            *("--dataset-config", str(missing)),
            *("--data-dir", str(tmp_path / "data"), "--runs-dir", str(tmp_path / "runs")),
        ]
    )

    assert code == 1
    assert "generate_dataset.py failed: see the error above" in capsys.readouterr().err
