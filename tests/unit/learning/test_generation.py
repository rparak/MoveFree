"""Tests of movefree.learning.generation that plan nothing; the generation itself is in
tests/integration/test_generate_dataset.py."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import yaml

from movefree.config import DatasetConfig, load_config
from movefree.learning import (
    GENERATION_SCRIPT,
    GenerationError,
    generate_dataset,
    new_dataset,
    unfinished_dataset,
)
from movefree.learning.generation import resolve


@pytest.fixture
def dataset(repo_root: Path) -> DatasetConfig:
    return load_config(repo_root / "configs" / "examples" / "dataset.yaml", DatasetConfig)


def test_resolved_configuration_holds_every_named_config_and_the_planner_seeds(
    dataset: DatasetConfig, repo_root: Path
) -> None:
    config = resolve(dataset, repo_root / "configs")

    # The stored script name is what a resumed folder is checked against.
    assert config["script"] == GENERATION_SCRIPT == "generate_dataset.py"
    assert config["robot"]["name"] == "ur5e"
    assert config["collision"]["safety_margin"] == 0.01
    assert config["planner_seeds"] == list(range(dataset.planner_seeds))
    assert config["time_limit_applied"] is False


def test_new_dataset_stores_its_resolved_configuration_and_is_unfinished(
    dataset: DatasetConfig, repo_root: Path, tmp_path: Path
) -> None:
    dataset_dir = new_dataset(dataset, "tiny", tmp_path / "data", repo_root)

    assert dataset_dir.parent == tmp_path / "data"
    assert dataset_dir.name.endswith("_tiny")
    stored = yaml.safe_load((dataset_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored == resolve(dataset, repo_root / "configs")
    assert (dataset_dir / "git_commit.txt").is_file()
    # Not planned yet, so it can be continued by the code that made it.
    assert unfinished_dataset(dataset_dir, repo_root) == dataset_dir


def test_new_dataset_with_an_unusable_config_leaves_no_folder(
    dataset: DatasetConfig, repo_root: Path, tmp_path: Path
) -> None:
    broken = dataclasses.replace(dataset, robot="robots/missing.yaml")

    with pytest.raises(ValueError, match="missing.yaml"):
        new_dataset(broken, "tiny", tmp_path / "data", repo_root)

    assert not (tmp_path / "data").exists()


def test_folder_that_cannot_be_continued_is_refused(
    dataset: DatasetConfig, repo_root: Path, tmp_path: Path
) -> None:
    with pytest.raises(GenerationError, match="config.yaml is missing"):
        unfinished_dataset(tmp_path / "missing", repo_root)

    finished = new_dataset(dataset, "finished", tmp_path / "data", repo_root)
    (finished / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(GenerationError, match="is finished: it has manifest.json"):
        unfinished_dataset(finished, repo_root)

    other = new_dataset(dataset, "other", tmp_path / "data", repo_root)
    config_file = other / "config.yaml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    config_file.write_text(yaml.safe_dump(config | {"script": "train.py"}), encoding="utf-8")
    with pytest.raises(GenerationError, match="is not a dataset of generate_dataset.py"):
        unfinished_dataset(other, repo_root)
    # Nor is it generated.
    with pytest.raises(GenerationError, match="is not a dataset of generate_dataset.py"):
        generate_dataset(other, repo_root, workers=1)

    moved = new_dataset(dataset, "moved", tmp_path / "data", repo_root)
    (moved / "git_commit.txt").write_text(f"{'0' * 40}\nwork tree clean\n", encoding="utf-8")
    for refuse in (
        lambda: unfinished_dataset(moved, repo_root),
        lambda: generate_dataset(moved, repo_root, workers=1),
    ):
        with pytest.raises(GenerationError, match="started from commit 0000000, but the code is"):
            refuse()
    assert not (moved / "queries.jsonl").exists()


def test_generation_needs_a_worker(dataset: DatasetConfig, repo_root: Path, tmp_path: Path) -> None:
    dataset_dir = new_dataset(dataset, "tiny", tmp_path / "data", repo_root)

    with pytest.raises(GenerationError, match="workers must be at least 1"):
        generate_dataset(dataset_dir, repo_root, workers=0)

    # Refused before the query log is opened.
    assert not (dataset_dir / "queries.jsonl").exists()
