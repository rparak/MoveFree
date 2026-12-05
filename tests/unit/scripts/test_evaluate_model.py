"""Tests of the parts of scripts/evaluate_model.py that need no trained model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from movefree.learning import AnalysisError


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("evaluate_model")


def test_scenes_of_a_split_are_those_that_its_manifest_records(script: ModuleType) -> None:
    manifest = {"splits": {"development": {"scene_seeds": {"first": 10, "count": 3}}}}

    assert script.split_scene_seeds(manifest, "development").tolist() == [10, 11, 12]
    with pytest.raises(AnalysisError, match="no split 'test'"):
        script.split_scene_seeds(manifest, "test")


def test_scene_without_an_expert_path_counts_as_a_failure(script: ModuleType) -> None:
    rate = script.rate_over_all_scenes(3, 4, 0.95)

    assert (rate["count"], rate["total"], rate["rate"]) == (3, 4, 0.75)
    low, high = rate["interval"]
    assert low < 0.75 < high
    assert np.isfinite([low, high]).all()


def test_missing_training_run_leaves_no_folder(script: ModuleType, tmp_path: Path) -> None:
    code = script.main(
        [
            *("--run", str(tmp_path / "missing"), "--dataset", "missing", "--split", "test"),
            *("--name", "evaluation", "--runs-dir", str(tmp_path / "runs")),
            *("--data-dir", str(tmp_path / "data")),
        ]
    )

    assert code == 1
    assert not (tmp_path / "runs").exists()
