"""Tests of the parts of scripts/measure_class_spread.py that need no dataset."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from movefree.learning import PairOutcome, PathDiagnosis


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("measure_class_spread")


def test_outcome_of_a_pair_is_stored_as_plain_data(script: ModuleType) -> None:
    outcome = PairOutcome(
        scene_seed=706,
        planner_seeds=(1, 4),
        classes=("left", "right"),
        valid=False,
        diagnosis=PathDiagnosis(("obstacle",), -0.04, True, 0.25),
        largest_joint_difference=1.5,
        largest_waypoint_distance=2.5,
    )

    record = script.pair_record("validation", outcome)

    assert json.loads(json.dumps(record)) == record
    assert record == {
        "split": "validation",
        "scene_seed": 706,
        "planner_seeds": [1, 4],
        "classes": ["left", "right"],
        "valid": False,
        "reasons": ["obstacle"],
        "link_through_obstacle": True,
        "obstacle_clearance_m": -0.04,
        "largest_joint_difference_rad": 1.5,
        "largest_waypoint_distance_rad": 2.5,
    }


def test_dataset_that_cannot_be_loaded_leaves_no_folder(script: ModuleType, tmp_path: Path) -> None:
    config = tmp_path / "spread.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "robot": "robots/ur5e.yaml",
                "collision": "collision/checker.yaml",
                "analysis": "analysis/model.yaml",
                "dataset": "missing",
                "splits": ["train"],
                "waypoints": 16,
            }
        ),
        encoding="utf-8",
    )

    code = script.main(
        [
            *("--name", "spread", "--config", str(config)),
            *("--runs-dir", str(tmp_path / "runs"), "--data-dir", str(tmp_path / "data")),
        ]
    )

    assert code == 1
    assert not (tmp_path / "runs").exists()
