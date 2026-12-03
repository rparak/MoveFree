"""Fixtures of the unit tests of learning and of the scripts on models: a small training run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch

from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    SplitConfig,
    TrainingDataConfig,
    from_dict,
)
from movefree.learning import DatasetWorker, TrainingData, load_training_data, write_dataset

ARM3_WAYPOINTS = 10


@pytest.fixture(scope="session")
def arm3_training_data(
    arm3: RobotConfig,
    arm3_scenes: Callable[[], dict],
    fixtures_root: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> TrainingData:
    """Training data of the test arm on the CPU: 10 training and 2 validation scenes.

    Three planner seeds per scene, all paths, targets of 10 waypoints. The expert
    plans at twice the margin of the evaluation, as for a real dataset. Tests must
    not change it.
    """
    evaluation = CollisionConfig(max_joint_step=0.01, safety_margin=0.01, clearance_cutoff=1.0)
    planner = RRTConnectPlannerConfig(
        time_limit=5.0,
        rrt_connect=RRTConnectConfig(max_extension=0.2, max_iterations=2000),
        shortcut=ShortcutConfig(max_iterations=20),
    )
    worker = DatasetWorker(
        arm3,
        from_dict(SceneConfig, arm3_scenes()),
        evaluation,
        planner,
        ARM3_WAYPOINTS,
        2.0 * evaluation.safety_margin,
        fixtures_root,
    )
    records = [record for seed in range(12) for record in worker.generate(seed, (0, 1, 2))]
    data_dir = tmp_path_factory.mktemp("training_data")
    name = "arm3"
    (data_dir / name).mkdir()
    splits = (SplitConfig("train", 0, 10), SplitConfig("validation", 10, 2))
    write_dataset(data_dir / name, records, splits, ARM3_WAYPOINTS, {"name": name})
    config = TrainingDataConfig(
        dataset=name,
        train_split="train",
        validation_split="validation",
        waypoints=ARM3_WAYPOINTS,
        selection="all",
        train_scene_fraction=1.0,
    )
    data = load_training_data(
        config, data_dir, arm3, evaluation, fixtures_root, torch.device("cpu")
    )
    # Shared by every test of the session: a test that writes into an array fails.
    shared = [
        *(getattr(data.normalization, field.name) for field in fields(data.normalization)),
        *(
            getattr(split.paths, name)
            for split in (data.train, data.validation)
            for name in ("inputs", "targets", "passages", "scene_seeds", "planner_seeds")
        ),
        *(
            getattr(data.validation_expert, name)
            for name in ("inputs", "passages", "scene_seeds", "planner_seeds", "lengths")
        ),
    ]
    for array in shared:
        # A model of joint angles has no statistics of offsets; the flag of the obstacles
        # is not an array.
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return data
