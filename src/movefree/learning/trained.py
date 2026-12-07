"""Reads a finished training run back: its configs, a stored model and what the run recorded.

Every script that looks at a trained model (its analysis, its pictures) starts
from the folder of a run of ``scripts/train.py``. The configs are those that
the run stored, not the files of today, so a model is always looked at with
the robot, the collision checker and the data it was trained with.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, stored_git_state
from movefree.config import CollisionConfig, RobotConfig, TrainingConfig, from_dict
from movefree.learning.checkpoint import Checkpoint, load_checkpoint
from movefree.learning.metrics import RATE_NAMES

TRAINING_SCRIPT = "train.py"
"""Name of the script whose runs are read."""

CHECKPOINTS = {
    "selected": ("checkpoint.pt", "selected"),
    "last": ("checkpoint_last.pt", "last_epoch"),
}
"""The stored models of a training run: the file of each and where the metrics of the run
record its validation."""

_STORED_CONFIGS = ("training", "robot", "collision")


class TrainedRunError(ValueError):
    """Raised when a folder is not a finished training run, or does not fit its checkpoint."""


@dataclass(frozen=True, eq=False)
class TrainedRun:
    """A finished training run with one of its stored models.

    Attributes:
        run_dir: Folder of the run.
        commit: Git commit that the run was made with.
        stored: The training, robot and collision configs as the run stored
            them, as plain data, by the names ``training``, ``robot`` and
            ``collision``.
        training: The training config of the run.
        robot: Its robot config.
        collision: Its collision checker config, that of the evaluation.
        checkpoint_file: Name of the file of the model.
        checkpoint: The model, on the CPU, with where it came from.
        recorded: The validation rates that the run recorded for the model.
    """

    run_dir: Path
    commit: str
    stored: Mapping[str, Any]
    training: TrainingConfig
    robot: RobotConfig
    collision: CollisionConfig
    checkpoint_file: str
    checkpoint: Checkpoint
    recorded: Mapping[str, float]


def recorded_rates(metrics_of_run: Mapping[str, Any], record: str, epoch: int) -> dict[str, float]:
    """Reads the validation rates that a training run recorded for one of its stored models.

    Args:
        metrics_of_run: The ``metrics.json`` of the training run.
        record: Where it records the model: ``selected`` or ``last_epoch``.
        epoch: The epoch that the checkpoint of the model names.

    Returns:
        The three rates of the validation pass of that model.

    Raises:
        TrainedRunError: If the record is of another epoch than the
            checkpoint: the file is not the model that the record describes.
    """
    recorded = metrics_of_run[record]
    if recorded["epoch"] != epoch:
        raise TrainedRunError(
            f"the checkpoint holds the model of epoch {epoch}, the record {record!r} of its "
            f"run is that of epoch {recorded['epoch']}"
        )
    # The record of the selected epoch holds its full validation, that of the last epoch
    # its rates; both name the three rates.
    return {name: recorded["validation"][name] for name in RATE_NAMES}


def load_trained_run(
    run_dir: Path, which: str = "selected", root: Path | None = None
) -> TrainedRun:
    """Reads a finished run of ``scripts/train.py`` with one of its stored models.

    Args:
        run_dir: Folder of the run.
        which: The model: ``selected`` (``checkpoint.pt``) or ``last``, the
            one after the last epoch (``checkpoint_last.pt``).
        root: Directory that the ``mjcf_path`` of the stored robot config is
            relative to, the repository; needed for a model of the
            ``tool_frame`` encoding, whose derivation is built from the robot.

    Returns:
        The configs of the run, the model on the CPU and its recorded rates.

    Raises:
        TrainedRunError: If ``which`` names no stored model, the folder is not
            a finished run of the training script, or the checkpoint is of
            another epoch than the record of the run.
        CheckpointError: If the checkpoint cannot be read.
        RunError: If the run has no readable commit file.
        ConfigError: If a stored config does not match its schema of today.
    """
    run_dir = Path(run_dir)
    if which not in CHECKPOINTS:
        raise TrainedRunError(
            f"a training run stores the models {', '.join(CHECKPOINTS)}, got {which!r}"
        )
    checkpoint_file, record = CHECKPOINTS[which]
    if not (run_dir / METRICS_FILE).is_file():
        raise TrainedRunError(f"{run_dir} is not a finished run: {METRICS_FILE} is missing")
    try:
        stored = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        metrics_of_run = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, ValueError) as err:
        raise TrainedRunError(f"cannot read the run {run_dir}: {err}") from err
    if (
        not isinstance(stored, dict)
        or stored.get("script") != TRAINING_SCRIPT
        or any(key not in stored for key in _STORED_CONFIGS)
        or not isinstance(metrics_of_run, dict)
        or record not in metrics_of_run
    ):
        raise TrainedRunError(f"{run_dir} is not a run of scripts/{TRAINING_SCRIPT}")
    source = str(run_dir)
    training = from_dict(TrainingConfig, stored["training"], source=source)
    robot = from_dict(RobotConfig, stored["robot"], source=source)
    collision = from_dict(CollisionConfig, stored["collision"], source=source)
    checkpoint = load_checkpoint(run_dir / checkpoint_file, torch.device("cpu"), robot, root)
    if checkpoint.model.normalization.hide_obstacles != training.data.hide_obstacles:
        raise TrainedRunError(
            f"{run_dir}: the training config and the model disagree on whether the model "
            f"is shown the obstacles"
        )
    if checkpoint.model.normalization.encoding != training.data.encoding:
        raise TrainedRunError(
            f"{run_dir}: the training config has the encoding {training.data.encoding!r}, "
            f"the model {checkpoint.model.normalization.encoding!r}"
        )
    tool_frame = checkpoint.model.normalization.tool_frame
    if (
        tool_frame is not None
        and tool_frame.min_horizontal_distance != training.data.tool_frame_min_horizontal_distance
    ):
        raise TrainedRunError(
            f"{run_dir}: the training config has the minimum horizontal distance "
            f"{training.data.tool_frame_min_horizontal_distance} m of the tool frame, the model "
            f"{tool_frame.min_horizontal_distance} m"
        )
    try:
        recorded = recorded_rates(metrics_of_run, record, checkpoint.epoch)
    except (KeyError, TypeError) as err:
        raise TrainedRunError(
            f"{run_dir}: the record {record!r} of the run is not that of a model"
        ) from err
    return TrainedRun(
        run_dir=run_dir,
        commit=stored_git_state(run_dir).commit,
        stored={name: stored[name] for name in _STORED_CONFIGS},
        training=training,
        robot=robot,
        collision=collision,
        checkpoint_file=checkpoint_file,
        checkpoint=checkpoint,
        recorded=recorded,
    )
