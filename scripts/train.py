"""Trains a model from a training config and stores it in a run folder.

Reads a training config (``configs/training/*.yaml``), loads the training and
the validation split of its dataset, checks every target with the collision
checker of the evaluation (``movefree.learning.load_training_data``), trains
the model and stores it.

The run folder under ``runs/`` holds the resolved configuration, the git
commit, the environment, ``dataset_version.txt`` (the content hash and the
folder name of the dataset), ``checkpoint.pt`` (the model after the last
epoch, with its normalization) and, last, ``metrics.json`` with the losses of
every epoch. An existing run is never overwritten. The data is loaded and
checked before the folder is made, so a dataset that fails its check leaves
no run behind.

A run on the CPU is deterministic: the initial weights and the order of the
batches come from streams of the seed of the config, and PyTorch is asked for
deterministic algorithms. Two runs of one config on one machine, with the same
number of threads, give the same model; the number of threads is stored with
the run. On ``cuda``, which is untested, PyTorch documents that deterministic
algorithms need the environment variable ``CUBLAS_WORKSPACE_CONFIG``.

The losses are mean squared errors in normalized units. They are not what a
model is judged by: the validation success rate, by which a model is selected,
is measured on its paths with the collision checker.

Usage:
    python scripts/train.py --config configs/training/mse.yaml --name train_mse_development
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.config import CollisionConfig, RobotConfig, TrainingConfig, load_config, to_data
from movefree.learning import (
    DeviceError,
    EpochRecord,
    TrainingError,
    build_mse_model,
    load_training_data,
    save_checkpoint,
    select_device,
    train,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
DATASET_VERSION_FILE = "dataset_version.txt"
CHECKPOINT_FILE = "checkpoint.pt"

logger = logging.getLogger("train")


def summarize_training(
    history: list[EpochRecord], *, parameters: int, loading_time: float, training_time: float
) -> dict:
    """Condenses the epochs of a run into its metrics.

    Args:
        history: The record of every epoch, in their order; at least one.
        parameters: Number of weights of the model.
        loading_time: Wall-clock time to load and check the data [s].
        training_time: Wall-clock time of the training loop [s].

    Returns:
        JSON-serializable metrics: the number of epochs and of weights, the
        losses of the last epoch (the model that is stored), the epoch with
        the lowest validation loss, for information, the two times, and the
        losses of every epoch. Losses are in normalized units.
    """
    last = history[-1]
    lowest = min(history, key=lambda record: record.validation_loss)
    return {
        "epochs": len(history),
        "parameters": parameters,
        "stored_model": dataclasses.asdict(last),
        "lowest_validation_loss": dataclasses.asdict(lowest),
        "loading_time_s": loading_time,
        "training_time_s": training_time,
        "history": [dataclasses.asdict(record) for record in history],
    }


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="training config")
    parser.add_argument("--name", required=True, help="name of the run, e.g. train_mse_development")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Trains the model of a training config.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.use_deterministic_algorithms(True)
    try:
        training = load_config(args.config, TrainingConfig)
        robot = load_config(CONFIGS_DIR / training.robot, RobotConfig)
        collision = load_config(CONFIGS_DIR / training.collision, CollisionConfig)
        device = select_device(training.device)
        started = time.perf_counter()
        data = load_training_data(training.data, args.data_dir, robot, collision, REPO_ROOT, device)
        loading_time = time.perf_counter() - started
        paths = {
            name: {
                "paths": len(split.paths.targets),
                "scenes": len(np.unique(split.paths.scene_seeds)),
            }
            for name, split in (("train", data.train), ("validation", data.validation))
        }
        config = {
            "script": Path(__file__).name,
            "training": to_data(training),
            "robot": to_data(robot),
            "collision": to_data(collision),
            "dataset": {"name": training.data.dataset, "content_hash": data.dataset_version},
            "paths": paths,
            "torch_threads": torch.get_num_threads(),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, robot model and dataset errors are ValueErrors.
    except (OSError, RunError, DeviceError, ValueError) as err:
        logger.error("error: %s", err)
        return 1
    with (run_dir / DATASET_VERSION_FILE).open("x", encoding="utf-8") as file:
        file.write(f"{data.dataset_version}\n{training.data.dataset}\n")
    logger.info("data: %s, loaded and checked in %.1f s", paths, loading_time)

    model = build_mse_model(
        training.network, training.data.waypoints, data.normalization, training.seed, device
    )

    def log_epoch(record: EpochRecord) -> None:
        logger.info(
            "epoch %d: train loss %.5f, validation loss %.5f",
            record.epoch,
            record.train_loss,
            record.validation_loss,
        )

    started = time.perf_counter()
    try:
        history = train(model, data, training.optimization, training.seed, log_epoch)
    except TrainingError as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s", err)
        return 1
    training_time = time.perf_counter() - started
    save_checkpoint(
        run_dir / CHECKPOINT_FILE,
        model,
        epoch=history[-1].epoch,
        dataset_version=data.dataset_version,
        training_config=to_data(training),
    )
    metrics = summarize_training(
        history,
        parameters=sum(values.numel() for values in model.parameters()),
        loading_time=loading_time,
        training_time=training_time,
    )
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("stored model: %s", metrics["stored_model"])
    logger.info("lowest validation loss: %s", metrics["lowest_validation_loss"])
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
