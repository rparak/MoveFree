"""Trains a model from a training config and stores it in a run folder.

The command line of ``movefree.learning.training_run.run_training``, which does
the work and whose module documents the run: how the model is selected, what the
run folder holds, the record of the target checks, and why a run on the CPU is
deterministic.

Usage:
    python scripts/train.py --config configs/training/mse.yaml --name train_mse
    python scripts/train.py --config configs/training/cvae.yaml --name train_cvae
    python scripts/train.py --config configs/training/final/cvae_s0.yaml --name final_cvae_s0
        --dataset <folder of configs/datasets/final.yaml>
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from movefree.bench.runs import RunError
from movefree.config import TrainingConfig, load_config
from movefree.learning import DeviceError, TrainingError, run_training, with_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"

logger = logging.getLogger("train")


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
    parser.add_argument(
        "--dataset",
        help="folder of the dataset in the data directory, in place of data.dataset of the config",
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
    try:
        training = with_dataset(load_config(args.config, TrainingConfig), args.dataset)
        run_training(
            training,
            args.name,
            runs_dir=args.runs_dir,
            data_dir=args.data_dir,
            root=REPO_ROOT,
            configs_dir=CONFIGS_DIR,
        )
    # Config, robot model and dataset errors are ValueErrors. Every error ends in one line,
    # also one after the run folder was made: such a folder has no metrics.json, an
    # unfinished run.
    except (OSError, RunError, DeviceError, TrainingError, ValueError) as err:
        logger.error("error: %s", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
