"""Trains a small model on a dataset of expert paths, the second step of training.

``--model cvae`` trains the model of MoveFree-IL (CVAE) and MoveFree-IL-Hybrid
(CVAE): a conditional variational autoencoder that samples several different paths
for a scene. ``--model mse`` trains the regression of MoveFree-IL (MSE), which
learns one path per scene: the average of the expert's paths. Every few epochs the
model is asked for 8 paths in each validation scene, and the model with the highest
share of scenes where at least one of them is collision-free is kept.

The example calls the library function that ``scripts/train.py`` calls for the
published models, with the small model of ``configs/examples/<model>.yaml``. By
default it trains on the newest dataset of ``python examples/make_dataset.py``.
At its end it prints how to plan and to benchmark with the new model.

Usage:
    python examples/train_model.py
    python examples/train_model.py --model mse --epochs 100
    python examples/train_model.py --dataset data/<dataset folder>
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

from movefree.bench import RunError
from movefree.config import ILHybridPlannerConfig, TrainingConfig, load_config
from movefree.learning import (
    MANIFEST_FILE,
    DeviceError,
    TrainingError,
    TrainingRun,
    run_training,
    with_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIGS = REPO_ROOT / "configs" / "examples"
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"
# The name under which examples/make_dataset.py writes its datasets.
DATASET_NAME = "example"
FULL_SIZE = """For the full size of the published models (on the published dataset, about 23 min
on an Apple M2 Pro, after a check of every training path of about 2 h on the first run):
    python scripts/train.py --config configs/training/cvae.yaml --name my_cvae \\
        --dataset <dataset folder>
(configs/training/mse.yaml for MoveFree-IL (MSE))"""


class ExampleError(RuntimeError):
    """Raised when the example cannot train; its message is one line for the user."""


def newest_dataset(data_dir: Path) -> Path:
    """The newest finished dataset of examples/make_dataset.py in a data directory.

    Raises:
        ExampleError: If there is none.
    """
    found = sorted(
        path
        for path in (data_dir.glob(f"*_{DATASET_NAME}") if data_dir.is_dir() else ())
        if (path / MANIFEST_FILE).is_file()
    )
    if not found:
        raise ExampleError(
            f"no dataset of examples/make_dataset.py in {data_dir}: "
            "run python examples/make_dataset.py first, or name one with --dataset"
        )
    # The folders start with the minute they were made in, so the last is the newest.
    return found[-1]


def train(args: argparse.Namespace) -> TrainingRun:
    """Trains the model of the example on its dataset.

    Raises:
        ExampleError: If there is no finished dataset or the config does not fit.
    """
    # 1. The dataset: a finished folder, with its manifest.
    dataset = newest_dataset(args.data_dir) if args.dataset is None else args.dataset
    if not (dataset / MANIFEST_FILE).is_file():
        raise ExampleError(f"{dataset} is not a finished dataset: {MANIFEST_FILE} is missing")

    # 2. The training config of the example, on that dataset and with the epochs asked for.
    #    The config checks itself: a CVAE needs more epochs than the warm-up of its KL weight.
    training = with_dataset(
        load_config(EXAMPLE_CONFIGS / f"{args.model}.yaml", TrainingConfig), dataset.name
    )
    if args.epochs is not None:
        try:
            training = dataclasses.replace(
                training,
                optimization=dataclasses.replace(training.optimization, epochs=args.epochs),
            )
        except ValueError as err:
            raise ExampleError(f"--epochs {args.epochs} does not fit the config: {err}") from err

    # 3. The training run: the paths are checked, the model is trained and selected, and
    #    a new run folder <YYYY-MM-DD_HHMM>_example_<model> stores it.
    return run_training(
        training,
        f"example_{args.model}",
        runs_dir=args.runs_dir,
        data_dir=dataset.parent,
        root=REPO_ROOT,
    )


def main(argv: list[str] | None = None) -> int:
    """Trains the model and prints how it was selected and what comes next."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", choices=("cvae", "mse"), default="cvae", help="the CVAE or the MSE baseline"
    )
    parser.add_argument("--epochs", type=int, help="epochs (default: those of the config)")
    parser.add_argument(
        "--dataset",
        type=Path,
        help="folder of the dataset (default: the newest of examples/make_dataset.py)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        run = train(args)
    # Config, robot model and dataset errors are ValueErrors; a RunError if the run exists.
    except (DeviceError, ExampleError, OSError, RunError, TrainingError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    run_dir = run.run_dir.resolve()
    selected = run.metrics["selected"]
    validation = selected["validation"]
    released = load_config(
        REPO_ROOT / "configs" / "planners" / "il_hybrid.yaml", ILHybridPlannerConfig
    ).training_run
    print(f"\nWrote the training run {run_dir}")
    print(
        f"Selected model: epoch {selected['epoch']}; in {validation['any_of_n_success']:.1%} of "
        f"{validation['scenes']} validation scenes at least one of "
        f"{validation['requested_samples']} paths is collision-free"
    )
    print("\nNext, plan with it, and compare it with the released model:")
    print(f"    python examples/plan_scene.py --training-run {run_dir}")
    print(f"    python examples/benchmark.py --training-run {run_dir} --training-run {released}")
    print(f"\n{FULL_SIZE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
