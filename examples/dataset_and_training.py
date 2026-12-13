"""Generates a small dataset with the expert and trains a CVAE on it.

The two steps run the scripts that made the published model:

1. ``scripts/generate_dataset.py`` plans every scene of the dataset config with
   the expert, RRT-Connect with shortcut and prune, once per planner seed, and
   stores every path under ``data/``.
2. ``scripts/train.py`` trains the model of the training config on that dataset.
   Every few epochs it asks the model for several paths in each validation scene
   and keeps the model with the highest share of scenes where at least one of
   them is collision-free. The run is stored under ``runs/``.

The default configs, ``configs/examples/dataset.yaml`` and
``configs/examples/cvae.yaml``, make a small dataset and a small model, so the
example runs in about a minute; the model shows the steps, not the published
results. The configs of the published model are ``configs/datasets/final.yaml``
and ``configs/training/cvae.yaml``. With the new run, plan with
``python examples/plan_one_query.py --training-run <run>``.

The dataset and the run are named by the minute they start and ``--name``, and
neither is ever overwritten: a second start with the same name within the same
minute stops with an error of the script.

Usage:
    python examples/dataset_and_training.py
    python examples/dataset_and_training.py --name my_model --workers 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from movefree.bench import RunError, new_run_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs" / "examples"
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "runs"
MANIFEST_FILE = "manifest.json"
METRICS_FILE = "metrics.json"


def run_script(script: str, *arguments: str) -> None:
    """Runs a script of ``scripts/``.

    Raises:
        RuntimeError: If the script fails.
    """
    command = [sys.executable, str(REPO_ROOT / "scripts" / script), *arguments]
    if subprocess.run(command, check=False).returncode != 0:
        raise RuntimeError(f"{script} failed: see the error above")


def contents(parent: Path) -> set[Path]:
    """The entries of a folder; empty if it does not exist yet."""
    return set(parent.iterdir()) if parent.is_dir() else set()


def main(argv: list[str] | None = None) -> int:
    """Generates the dataset, trains the model and prints how it was selected."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=CONFIGS_DIR / "dataset.yaml",
        help="dataset config (default: configs/examples/dataset.yaml)",
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=CONFIGS_DIR / "cvae.yaml",
        help="training config (default: configs/examples/cvae.yaml)",
    )
    parser.add_argument("--name", default="example", help="name of the dataset and of the run")
    parser.add_argument("--workers", type=int, default=2, help="processes of the expert")
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    args = parser.parse_args(argv)

    try:
        dataset, run = _generate_and_train(args)
    except (RuntimeError, RunError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    manifest = json.loads((dataset / MANIFEST_FILE).read_text(encoding="utf-8"))
    selected = json.loads((run / METRICS_FILE).read_text(encoding="utf-8"))["selected"]
    validation = selected["validation"]
    print()
    print(f"Dataset: {', '.join(f'{split} {count}' for split, count in _paths(manifest))}")
    print(
        f"Selected model: epoch {selected['epoch']}, at least one of "
        f"{validation['requested_samples']} paths collision-free in "
        f"{validation['any_of_n_success']:.1%} of {validation['scenes']} validation scenes"
    )
    print(f"Plan with it: python examples/plan_one_query.py --training-run {run.resolve()}")
    return 0


def _generate_and_train(args: argparse.Namespace) -> tuple[Path, Path]:
    """Runs the two scripts; returns the folders of the dataset and of the training run."""
    before = contents(args.data_dir)
    run_script(
        "generate_dataset.py",
        *("--config", str(args.dataset_config), "--name", args.name),
        *("--data-dir", str(args.data_dir), "--workers", str(args.workers)),
    )
    dataset = new_run_dir(args.data_dir, before, args.name)
    print(f"stored the dataset {dataset}")

    before = contents(args.runs_dir)
    run_script(
        "train.py",
        *("--config", str(args.training_config), "--name", args.name),
        *("--dataset", dataset.name, "--data-dir", str(args.data_dir)),
        *("--runs-dir", str(args.runs_dir)),
    )
    run = new_run_dir(args.runs_dir, before, args.name)
    print(f"stored the training run {run}")
    return dataset, run


def _paths(manifest: dict) -> list[tuple[str, str]]:
    """The number of stored paths of every split of a dataset manifest."""
    return [
        (name, f"{split['paths']} paths of {split['scene_seeds']['count']} scenes")
        for name, split in manifest["splits"].items()
    ]


if __name__ == "__main__":
    sys.exit(main())
