"""Generates a dataset of expert paths with a manifest, in parallel.

The command line of ``movefree.learning.generation``, which does the work.

Reads a dataset config (``configs/datasets/*.yaml``), generates the scenes of
its splits, plans in each of them with several planner seeds, and writes a
new dataset folder under ``data/``: the resolved configuration, the git
commit, the environment, one line per finished query in ``queries.jsonl``,
the arrays of every split in ``<split>.npz`` and, last, ``manifest.json``
with the content hash and the statistics of the dataset
(``movefree.learning.dataset``).

Every solved path is stored with its waypoints, its homotopy label, scene seed
and planner seed; the number of waypoints of a target is chosen when a split
is loaded. The planner runs without a time limit, so a path is a pure function
of its two seeds and the dataset is the same on every machine. The expert can
plan with a larger safety margin than the evaluation uses
(``expert_safety_margin`` of the dataset config).

Every query is written to disk as soon as it has finished. A folder without
``manifest.json`` is not a finished dataset; ``--resume`` continues it with
the queries that are missing, using the configuration stored in the folder.
It refuses to do so if the code is not in the state the generation was
started from. An existing dataset is never overwritten.

Usage:
    python scripts/generate_dataset.py --config configs/datasets/final.yaml --name final
    python scripts/generate_dataset.py --resume data/2026-12-06_0818_final
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml

from movefree.bench.runs import RunError
from movefree.bench.survey import QueryLogError
from movefree.bench.workers import WorkerError
from movefree.config import DatasetConfig, load_config
from movefree.learning.dataset import MANIFEST_FILE
from movefree.learning.generation import (
    GenerationError,
    generate_dataset,
    new_dataset,
    unfinished_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"

logger = logging.getLogger("generate_dataset")


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, help="dataset config of a new dataset")
    parser.add_argument("--name", help="name of a new dataset, e.g. development")
    parser.add_argument(
        "--resume", type=Path, metavar="DATASET_DIR", help="continue this unfinished dataset"
    )
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1, help="number of worker processes"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="directory of all datasets (default: data/)",
    )
    return parser.parse_args(argv)


def _dataset_folder(args: argparse.Namespace) -> Path:
    """The folder of a new dataset, or the unfinished one to resume."""
    if args.resume is not None:
        if args.config is not None or args.name is not None:
            raise GenerationError(
                "--config and --name cannot be combined with --resume: a resumed dataset "
                "keeps its configuration"
            )
        return unfinished_dataset(args.resume, REPO_ROOT)
    if args.config is None or args.name is None:
        raise GenerationError("a new dataset needs --config and --name")
    dataset = load_config(args.config, DatasetConfig)
    return new_dataset(dataset, args.name, args.data_dir, REPO_ROOT, configs_dir=CONFIGS_DIR)


def main(argv: list[str] | None = None) -> int:
    """Generates or resumes a dataset.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure or interruption.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.workers < 1:
            raise GenerationError("--workers must be at least 1")
        dataset_dir = _dataset_folder(args)
    # Config and robot model errors are ValueErrors.
    except (GenerationError, KeyError, OSError, RunError, ValueError, yaml.YAMLError) as err:
        logger.error("error: %s", err)
        return 1

    resume_hint = f"continue with: python scripts/{Path(__file__).name} --resume {dataset_dir}"
    try:
        manifest = generate_dataset(dataset_dir, REPO_ROOT, workers=args.workers)
    except QueryLogError as err:
        # Another process is generating the dataset: there is nothing to continue here.
        logger.error("error: %s", err)
        return 1
    except (
        GenerationError,
        KeyError,
        OSError,
        RunError,
        ValueError,
        WorkerError,
        yaml.YAMLError,
    ) as err:
        logger.error("error: %s", err)
        if not (dataset_dir / MANIFEST_FILE).exists():
            logger.error(resume_hint)
        return 1
    except KeyboardInterrupt:
        logger.error("interrupted; %s", resume_hint)
        return 1

    statistics = manifest["statistics"]
    logger.info("queries: %s", statistics["queries"])
    logger.info(
        "passages: %s",
        {name: share["count"] for name, share in statistics["passages"].items()},
    )
    logger.info("distinct classes per scene: %s", statistics["distinct_classes_per_scene"])
    logger.info("class changed by shortcut and prune: %s", statistics["class_changed_by_shortcut"])
    logger.info("path length over the straight line: %s", statistics["path_length_ratio"])
    logger.info("smallest clearance of the targets [m]: %s", statistics["target_min_clearance_m"])
    logger.info("targets accepted with the evaluation margin: %s", statistics["targets_free"])
    logger.info("paths per split: %s", {n: s["paths"] for n, s in manifest["splits"].items()})
    logger.info("content hash: %s", manifest["content_hash"])
    logger.info("wrote %s", dataset_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
