"""Generates a dataset of expert paths with a manifest, in parallel.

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
    python scripts/generate_dataset.py --config configs/datasets/development.yaml
        --name development
    python scripts/generate_dataset.py --resume data/2026-11-30_2230_development
"""

from __future__ import annotations

import argparse
import datetime
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from movefree.bench.runs import (
    CONFIG_FILE,
    GitState,
    RunError,
    create_run,
    git_state,
    stored_git_state,
)
from movefree.bench.survey import QueryLog, pending_queries
from movefree.bench.workers import WorkerError, run_queries
from movefree.config import (
    CollisionConfig,
    DatasetConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.learning.dataset import (
    MANIFEST_FILE,
    QUERIES_FILE,
    DatasetRecord,
    DatasetWorker,
    dataset_worker,
    discard_unfinished_arrays,
    write_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
# The configs that a dataset config names, with their schemas.
SUB_CONFIGS = {
    "robot": RobotConfig,
    "scenes": SceneConfig,
    "collision": CollisionConfig,
    "planner": RRTConnectPlannerConfig,
}

logger = logging.getLogger("generate_dataset")


class GenerationError(RuntimeError):
    """Raised when the generation of a dataset cannot be started, resumed or finished."""


def resolve(dataset: DatasetConfig, configs_dir: Path) -> dict[str, Any]:
    """Loads the configs that a dataset config names and stores all of them as plain data.

    Args:
        dataset: The dataset config.
        configs_dir: Directory that its paths are relative to.

    Returns:
        The resolved configuration of a generation: the dataset config, the
        content of the robot, scene, collision and planner configs, and the
        planner seeds of every scene.

    Raises:
        ConfigError: If a named config cannot be read or does not match its schema.
    """
    return {
        "script": Path(__file__).name,
        "dataset": to_data(dataset),
        **{
            name: to_data(load_config(configs_dir / getattr(dataset, name), schema))
            for name, schema in SUB_CONFIGS.items()
        },
        "planner_seeds": list(range(dataset.planner_seeds)),
        # The searches end at the iteration limit; planner.time_limit is not applied.
        "time_limit_applied": False,
    }


def worker_arguments(config: dict[str, Any]) -> tuple[Any, ...]:
    """Builds the typed configs of a generation from its stored configuration and tries them.

    Args:
        config: The resolved configuration.

    Returns:
        The arguments of ``movefree.learning.dataset.dataset_worker``.

    Raises:
        ConfigError: If the stored configuration does not match the schemas.
        RobotModelError: If the robot model is missing or does not match its config.
            Both are ``ValueError``s.
    """
    dataset = from_dict(DatasetConfig, config["dataset"])
    arguments = (
        *(from_dict(schema, config[name]) for name, schema in SUB_CONFIGS.items()),
        dataset.checked_waypoints,
        dataset.expert_safety_margin,
        REPO_ROOT,
    )
    DatasetWorker(*arguments)
    return arguments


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


def _new_dataset(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    """Creates the folder of a new dataset from the command-line arguments."""
    if args.config is None or args.name is None:
        raise GenerationError("a new dataset needs --config and --name")
    config = resolve(load_config(args.config, DatasetConfig), CONFIGS_DIR)
    # Fails here, before the folder exists, if a config or the robot model is unusable.
    worker_arguments(config)
    now = datetime.datetime.now()
    return create_run(args.data_dir, args.name, now, config, REPO_ROOT), config


def _unfinished_dataset(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    """Reads the configuration of a dataset that is to be resumed and checks that it can be."""
    if args.config is not None or args.name is not None:
        raise GenerationError(
            "--config and --name cannot be combined with --resume: a resumed dataset keeps "
            "its configuration"
        )
    dataset_dir = args.resume
    config_file = dataset_dir / CONFIG_FILE
    if not config_file.is_file():
        raise GenerationError(f"{dataset_dir} is not a dataset folder: {CONFIG_FILE} is missing")
    if (dataset_dir / MANIFEST_FILE).exists():
        raise GenerationError(f"{dataset_dir} is finished: it has {MANIFEST_FILE}")
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("script") != Path(__file__).name:
        raise GenerationError(f"{dataset_dir} is not a dataset of {Path(__file__).name}")
    started_from, now = stored_git_state(dataset_dir), git_state(REPO_ROOT)
    if started_from != now:
        raise GenerationError(
            f"the dataset was started from {_describe(started_from)}, but the code is at "
            f"{_describe(now)}; a dataset must be finished by the code that started it"
        )
    return dataset_dir, config


def _describe(code: GitState) -> str:
    """Names a state of the code in an error message."""
    if not code.modified:
        return f"commit {code.commit[:7]}"
    digest = "unknown" if code.digest is None else code.digest[:7]
    return f"commit {code.commit[:7]} with uncommitted changes ({digest})"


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
        dataset_dir, config = _unfinished_dataset(args) if args.resume else _new_dataset(args)
        arguments = worker_arguments(config)
        dataset = from_dict(DatasetConfig, config["dataset"])
        evaluation_margin = from_dict(CollisionConfig, config["collision"]).safety_margin
        code = stored_git_state(dataset_dir)
        log = QueryLog(dataset_dir / QUERIES_FILE, DatasetRecord)
    # Config, query log and robot model errors are ValueErrors.
    except (GenerationError, KeyError, OSError, RunError, ValueError, yaml.YAMLError) as err:
        logger.error("error: %s", err)
        return 1

    resume_hint = f"continue with: python scripts/{Path(__file__).name} --resume {dataset_dir}"
    scene_seeds = sorted(seed for split in dataset.splits for seed in split.scene_seeds)
    started = time.perf_counter()
    with log:
        try:
            if (dataset_dir / MANIFEST_FILE).exists():
                # Another process finished the dataset between the first look and the lock.
                raise GenerationError(f"{dataset_dir} is finished: it has {MANIFEST_FILE}")
            # Arrays without a manifest are left from a generation that was killed while
            # it wrote them; they are made again from the log.
            for leftover in discard_unfinished_arrays(dataset_dir, dataset.splits):
                logger.info("removed %s, which has no manifest", leftover)
            finished = log.read()
            pending = pending_queries(scene_seeds, config["planner_seeds"], finished)
            total = len(scene_seeds) * len(config["planner_seeds"])
            missing = sum(len(planner_seeds) for _, planner_seeds in pending)
            logger.info(
                "%d of %d queries are finished, planning %d", total - missing, total, missing
            )
            run_queries(pending, log, args.workers, dataset_worker, arguments, logger)
            manifest = write_dataset(
                dataset_dir,
                log.read(),
                dataset.splits,
                dataset.checked_waypoints,
                {
                    "name": dataset_dir.name,
                    "git_commit": code.commit,
                    "work_tree_modified": code.modified,
                    # The margin of the expert, and that of the check of the targets.
                    "expert_safety_margin": evaluation_margin
                    if dataset.expert_safety_margin is None
                    else dataset.expert_safety_margin,
                    "evaluation_safety_margin": evaluation_margin,
                    # Of the invocation that finished the dataset; an earlier, interrupted
                    # one is not counted.
                    "generation": {
                        "wall_time_s": time.perf_counter() - started,
                        "workers": min(args.workers, max(len(pending), 1)),
                        "resumed": bool(finished),
                    },
                    "config": config,
                },
            )
        except (GenerationError, OSError, ValueError, WorkerError) as err:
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
