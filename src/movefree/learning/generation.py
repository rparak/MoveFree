"""Generation of a dataset of expert paths, new or resumed, into a dataset folder.

The steps of ``scripts/generate_dataset.py`` as functions, so that a dataset can
be made from code as well (``examples/make_dataset.py``):

1. ``new_dataset`` resolves a dataset config and creates the folder of a new
   dataset, or ``unfinished_dataset`` checks that an unfinished one can be
   continued.
2. ``generate_dataset`` plans every query that the folder's query log does not
   hold yet, in parallel, and writes the arrays of every split and, last,
   ``manifest.json`` (``movefree.learning.dataset.write_dataset``).

Every solved path is stored with its waypoints, its homotopy label, scene seed
and planner seed. The planner runs without a time limit, so a path is a pure
function of its two seeds and the dataset is the same on every machine. Every
query is written to disk as soon as it has finished, so a generation that is
interrupted can be resumed with the queries that are missing, using the
configuration stored in the folder, but only by the code that started it. An
existing dataset is never overwritten.
"""

from __future__ import annotations

import datetime
import logging
import time
from pathlib import Path
from typing import Any

import yaml

from movefree.bench.runs import CONFIG_FILE, GitState, create_run, git_state, stored_git_state
from movefree.bench.survey import QueryLog, pending_queries
from movefree.bench.workers import run_queries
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

GENERATION_SCRIPT = "generate_dataset.py"
"""Name of the script that the configuration of a dataset folder records; a folder
without it is not resumed."""

SUB_CONFIGS = {
    "robot": RobotConfig,
    "scenes": SceneConfig,
    "collision": CollisionConfig,
    "planner": RRTConnectPlannerConfig,
}
"""The configs that a dataset config names, with their schemas."""

logger = logging.getLogger(__name__)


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
        "script": GENERATION_SCRIPT,
        "dataset": to_data(dataset),
        **{
            name: to_data(load_config(configs_dir / getattr(dataset, name), schema))
            for name, schema in SUB_CONFIGS.items()
        },
        "planner_seeds": list(range(dataset.planner_seeds)),
        # The searches end at the iteration limit; planner.time_limit is not applied.
        "time_limit_applied": False,
    }


def worker_arguments(config: dict[str, Any], root: Path) -> tuple[Any, ...]:
    """Builds the typed configs of a generation from its stored configuration and tries them.

    Args:
        config: The resolved configuration.
        root: Repository root that the robot model path is relative to.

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
        root,
    )
    DatasetWorker(*arguments)
    return arguments


def new_dataset(
    dataset: DatasetConfig,
    name: str,
    data_dir: Path,
    root: Path,
    *,
    configs_dir: Path | None = None,
) -> Path:
    """Creates the folder of a new dataset, with its resolved configuration and git state.

    Args:
        dataset: The dataset config.
        name: Name of the dataset; the folder is ``<YYYY-MM-DD_HHMM>_<name>``.
        data_dir: Directory of all datasets.
        root: Repository root: the git state and the robot model are read from it.
        configs_dir: Directory that the paths of the dataset config are relative
            to; defaults to ``root / "configs"``.

    Returns:
        The new dataset folder, without any query yet.

    Raises:
        ConfigError, RobotModelError: If a config or the robot model is unusable
            (``ValueError``s); nothing is written then.
        RunError: If the name is invalid or the folder exists.
    """
    config = resolve(dataset, root / "configs" if configs_dir is None else configs_dir)
    # Fails here, before the folder exists, if a config or the robot model is unusable.
    worker_arguments(config, root)
    return create_run(data_dir, name, datetime.datetime.now(), config, root)


def unfinished_dataset(dataset_dir: Path, root: Path) -> Path:
    """Checks that a dataset folder is unfinished and can be continued by the code at ``root``.

    Args:
        dataset_dir: The dataset folder.
        root: Repository root, whose git state must be the one the generation
            was started from.

    Returns:
        The dataset folder.

    Raises:
        GenerationError: If the folder is not a dataset folder, is finished, or
            was started from other code.
    """
    config_file = dataset_dir / CONFIG_FILE
    if not config_file.is_file():
        raise GenerationError(f"{dataset_dir} is not a dataset folder: {CONFIG_FILE} is missing")
    if (dataset_dir / MANIFEST_FILE).exists():
        raise GenerationError(f"{dataset_dir} is finished: it has {MANIFEST_FILE}")
    _stored_config(dataset_dir)
    _check_code(dataset_dir, root)
    return dataset_dir


def generate_dataset(dataset_dir: Path, root: Path, *, workers: int) -> dict[str, Any]:
    """Plans the missing queries of a dataset folder and writes the finished dataset.

    The folder comes from ``new_dataset`` or ``unfinished_dataset``. Progress is
    logged to the logger of this module.

    Args:
        dataset_dir: The dataset folder.
        root: Repository root that the robot model path is relative to.
        workers: Number of worker processes, at least 1.

    Returns:
        The manifest of the finished dataset (``manifest.json``).

    Raises:
        GenerationError: If ``workers`` is below 1, the folder is not a dataset
            folder of this module, the code at ``root`` is not the code that
            started it, or the dataset was finished by another process.
        QueryLogError: If another process is generating the dataset (a
            ``ValueError``).
        ConfigError, DatasetError, RobotModelError: As ``ValueError``s, if the
            stored configuration, the query log or the robot model is unusable.
        RunError: If the git state of the folder or of ``root`` cannot be read.
        WorkerError: If a worker process fails.
        OSError: If a file cannot be read or written.
        KeyboardInterrupt: If interrupted; every finished query stays in the
            log, and the dataset can be continued with ``unfinished_dataset``.
    """
    if workers < 1:
        raise GenerationError("workers must be at least 1")
    config = _stored_config(dataset_dir)
    _check_code(dataset_dir, root)
    arguments = worker_arguments(config, root)
    dataset = from_dict(DatasetConfig, config["dataset"])
    evaluation_margin = from_dict(CollisionConfig, config["collision"]).safety_margin
    code = stored_git_state(dataset_dir)
    log = QueryLog(dataset_dir / QUERIES_FILE, DatasetRecord)
    scene_seeds = sorted(seed for split in dataset.splits for seed in split.scene_seeds)
    started = time.perf_counter()
    with log:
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
        logger.info("%d of %d queries are finished, planning %d", total - missing, total, missing)
        run_queries(pending, log, workers, dataset_worker, arguments, logger)
        return write_dataset(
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
                    "workers": min(workers, max(len(pending), 1)),
                    "resumed": bool(finished),
                },
                "config": config,
            },
        )


def _stored_config(dataset_dir: Path) -> dict[str, Any]:
    """Reads the resolved configuration stored in a dataset folder of this module."""
    config = yaml.safe_load((dataset_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("script") != GENERATION_SCRIPT:
        raise GenerationError(f"{dataset_dir} is not a dataset of {GENERATION_SCRIPT}")
    return config


def _check_code(dataset_dir: Path, root: Path) -> None:
    """Refuses a dataset folder that was started from other code than that at ``root``."""
    started_from, now = stored_git_state(dataset_dir), git_state(root)
    if started_from != now:
        raise GenerationError(
            f"the dataset was started from {_describe(started_from)}, but the code is at "
            f"{_describe(now)}; a dataset must be finished by the code that started it"
        )


def _describe(code: GitState) -> str:
    """Names a state of the code in an error message."""
    if not code.modified:
        return f"commit {code.commit[:7]}"
    digest = "unknown" if code.digest is None else code.digest[:7]
    return f"commit {code.commit[:7]} with uncommitted changes ({digest})"
