"""Surveys a scene distribution: solvability and homotopy classes of RRT-Connect paths.

Generates scenes from a scene config, plans in each of them with several
planner seeds, and writes the outcome to a new run folder under ``runs/``:
the resolved configuration, the git commit, the environment, the record of
every query in ``scenes.json`` and, last, ``metrics.json``. A run without
``metrics.json`` did not finish; a survey that fails leaves ``FAILED`` in it.

The searches have no time limit and end at the iteration limit of the planner
config, so the statuses and labels are the same on every machine. The queries
run in parallel, so the planning times are not benchmark timings.

Usage:
    python scripts/survey_scenes.py --name survey_train --scenes configs/scenes/train.yaml
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime
import logging
import multiprocessing
import os
import sys
from pathlib import Path

from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.bench.survey import SceneRecord, SceneSurveyor, records_to_data, summarize
from movefree.config import (
    CollisionConfig,
    ConfigError,
    CountRange,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    load_config,
    to_data,
)
from movefree.robots import RobotModelError

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
SCENES_FILE = "scenes.json"
FAILED_FILE = "FAILED"
# The progress is logged about this many times per survey.
PROGRESS_REPORTS = 10

logger = logging.getLogger("survey_scenes")

# One surveyor per worker process, built by the pool initializer.
_surveyor: SceneSurveyor | None = None
_planner_seeds: tuple[int, ...] = ()


def _start_worker(
    robot: RobotConfig,
    scenes: SceneConfig,
    collision: CollisionConfig,
    planner: RRTConnectPlannerConfig,
    planner_seeds: tuple[int, ...],
) -> None:
    """Builds the surveyor of a worker process."""
    global _surveyor, _planner_seeds
    _surveyor = SceneSurveyor(robot, scenes, collision, planner, REPO_ROOT)
    _planner_seeds = planner_seeds


def _survey(scene_seed: int) -> SceneRecord:
    """Surveys one scene in a worker process."""
    if _surveyor is None:
        raise RuntimeError("the worker was not initialized")
    return _surveyor.survey(scene_seed, _planner_seeds)


def _survey_all(scene_seeds: range, workers: int, worker_arguments: tuple) -> list[SceneRecord]:
    """Surveys all scenes in worker processes and logs the progress.

    A worker that dies ends the survey with an error instead of a wait without end.
    """
    report_every = max(1, len(scene_seeds) // PROGRESS_REPORTS)
    records = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=worker_arguments,
    ) as executor:
        for record in executor.map(_survey, scene_seeds):
            records.append(record)
            if len(records) % report_every == 0:
                logger.info("%d of %d scenes", len(records), len(scene_seeds))
    return records


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, e.g. survey_train")
    parser.add_argument("--robot", type=Path, default=CONFIGS_DIR / "robots" / "ur5e.yaml")
    parser.add_argument("--scenes", type=Path, default=CONFIGS_DIR / "scenes" / "train.yaml")
    parser.add_argument(
        "--collision", type=Path, default=CONFIGS_DIR / "collision" / "checker.yaml"
    )
    parser.add_argument(
        "--planner", type=Path, default=CONFIGS_DIR / "planners" / "rrt_connect.yaml"
    )
    parser.add_argument(
        "--obstacle-count",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="override the obstacle count range of the scene config",
    )
    parser.add_argument("--scene-count", type=int, required=True, help="number of scenes")
    parser.add_argument("--first-scene-seed", type=int, default=0)
    parser.add_argument(
        "--planner-seeds", type=int, required=True, help="number of planner seeds per scene"
    )
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1, help="number of worker processes"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the survey.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if min(args.scene_count, args.planner_seeds, args.workers) < 1 or args.first_scene_seed < 0:
        logger.error("error: counts must be at least 1 and seeds must not be negative")
        return 1

    try:
        robot = load_config(args.robot, RobotConfig)
        scenes = load_config(args.scenes, SceneConfig)
        collision = load_config(args.collision, CollisionConfig)
        planner = load_config(args.planner, RRTConnectPlannerConfig)
        if args.obstacle_count:
            minimum, maximum = args.obstacle_count
            scenes = dataclasses.replace(
                scenes, obstacle_count=CountRange(min=minimum, max=maximum)
            )
        # Fails here, not in the workers, if the robot model is missing.
        SceneSurveyor(robot, scenes, collision, planner, REPO_ROOT)
    except (ConfigError, ValueError, RobotModelError) as err:
        logger.error("error: %s", err)
        return 1

    scene_seeds = range(args.first_scene_seed, args.first_scene_seed + args.scene_count)
    planner_seeds = tuple(range(args.planner_seeds))
    config = {
        "script": Path(__file__).name,
        "scene_seeds": {"first": scene_seeds.start, "count": len(scene_seeds)},
        "planner_seeds": list(planner_seeds),
        # The searches end at the iteration limit; planner.time_limit is not applied.
        "time_limit_applied": False,
        "workers": args.workers,
        "robot": to_data(robot),
        "scenes": to_data(scenes),
        "collision": to_data(collision),
        "planner": to_data(planner),
    }
    try:
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    except RunError as err:
        logger.error("error: %s", err)
        return 1

    logger.info(
        "surveying %d scenes with %d planner seeds each", len(scene_seeds), len(planner_seeds)
    )
    try:
        records = _survey_all(
            scene_seeds, args.workers, (robot, scenes, collision, planner, planner_seeds)
        )
    except BaseException:
        (run_dir / FAILED_FILE).write_text("the survey did not finish\n", encoding="utf-8")
        raise

    write_json(run_dir / SCENES_FILE, records_to_data(records))
    metrics = summarize(records)
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("queries: %s", metrics["queries"])
    logger.info("solvability: %s", metrics["solvability"])
    logger.info("passages: %s", metrics["passages"])
    logger.info("distinct classes per scene: %s", metrics["distinct_classes_per_scene"])
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
