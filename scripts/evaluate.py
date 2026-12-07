"""Benchmarks one method on one set of scenes.

Reads an evaluation config (``configs/evaluation/*.yaml``), generates the
scenes of its scene set, gives the planner of the method one query per scene
through the interface that all methods share, and judges every result apart
from the planner (``movefree.bench.evaluation``): is the path collision-free
for the checker of the evaluation, does it reach the goal within the time
limit, and is the timed trajectory collision-free and within the limits of
the robot. The evaluation builds its own collision model of every scene and
measures clearances and the use of the limits itself.

Timing protocol (docs/PROJECT.md): the queries run one after the other in
this one process, with the time limit of the planner config for each; times
are wall-clock times per query; the first queries of the run are planned and
judged, but left out of the timing statistics. The planning time is the time
to the geometric path, split into the steps of the method; the time of the
post-processing and the time to build the collision model of a scene are
reported apart from it. A path that arrives after the time limit is not a
success. The machine, the library versions and the thread settings of the
environment are stored with the run, and the load average of the machine at
the start and at the end of the run with its metrics; the end includes the
load of the run itself.

A planner that raises an exception fails that query (status ``error``, with
the message in ``queries.jsonl`` and the traceback in the log); the run goes
on. A scene whose construction check fails ends the run: that is an error of
the scene generator, not of a method.

The run folder under ``runs/`` holds the resolved configuration, the git
commit, the environment, one line per finished query in ``queries.jsonl``
and, last, ``metrics.json``. An existing run is never overwritten. A run that
was interrupted has no ``metrics.json`` and is started again under a new
name: its times would not be those of one uninterrupted run.

Comparing methods means comparing their runs on the same config. The verdict
on the success criteria C1 to C5 needs the runs of all three methods and is
added with the learned methods.

Usage:
    python scripts/evaluate.py --config configs/evaluation/development.yaml
        --name evaluation_development_rrt_connect
"""

from __future__ import annotations

import argparse
import datetime
import logging
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from movefree.bench.evaluation import (
    EvaluationRecord,
    Planner,
    run_benchmark,
    summarize_evaluation,
)
from movefree.bench.runs import METRICS_FILE, RunError, create_run, load_average, write_json
from movefree.bench.survey import QueryLog
from movefree.config import (
    METHODS,
    CollisionConfig,
    EvaluationConfig,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    load_config,
    to_data,
)
from movefree.planning import RRTConnectPlanner
from movefree.scenes import Scene, SceneGenerationError, SceneGenerator

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
QUERIES_FILE = "queries.jsonl"
# Environment variables that set how many threads numerical libraries use; their values
# are stored with a run. Planning and collision checks run in one thread whatever they say.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

logger = logging.getLogger("evaluate")


def _rrt_connect(
    robot: RobotConfig,
    collision: CollisionConfig,
    postprocessing: PostProcessingConfig,
    planner_file: Path,
) -> tuple[Planner, float, Any]:
    """Builds the RRT-Connect planner; returns it with its time limit and its config data."""
    config = load_config(planner_file, RRTConnectPlannerConfig)
    planner = RRTConnectPlanner(robot, collision, config, REPO_ROOT, postprocessing)
    return planner, config.time_limit, to_data(config)


# How the planner of every method is built from its config file. Each entry returns
# the planner, the time limit of a query [s] and the planner config as plain data.
BUILDERS: dict[
    str,
    Callable[
        [RobotConfig, CollisionConfig, PostProcessingConfig, Path], tuple[Planner, float, Any]
    ],
] = {"rrt_connect": _rrt_connect}
if set(BUILDERS) != set(METHODS):
    raise RuntimeError("scripts/evaluate.py builds other methods than the evaluation config names")


def scenes_of(generator: SceneGenerator, scene_seeds: range) -> Iterator[tuple[int, Scene | None]]:
    """Generates the scenes of a scene set, one at a time.

    Args:
        generator: The scene generator.
        scene_seeds: The scene seeds of the set.

    Yields:
        Every scene seed with its scene, or with ``None`` if the generator
        finds no valid scene for it.
    """
    for scene_seed in scene_seeds:
        try:
            yield scene_seed, generator.generate(scene_seed)
        except SceneGenerationError:
            yield scene_seed, None


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="evaluation config")
    parser.add_argument(
        "--name", required=True, help="name of the run, e.g. evaluation_development_rrt_connect"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the benchmark.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        # Read first, before this run loads the machine itself.
        load_at_start = load_average()
        logger.info("load average at the start: %s", load_at_start)
        evaluation = load_config(args.config, EvaluationConfig)
        robot_config = load_config(CONFIGS_DIR / evaluation.robot, RobotConfig)
        scenes = load_config(CONFIGS_DIR / evaluation.scenes, SceneConfig)
        collision = load_config(CONFIGS_DIR / evaluation.collision, CollisionConfig)
        postprocessing = load_config(CONFIGS_DIR / evaluation.postprocessing, PostProcessingConfig)
        planner, time_limit, planner_data = BUILDERS[evaluation.method](
            robot_config, collision, postprocessing, CONFIGS_DIR / evaluation.planner
        )
        generator = SceneGenerator(robot_config, scenes, collision, REPO_ROOT)
        config = {
            "script": Path(__file__).name,
            "evaluation": to_data(evaluation),
            "robot": to_data(robot_config),
            "scenes": to_data(scenes),
            "collision": to_data(collision),
            "planner": planner_data,
            "postprocessing": to_data(postprocessing),
            "time_limit": time_limit,
            "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config and robot model errors are ValueErrors.
    except (OSError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    with QueryLog(run_dir / QUERIES_FILE, EvaluationRecord) as log:
        run_benchmark(
            planner,
            scenes_of(generator, evaluation.scene_seeds),
            log,
            evaluation=evaluation,
            robot_config=robot_config,
            collision=collision,
            root=REPO_ROOT,
            time_limit=time_limit,
            logger=logger,
        )
        metrics = summarize_evaluation(log.read())
    load_at_end = load_average()
    metrics["load_average"] = {"start": load_at_start, "end": load_at_end}
    write_json(run_dir / METRICS_FILE, metrics)

    logger.info("queries: %s", metrics["queries"])
    logger.info("planning time [s]: %s", metrics["planning_time_s"])
    logger.info("planning time by step [s]: %s", metrics["step_time_s"])
    logger.info("post-processing time [s]: %s", metrics["postprocessing_time_s"])
    logger.info("trajectories: %s", metrics["trajectories"])
    logger.info("load average at the end: %s", load_at_end)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
