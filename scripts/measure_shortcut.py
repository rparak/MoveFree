"""Measures what the number of shortcut iterations buys: path length against time.

Shortcut and prune follows the RRT-Connect search in the expert pipeline. Its
number of random shortcuts (``shortcut.max_iterations`` of the planner
config) decides how short a path gets and how long the step takes, and with
it the planning time of the RRT-Connect baseline. This script measures both
for several numbers of iterations on the same raw search paths, so that the
value can be chosen from a stored run.

For every scene and planner seed the scene is generated, a raw path is
searched once, and that path is shortened once per number of iterations.
Everything runs without a time limit and in one process, one query after the
other, so that the times are not disturbed by other queries; other work on
the machine still disturbs them.

The run folder holds the resolved configuration, the git commit, the
environment, ``measurements.json`` with every query and, last,
``metrics.json`` with the table per number of iterations.

Usage:
    python scripts/measure_shortcut.py --name shortcut_iterations --scene-count 200
        --planner-seeds 1 --iterations 0 10 25 50 100 200
"""

from __future__ import annotations

import argparse
import datetime
import functools
import logging
import math
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.collision import CollisionChecker
from movefree.config import (
    CollisionConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    ShortcutConfig,
    load_config,
    to_data,
)
from movefree.planning import path_length, rrt_connect, shortcut_and_prune
from movefree.robots import RobotModel
from movefree.scenes import Scene, SceneGenerationError, SceneGenerator, build_scene_model

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
MEASUREMENTS_FILE = "measurements.json"
# Config files, relative to configs/, unless the command line names others.
DEFAULT_CONFIGS = {
    "robot": (Path("robots") / "ur5e.yaml", RobotConfig),
    "scenes": (Path("scenes") / "train.yaml", SceneConfig),
    "collision": (Path("collision") / "checker.yaml", CollisionConfig),
    "planner": (Path("planners") / "rrt_connect.yaml", RRTConnectPlannerConfig),
}
# The progress is logged about this many times.
PROGRESS_REPORTS = 10
_P95 = 95.0

logger = logging.getLogger("measure_shortcut")


class MeasurementError(RuntimeError):
    """Raised when a measurement cannot be started."""


def measure_counts(
    raw_path: np.ndarray,
    counts: Sequence[int],
    shorten: Callable[[np.ndarray, int], np.ndarray],
    classify: Callable[[np.ndarray], object],
    straight: float,
) -> dict[str, dict[str, Any]]:
    """Shortens one raw path once per number of iterations and measures each result.

    Args:
        raw_path: The raw search path; every number of iterations starts from it.
        counts: The numbers of shortcut iterations.
        shorten: Shortens a path with a number of iterations.
        classify: Gives the homotopy class of a path.
        straight: Length of the straight line from start to goal in joint space [rad].

    Returns:
        For every number of iterations, as a string: the ``length_ratio`` of
        the shortened path to the straight line, the ``time`` of the step [s],
        its number of ``waypoints`` and whether its class differs from that
        of the raw path (``class_changed``).
    """
    raw_class = classify(raw_path)
    measured = {}
    for count in counts:
        started = time.perf_counter()
        path = shorten(raw_path, count)
        elapsed = time.perf_counter() - started
        measured[str(count)] = {
            "length_ratio": path_length(path) / straight,
            "time": elapsed,
            "waypoints": len(path),
            "class_changed": classify(path) != raw_class,
        }
    return measured


def summarize(queries: list[dict[str, Any]], iterations: list[int]) -> dict[str, Any]:
    """Condenses the measured queries into a table per number of shortcut iterations.

    Args:
        queries: One entry per solved query: ``search_time`` [s],
            ``raw_length_ratio`` and, under ``shortened``, for every number
            of iterations (as a string) the ``length_ratio``, the ``time`` [s],
            the number of ``waypoints`` and whether the homotopy class
            differs from that of the raw path (``class_changed``). A length
            ratio is the length of a path in joint space divided by the
            length of the straight line from start to goal.
        iterations: The numbers of iterations, in the order of the table.

    Returns:
        JSON-serializable metrics: the number of ``queries``, the statistics
        of the ``search_time_s`` and of the ``raw_length_ratio``, and under
        ``by_iterations`` one row per number of iterations with the mean,
        median and 95th percentile of the length ratio and of the time, the
        median time as a multiple of the median search time, the median
        number of waypoints and the share of paths whose class changed.
        Statistics are ``None`` without queries.
    """
    search = np.array([query["search_time"] for query in queries])
    rows = []
    for count in iterations:
        measured = [query["shortened"][str(count)] for query in queries]
        times = np.array([entry["time"] for entry in measured])
        rows.append(
            {
                "iterations": count,
                "length_ratio": _statistics(
                    np.array([entry["length_ratio"] for entry in measured])
                ),
                "time_s": _statistics(times),
                "time_over_search_time": float(np.median(times) / np.median(search))
                if queries
                else None,
                "waypoints_median": float(np.median([entry["waypoints"] for entry in measured]))
                if queries
                else None,
                "class_changed_fraction": float(
                    np.mean([entry["class_changed"] for entry in measured])
                )
                if queries
                else None,
            }
        )
    return {
        "queries": len(queries),
        "search_time_s": _statistics(search),
        "raw_length_ratio": _statistics(np.array([query["raw_length_ratio"] for query in queries])),
        "by_iterations": rows,
    }


def _shorten(checker: CollisionChecker, seed: int, raw_path: np.ndarray, count: int) -> np.ndarray:
    """Shortcut and prune with a number of iterations, without a time limit."""
    return shortcut_and_prune(
        checker, raw_path, ShortcutConfig(max_iterations=count), seed=seed, time_budget=math.inf
    )


def _passages(
    model: mujoco.MjModel,
    robot: RobotModel,
    checker: CollisionChecker,
    scene: Scene,
    path: np.ndarray,
) -> tuple[Passage, ...]:
    """Homotopy class of a path in a scene."""
    tool = tool_path(model, robot, checker.path_configurations(path))
    return homotopy_class(tool, scene.obstacles)


def _statistics(values: np.ndarray) -> dict[str, float] | None:
    """Mean, median and 95th percentile of some values; ``None`` without any."""
    if not len(values):
        return None
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, _P95)),
    }


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, e.g. shortcut_iterations")
    for option, (default, _) in DEFAULT_CONFIGS.items():
        parser.add_argument(f"--{option}", type=Path, help=f"config file (default: {default})")
    parser.add_argument("--scene-count", type=int, required=True, help="number of scenes")
    parser.add_argument(
        "--first-scene-seed", type=int, default=0, help="first scene seed (default: 0)"
    )
    parser.add_argument(
        "--planner-seeds", type=int, required=True, help="number of planner seeds per scene"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        nargs="+",
        required=True,
        metavar="N",
        help="numbers of shortcut iterations to measure",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the measurement.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.scene_count < 1 or args.planner_seeds < 1 or args.first_scene_seed < 0:
            raise MeasurementError("counts must be at least 1 and seeds must not be negative")
        if any(count < 0 for count in args.iterations) or len(set(args.iterations)) != len(
            args.iterations
        ):
            raise MeasurementError("--iterations must be different numbers that are not negative")
        configs = {
            option: load_config(getattr(args, option) or CONFIGS_DIR / default, schema)
            for option, (default, schema) in DEFAULT_CONFIGS.items()
        }
        robot_config, collision, planner = (
            configs["robot"],
            configs["collision"],
            configs["planner"],
        )
        generator = SceneGenerator(robot_config, configs["scenes"], collision, REPO_ROOT)
        config = {
            "script": Path(__file__).name,
            "scene_seeds": {"first": args.first_scene_seed, "count": args.scene_count},
            "planner_seeds": list(range(args.planner_seeds)),
            "iterations": args.iterations,
            # The searches end at the iteration limit; planner.time_limit is not applied.
            "time_limit_applied": False,
            **{option: to_data(loaded) for option, loaded in configs.items()},
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config and robot model errors are ValueErrors.
    except (MeasurementError, OSError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    queries, unsolved, seeds_without_scene = [], 0, 0
    report_every = max(1, args.scene_count // PROGRESS_REPORTS)
    for index, scene_seed in enumerate(
        range(args.first_scene_seed, args.first_scene_seed + args.scene_count), start=1
    ):
        try:
            scene = generator.generate(scene_seed)
        except SceneGenerationError as err:
            # A seed without a scene is counted and left out; what is measured is kept.
            logger.warning("warning: %s", err)
            seeds_without_scene += 1
            continue
        model = build_scene_model(robot_config, scene.obstacles, REPO_ROOT)
        robot = RobotModel.from_model(model, robot_config)
        checker = CollisionChecker(model, robot, collision)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        straight = float(np.linalg.norm(q_goal - q_start))

        for planner_seed in range(args.planner_seeds):
            search = rrt_connect(
                checker,
                robot,
                q_start,
                q_goal,
                planner.rrt_connect,
                seed=planner_seed,
                time_budget=math.inf,
            )
            if search.path is None:
                unsolved += 1
                continue
            shortened = measure_counts(
                search.path,
                args.iterations,
                functools.partial(_shorten, checker, planner_seed),
                functools.partial(_passages, model, robot, checker, scene),
                straight,
            )
            queries.append(
                {
                    "scene_seed": scene_seed,
                    "planner_seed": planner_seed,
                    "search_time": search.planning_time,
                    "raw_length_ratio": path_length(search.path) / straight,
                    "shortened": shortened,
                }
            )
        if index % report_every == 0:
            logger.info("%d of %d scenes", index, args.scene_count)

    # The queries first: they are the expensive part.
    write_json(run_dir / MEASUREMENTS_FILE, queries)
    metrics = {
        "seeds_without_scene": seeds_without_scene,
        "unsolved_queries": unsolved,
        **summarize(queries, args.iterations),
    }
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("search time [s]: %s", metrics["search_time_s"])
    for row in metrics["by_iterations"]:
        logger.info(
            "%4d iterations: length ratio %s, time [s] %s, class changed %s",
            row["iterations"],
            row["length_ratio"],
            row["time_s"],
            row["class_changed_fraction"],
        )
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
