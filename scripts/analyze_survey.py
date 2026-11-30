"""Breaks a finished scene survey down by the distance of the nearest obstacle.

Reads a run of ``scripts/survey_scenes.py``, generates its scenes again from
the configuration stored in the run, and writes a new run folder with:

* the survey metrics per distance bin of the nearest obstacle (solved rate,
  left / right / over shares);
* the smallest obstacle clearance of start and goal of every scene;
* for the scenes that no planner seed solved (or for all scenes), whether the
  links moved by the first joints can get from start to goal at all
  (``movefree.bench.reachability``). Where they cannot, no path to the goal
  configuration exists; the analysis then also says whether the same pose is
  connected to the start at joint angles a full turn away. The other unsolved
  scenes only ran into the iteration limit.

Usage (one line):
    python scripts/analyze_survey.py --run runs/2026-11-30_1526_survey_ood_1_obstacle
        --name analysis_ood_1_obstacle --distance-edges 0.25 0.30 0.35 0.60 0.65 0.70
        --reachability all --prefix-joints 2 --max-cell-size 0.0175
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import json
import logging
import math
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from movefree.bench.reachability import prefix_reachability
from movefree.bench.runs import (
    CONFIG_FILE,
    METRICS_FILE,
    RunError,
    create_run,
    git_state,
    stored_git_state,
    write_json,
)
from movefree.bench.survey import NO_SCENE, QueryRecord, read_queries, summarize
from movefree.collision import CollisionChecker
from movefree.config import CollisionConfig, RobotConfig, SceneConfig, from_dict
from movefree.planning import PlanStatus
from movefree.robots import RobotModel
from movefree.scenes import SceneGenerator, build_scene_model
from movefree.scenes.encoding import horizontal_distance

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
SURVEY_SCRIPT = "survey_scenes.py"
QUERIES_FILE = "queries.jsonl"
# Surveys made before the query log wrote their queries per scene into this file.
LEGACY_QUERIES_FILE = "scenes.json"
SCENE_FACTS_FILE = "scene_facts.json"
REACHABILITY_CHOICES = ("none", "unsolved", "all")
# One bin needs two edges.
MIN_EDGES = 2
# The progress is logged about this many times.
PROGRESS_REPORTS = 10

logger = logging.getLogger("analyze_survey")

# State of a worker process, set by the pool initializer.
_analyzer: _SceneAnalyzer | None = None


class AnalysisError(RuntimeError):
    """Raised when a run cannot be analyzed."""


def load_queries(run_dir: Path) -> list[QueryRecord]:
    """Reads the queries of a finished survey run, in either of its two file formats.

    Args:
        run_dir: Folder of the survey run.

    Returns:
        The records of all queries.

    Raises:
        AnalysisError: If the run has no query file.
        QueryLogError: If the query log is damaged.
    """
    if (run_dir / QUERIES_FILE).is_file():
        return read_queries(run_dir / QUERIES_FILE)
    legacy = run_dir / LEGACY_QUERIES_FILE
    if not legacy.is_file():
        raise AnalysisError(f"{run_dir} has neither {QUERIES_FILE} nor {LEGACY_QUERIES_FILE}")
    records = []
    for scene in json.loads(legacy.read_text(encoding="utf-8")):
        records += [
            QueryRecord(
                scene_seed=scene["scene_seed"],
                planner_seed=query["planner_seed"],
                obstacle_count=scene["obstacle_count"],
                status=query["status"],
                planning_time=query["planning_time"],
                iterations=query["iterations"],
                passages=None if query["passages"] is None else tuple(query["passages"]),
            )
            for query in scene["queries"]
        ]
    return records


def distance_breakdown(
    records: list[QueryRecord], distances: dict[int, float], edges: list[float]
) -> dict[str, Any]:
    """Summarizes the queries of a survey per distance bin of the nearest obstacle.

    Args:
        records: The records of all queries.
        distances: Horizontal distance of the nearest obstacle from the robot
            base for every generated scene seed [m].
        edges: Increasing bin edges [m]. A bin holds the distances from its
            lower edge up to, but not including, its upper edge; the last bin
            includes its upper edge.

    Returns:
        ``bins``: one entry per bin with its edges and the metrics of
        ``summarize`` for the queries of its scenes. ``outside_bins``: the
        same metrics for the scenes whose distance lies outside all bins.
    """
    bins: list[list[QueryRecord]] = [[] for _ in edges[:-1]]
    outside: list[QueryRecord] = []
    for record in records:
        if record.status == NO_SCENE:
            continue
        distance = distances[record.scene_seed]
        if not edges[0] <= distance <= edges[-1]:
            outside.append(record)
            continue
        index = min(int(np.searchsorted(edges, distance, side="right")) - 1, len(bins) - 1)
        bins[index].append(record)
    return {
        "bins": [
            {"min": low, "max": high, **summarize(queries)}
            for low, high, queries in zip(edges[:-1], edges[1:], bins, strict=True)
        ],
        "outside_bins": summarize(outside),
    }


def solved_seeds(records: list[QueryRecord]) -> dict[int, tuple[int, int]]:
    """Counts for every generated scene the planner seeds that solved it, and all its seeds."""
    counts: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    for record in records:
        if record.status != NO_SCENE:
            counts[record.scene_seed][0] += record.status == PlanStatus.SUCCESS.value
            counts[record.scene_seed][1] += 1
    return {seed: (solved, total) for seed, (solved, total) in counts.items()}


class _SceneAnalyzer:
    """Generates the scenes of a survey again and measures them."""

    def __init__(
        self,
        robot: RobotConfig,
        scenes: SceneConfig,
        collision: CollisionConfig,
        joint_count: int | None,
        max_cell_size: float | None,
    ) -> None:
        self._robot = robot
        self._collision = collision
        self._joint_count = joint_count
        self._max_cell_size = max_cell_size
        self._generator = SceneGenerator(robot, scenes, collision, REPO_ROOT)

    def analyze(
        self, scene_seed: int, obstacle_count: int, with_reachability: bool
    ) -> dict[str, Any]:
        """Measures one scene: obstacle distance, clearances and, if asked, reachability."""
        scene = self._generator.generate(scene_seed)
        if len(scene.obstacles) != obstacle_count:
            raise AnalysisError(
                f"scene seed {scene_seed} has {len(scene.obstacles)} obstacles now, but had "
                f"{obstacle_count} in the survey: the scene generator has changed"
            )
        model = build_scene_model(self._robot, scene.obstacles, REPO_ROOT)
        robot = RobotModel.from_model(model, self._robot)
        checker = CollisionChecker(model, robot, self._collision)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        facts: dict[str, Any] = {
            "scene_seed": scene_seed,
            "nearest_obstacle_distance": horizontal_distance(
                scene.obstacles[0], self._generator.base_position
            ),
            "start_obstacle_clearance": checker.obstacle_clearance(q_start),
            "goal_obstacle_clearance": checker.obstacle_clearance(q_goal),
            "prefix_connected": None,
            "prefix_connected_by_full_turns": None,
        }
        if with_reachability:
            reachability = prefix_reachability(
                model,
                robot,
                q_start,
                q_goal,
                joint_count=self._joint_count,
                max_cell_size=self._max_cell_size,
            )
            facts["prefix_connected"] = reachability.connected
            facts["prefix_connected_by_full_turns"] = reachability.connected_by_full_turns
            facts["prefix_slack"] = reachability.slack
            facts["prefix_blocked_cells"] = reachability.blocked_cells
            facts["prefix_cells"] = reachability.cells
        return facts


def _start_worker(*arguments: Any) -> None:  # noqa: ANN401
    """Builds the analyzer of a worker process."""
    global _analyzer
    _analyzer = _SceneAnalyzer(*arguments)


def _analyze(scene_seed: int, obstacle_count: int, with_reachability: bool) -> dict[str, Any]:
    """Analyzes one scene in a worker process."""
    if _analyzer is None:
        raise RuntimeError("the worker was not initialized")
    return _analyzer.analyze(scene_seed, obstacle_count, with_reachability)


def feasibility(
    facts: list[dict[str, Any]], solved: dict[int, tuple[int, int]]
) -> dict[str, dict[str, int]]:
    """Counts the scenes by how many seeds solved them and by the reachability result.

    Returns:
        For the scenes solved by ``every_seed``, ``some_seed`` and ``no_seed``:
        how many are ``not_connected`` (no path to the goal configuration
        exists), ``connected`` (nothing is proven) and ``not_tested``. Of the
        ``not_connected`` ones, ``not_connected_but_by_full_turns`` counts
        those whose goal pose is connected to the start at joint angles a full
        turn away.
    """
    table = {
        group: {
            "not_connected": 0,
            "not_connected_but_by_full_turns": 0,
            "connected": 0,
            "not_tested": 0,
        }
        for group in ("every_seed", "some_seed", "no_seed")
    }
    for scene in facts:
        count, total = solved[scene["scene_seed"]]
        group = "every_seed" if count == total else "some_seed" if count else "no_seed"
        connected = scene["prefix_connected"]
        if connected is None:
            table[group]["not_tested"] += 1
        elif connected:
            table[group]["connected"] += 1
        else:
            table[group]["not_connected"] += 1
            table[group]["not_connected_but_by_full_turns"] += scene[
                "prefix_connected_by_full_turns"
            ]
    return table


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="folder of the survey run")
    parser.add_argument("--name", required=True, help="name of the analysis run")
    parser.add_argument(
        "--distance-edges",
        type=float,
        nargs="+",
        required=True,
        metavar="EDGE",
        help="increasing edges of the distance bins of the nearest obstacle [m]",
    )
    parser.add_argument(
        "--reachability",
        choices=REACHABILITY_CHOICES,
        required=True,
        help="scenes whose first joints are searched for a way from start to goal",
    )
    parser.add_argument(
        "--prefix-joints", type=int, help="number of joints of the reachability search"
    )
    parser.add_argument(
        "--max-cell-size", type=float, help="largest grid cell of the reachability search [rad]"
    )
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1, help="number of worker processes"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the analysis.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        edges = args.distance_edges
        increasing = all(low < high for low, high in zip(edges[:-1], edges[1:], strict=True))
        if len(edges) < MIN_EDGES or not increasing:
            raise AnalysisError("--distance-edges needs at least two increasing values")
        with_search = args.reachability != "none"
        if with_search and (args.prefix_joints is None or args.max_cell_size is None):
            raise AnalysisError("a reachability search needs --prefix-joints and --max-cell-size")
        if not with_search and (args.prefix_joints is not None or args.max_cell_size is not None):
            raise AnalysisError("--prefix-joints and --max-cell-size need a reachability search")
        if args.workers < 1:
            raise AnalysisError("--workers must be at least 1")
        if not (args.run / METRICS_FILE).is_file():
            raise AnalysisError(f"{args.run} is not a finished run: {METRICS_FILE} is missing")
        survey = yaml.safe_load((args.run / CONFIG_FILE).read_text(encoding="utf-8"))
        if not isinstance(survey, dict) or survey.get("script") != SURVEY_SCRIPT:
            raise AnalysisError(f"{args.run} is not a run of {SURVEY_SCRIPT}")
        records = load_queries(args.run)
        configs = (
            from_dict(RobotConfig, survey["robot"]),
            from_dict(SceneConfig, survey["scenes"]),
            from_dict(CollisionConfig, survey["collision"]),
        )
        if with_search:
            if not 1 <= args.prefix_joints <= len(configs[0].joints):
                raise AnalysisError(
                    f"--prefix-joints must lie within 1 and {len(configs[0].joints)}"
                )
            if not (math.isfinite(args.max_cell_size) and args.max_cell_size > 0.0):
                raise AnalysisError("--max-cell-size must be positive and finite")
        worker_arguments = (*configs, args.prefix_joints, args.max_cell_size)
        # Fails here, before the run folder exists, if a config or the robot model is unusable.
        _SceneAnalyzer(*worker_arguments)
        survey_code = stored_git_state(args.run)
        config = {
            "script": Path(__file__).name,
            "survey_run": args.run.name,
            "survey_git_commit": survey_code.commit,
            "survey_work_tree_modified": survey_code.modified,
            "distance_edges": edges,
            "reachability": args.reachability,
            "prefix_joints": args.prefix_joints,
            "max_cell_size": args.max_cell_size,
            "survey": survey,
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, query log and robot model errors are ValueErrors.
    except (AnalysisError, KeyError, OSError, RunError, ValueError, yaml.YAMLError) as err:
        logger.error("error: %s", err)
        return 1

    if survey_code != git_state(REPO_ROOT):
        logger.warning(
            "warning: the survey was made with other code (commit %s); its scenes are "
            "generated again by the code of today",
            survey_code.commit[:7],
        )
    solved = solved_seeds(records)
    obstacle_counts = {record.scene_seed: record.obstacle_count for record in records}
    tasks = [
        (
            seed,
            obstacle_counts[seed],
            args.reachability == "all" or (args.reachability == "unsolved" and count == 0),
        )
        for seed, (count, _) in sorted(solved.items())
    ]
    logger.info(
        "analyzing %d scenes, %d of them with the reachability search",
        len(tasks),
        sum(with_reachability for _, _, with_reachability in tasks),
    )
    facts = []
    report_every = max(1, len(tasks) // PROGRESS_REPORTS)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=worker_arguments,
    ) as executor:
        for scene in executor.map(_analyze, *zip(*tasks, strict=True)):
            facts.append(scene)
            if len(facts) % report_every == 0:
                logger.info("%d of %d scenes", len(facts), len(tasks))
    # The facts of the scenes first: they are the expensive part.
    write_json(run_dir / SCENE_FACTS_FILE, facts)

    distances = {scene["scene_seed"]: scene["nearest_obstacle_distance"] for scene in facts}
    unsolved = [scene for scene in facts if solved[scene["scene_seed"]][0] == 0]
    table = feasibility(facts, solved)
    metrics = {
        "by_distance": distance_breakdown(records, distances, edges),
        "feasibility": table,
        "smallest_start_goal_obstacle_clearance": {
            "all_scenes": _smallest_clearance(facts),
            "scenes_solved_by_no_seed": _smallest_clearance(unsolved),
        },
    }
    write_json(run_dir / METRICS_FILE, metrics)
    for entry in metrics["by_distance"]["bins"]:
        logger.info(
            "%.2f-%.2f m: %d scenes, solvability %s, nearest obstacle %s",
            entry["min"],
            entry["max"],
            entry["scenes"]["seeds"],
            entry["solvability"],
            {
                label: share["count"]
                for label, share in entry["passages"]["nearest_obstacle"].items()
            },
        )
    logger.info(
        "outside the bins: %d scenes", metrics["by_distance"]["outside_bins"]["scenes"]["seeds"]
    )
    logger.info("feasibility: %s", table)
    logger.info("clearance: %s", metrics["smallest_start_goal_obstacle_clearance"])
    logger.info("wrote %s", run_dir)
    contradictions = table["every_seed"]["not_connected"] + table["some_seed"]["not_connected"]
    if contradictions:
        # A scene with a path cannot be unreachable: the search or the survey is wrong.
        logger.error(
            "error: %d scenes are solved by a planner seed and yet not connected", contradictions
        )
        return 1
    return 0


def _smallest_clearance(facts: list[dict[str, Any]]) -> float | None:
    """Smallest obstacle clearance of a start or goal among the given scenes [m]."""
    clearances = [
        min(scene["start_obstacle_clearance"], scene["goal_obstacle_clearance"]) for scene in facts
    ]
    return min(clearances, default=None)


if __name__ == "__main__":
    sys.exit(main())
