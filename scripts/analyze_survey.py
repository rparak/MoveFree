"""Analyzes the scenes of a finished scene survey: distance, box sizes, reachability.

Reads a run of ``scripts/survey_scenes.py``, generates its scenes again from
the configuration stored in the run, and writes a new run folder with:

* the survey metrics per distance bin of the nearest obstacle (solved rate,
  left / right / over / under shares);
* the box of every scene and where it was placed on the direct motion, and the
  distribution of the kept box sizes against the ranges of the scene config.
  When a box touches the start or the goal only its size is drawn again, so
  the kept sizes are not uniform over their ranges; this measures by how much;
* the smallest obstacle clearance of start and goal of every scene;
* for the scenes that no planner seed solved (or for all scenes), whether the
  links moved by the first joints can get from start to goal at all
  (``movefree.collision.reachability``). Where they cannot, no path to the goal
  configuration exists; the analysis then also says whether the same pose is
  connected to the start at joint angles a full turn away. The other unsolved
  scenes only ran into the iteration limit.

The reachability search uses the settings of the robot config that is stored
in the survey run (``reachability``). The scenes that no planner seed solved are also listed in
the metrics, each with its reachability result, its box and its place on the
motion.

Usage (one line):
    python scripts/analyze_survey.py --run runs/<survey run>
        --name analysis_ood --distance-edges 0.0 0.3 0.6 0.9 --reachability unsolved
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import datetime
import logging
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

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
from movefree.collision import CollisionChecker, prefix_reachability
from movefree.config import (
    CollisionConfig,
    Interval,
    ObstacleConfig,
    RobotConfig,
    SceneConfig,
    from_dict,
)
from movefree.planning import PlanStatus
from movefree.robots import RobotModel
from movefree.scenes import SceneGenerator, build_scene_model
from movefree.scenes.encoding import horizontal_distance

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
SURVEY_SCRIPT = "survey_scenes.py"
QUERIES_FILE = "queries.jsonl"
SCENE_FACTS_FILE = "scene_facts.json"
REACHABILITY_CHOICES = ("none", "unsolved", "all")
# The extents of a box, in the order of ``Obstacle.size`` and as the scene config names them.
BOX_EXTENTS = ("thickness", "width", "height")
# What the metrics list for every scene that no planner seed solved.
UNSOLVED_SCENE_FACTS = (
    "scene_seed",
    "prefix_connected",
    "prefix_connected_by_full_turns",
    "obstacle_size",
    "path_fraction",
    "relative_yaw",
    "nearest_obstacle_distance",
)
# One bin needs two edges.
MIN_EDGES = 2
DEFAULT_SIZE_BINS = 5
# The progress is logged about this many times.
PROGRESS_REPORTS = 10

logger = logging.getLogger("analyze_survey")

# State of a worker process, set by the pool initializer.
_analyzer: _SceneAnalyzer | None = None


class AnalysisError(RuntimeError):
    """Raised when a run cannot be analyzed."""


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


def box_size_distribution(
    facts: list[dict[str, Any]], ranges: ObstacleConfig, bin_count: int
) -> dict[str, Any]:
    """Compares the box sizes of the generated scenes with their configured ranges.

    Args:
        facts: The facts of the scenes; ``obstacle_size`` holds thickness,
            width and height of the box [m].
        ranges: The obstacle ranges of the scene config the scenes came from.
        bin_count: Number of equal bins between the smallest and the largest
            configured value of an extent.

    Returns:
        For thickness, width and height: the configured intervals, the mean
        that sizes drawn uniformly from them have (``configured_mean``), the
        mean, median, minimum and maximum of the kept sizes, and their
        histogram (``edges`` [m], ``counts`` and ``fractions``; the last bin
        includes its upper edge). The statistics are ``None`` without scenes.

    Raises:
        AnalysisError: If a size lies outside its configured range.
    """
    distribution = {}
    for index, extent in enumerate(BOX_EXTENTS):
        intervals: tuple[Interval, ...] = getattr(ranges, extent)
        lengths = np.array([interval.length for interval in intervals])
        middles = np.array([(interval.min + interval.max) / 2.0 for interval in intervals])
        # An interval is chosen by its length; intervals of length zero are chosen evenly.
        weights = lengths / lengths.sum() if lengths.sum() > 0.0 else None
        sizes = np.array([scene["obstacle_size"][index] for scene in facts], dtype=float)
        edges = np.linspace(
            min(interval.min for interval in intervals),
            max(interval.max for interval in intervals),
            bin_count + 1,
        )
        counts, _ = np.histogram(sizes, bins=edges)
        if counts.sum() != len(sizes):
            raise AnalysisError(
                f"{len(sizes) - int(counts.sum())} boxes have a {extent} outside the configured "
                f"range [{edges[0]}, {edges[-1]}] m: the scenes do not belong to this scene config"
            )
        distribution[extent] = {
            "configured": [dataclasses.asdict(interval) for interval in intervals],
            "configured_mean": float(np.average(middles, weights=weights)),
            "count": len(sizes),
            "mean": float(sizes.mean()) if len(sizes) else None,
            "median": float(np.median(sizes)) if len(sizes) else None,
            "min": float(sizes.min()) if len(sizes) else None,
            "max": float(sizes.max()) if len(sizes) else None,
            "histogram": {
                "edges": [float(edge) for edge in edges],
                "counts": [int(count) for count in counts],
                "fractions": [float(count) / len(sizes) if len(sizes) else 0.0 for count in counts],
            },
        }
    return distribution


def unsolved_scene_list(unsolved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Condenses the facts of the scenes that no planner seed solved for the metrics.

    Args:
        unsolved: The facts of those scenes.

    Returns:
        For every scene, in the same order: its seed, the reachability result
        (``None`` if it was not tested), the size of its box [m], the fraction
        of the motion and the relative yaw [rad] at which the box was placed,
        and the distance of the box from the base [m].
    """
    return [{name: scene[name] for name in UNSOLVED_SCENE_FACTS} for scene in unsolved]


class _SceneAnalyzer:
    """Generates the scenes of a survey again and measures them."""

    def __init__(self, robot: RobotConfig, scenes: SceneConfig, collision: CollisionConfig) -> None:
        self._robot = robot
        self._collision = collision
        self._generator = SceneGenerator(robot, scenes, collision, REPO_ROOT)

    def analyze(
        self, scene_seed: int, obstacle_count: int, with_reachability: bool
    ) -> dict[str, Any]:
        """Measures one scene: its box, the clearances and, if asked, reachability."""
        scene, rejections, placement = self._generator.generate_with_placement(scene_seed)
        if len(scene.obstacles) != obstacle_count:
            raise AnalysisError(
                f"scene seed {scene_seed} has {len(scene.obstacles)} obstacles now, but had "
                f"{obstacle_count} in the survey: the scene generator has changed"
            )
        model = build_scene_model(self._robot, scene.obstacles, REPO_ROOT)
        robot = RobotModel.from_model(model, self._robot)
        checker = CollisionChecker(model, robot, self._collision)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        box = scene.obstacles[0]
        facts: dict[str, Any] = {
            "scene_seed": scene_seed,
            "nearest_obstacle_distance": horizontal_distance(box, self._generator.base_position),
            "obstacle_position": list(box.position),
            "obstacle_size": list(box.size),
            "obstacle_yaw": box.yaw,
            "path_fraction": placement.path_fraction,
            "center_offset": list(placement.center_offset),
            "relative_yaw": placement.relative_yaw,
            "start_obstacle_clearance": checker.obstacle_clearance(q_start),
            "goal_obstacle_clearance": checker.obstacle_clearance(q_goal),
            "rejections": dataclasses.asdict(rejections),
            "prefix_connected": None,
            "prefix_connected_by_full_turns": None,
        }
        if with_reachability:
            reachability = prefix_reachability(
                model,
                robot,
                q_start,
                q_goal,
                joint_count=self._robot.reachability.joint_count,
                max_cell_size=self._robot.reachability.max_cell_size,
            )
            facts["prefix_connected"] = reachability.connected
            facts["prefix_connected_by_full_turns"] = reachability.connected_by_full_turns
            facts["prefix_slack"] = reachability.slack
            facts["prefix_measured_cells"] = reachability.measured_cells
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
        "--size-bins",
        type=int,
        default=DEFAULT_SIZE_BINS,
        help="number of bins of the box size histograms, between the ends of the configured "
        f"range of each extent (default: {DEFAULT_SIZE_BINS})",
    )
    parser.add_argument(
        "--reachability",
        choices=REACHABILITY_CHOICES,
        required=True,
        help="scenes whose first joints are searched for a way from start to goal",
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
        if args.workers < 1:
            raise AnalysisError("--workers must be at least 1")
        if args.size_bins < 1:
            raise AnalysisError("--size-bins must be at least 1")
        if not (args.run / METRICS_FILE).is_file():
            raise AnalysisError(f"{args.run} is not a finished run: {METRICS_FILE} is missing")
        survey = yaml.safe_load((args.run / CONFIG_FILE).read_text(encoding="utf-8"))
        if not isinstance(survey, dict) or survey.get("script") != SURVEY_SCRIPT:
            raise AnalysisError(f"{args.run} is not a run of {SURVEY_SCRIPT}")
        records = read_queries(args.run / QUERIES_FILE)
        configs = (
            from_dict(RobotConfig, survey["robot"]),
            from_dict(SceneConfig, survey["scenes"]),
            from_dict(CollisionConfig, survey["collision"]),
        )
        # Fails here, before the run folder exists, if a config or the robot model is unusable.
        _SceneAnalyzer(*configs)
        survey_code = stored_git_state(args.run)
        config = {
            "script": Path(__file__).name,
            "survey_run": args.run.name,
            "survey_git_commit": survey_code.commit,
            "survey_work_tree_modified": survey_code.modified,
            "distance_edges": edges,
            "size_bins": args.size_bins,
            "reachability": args.reachability,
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
        initargs=configs,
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
    try:
        box_sizes = box_size_distribution(facts, configs[1].obstacle, args.size_bins)
    except AnalysisError as err:
        # The run keeps the facts of the scenes and stays without metrics: not finished.
        logger.error("error: %s", err)
        return 1
    metrics = {
        "by_distance": distance_breakdown(records, distances, edges),
        "box_sizes": box_sizes,
        "feasibility": table,
        "scenes_solved_by_no_seed": unsolved_scene_list(unsolved),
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
    for extent, sizes in metrics["box_sizes"].items():
        logger.info(
            "%s: mean %s m (uniform: %.3f m), histogram %s",
            extent,
            sizes["mean"],
            sizes["configured_mean"],
            sizes["histogram"]["counts"],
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
