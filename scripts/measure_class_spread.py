"""Measures what the mean of two expert paths of one scene is worth, within and across classes.

No model is trained. Every target of the named splits of a dataset is first
checked like the targets of a training run. Then, for every scene and
every pair of its stored paths, the two targets of K waypoints are averaged
waypoint by waypoint, and the mean path is judged by the judge of the
benchmark with the collision checker of the evaluation, in the scene rebuilt
from its encoding (``movefree.learning.spread``). The run reports, per split
and for all splits together, for the pairs within one homotopy class (per
class) and for the pairs across classes (per pair of classes):

* the share of pairs whose mean path is valid, and the mean over the scenes of
  the share of a scene, in which every scene counts once, each with a Wilson
  interval. The pairs of a scene share its paths, so the cases of an interval
  are scenes, not pairs: for the share over the pairs the number of scenes of
  equal weight that carry the same information;
* for the mean paths that fail, the reasons and the distance to the box, as in
  the analysis of a model (``scripts/analyze_model.py``);
* how far the two paths of a pair are apart: the largest difference of one
  joint angle over the waypoints, and the largest joint-space distance between
  two waypoints of the same number.

Within a class the share of valid means is what a model loses by averaging
although it tells the classes apart; it bounds what the decoder of a CVAE can
reach with this expert. Across classes it is the problem of the MSE baseline.

``metrics.json`` also holds the outcome of every pair.

Usage:
    python scripts/measure_class_spread.py --name class_spread_development
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
import time
from pathlib import Path

from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.config import (
    ClassSpreadConfig,
    CollisionConfig,
    ModelAnalysisConfig,
    RobotConfig,
    load_config,
    to_data,
)
from movefree.learning import (
    TARGET_CHECKS_DIR,
    AnalysisError,
    PairOutcome,
    average_pairs,
    check_targets_once,
    load_split,
    summarize_pairs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
SPREAD_CONFIG = CONFIGS_DIR / "analysis" / "class_spread.yaml"
ALL_SPLITS = "all_splits"

logger = logging.getLogger("measure_class_spread")


def pair_record(split: str, pair: PairOutcome) -> dict:
    """The outcome of one pair as plain data, for the files of a run.

    Args:
        split: Name of the split of the scene.
        pair: The outcome.

    Returns:
        The split, the scene seed, the planner seeds and the classes of the
        two paths, whether their mean is valid, why not, and the two
        distances between the paths [rad].
    """
    return {
        "split": split,
        "scene_seed": pair.scene_seed,
        "planner_seeds": list(pair.planner_seeds),
        "classes": list(pair.classes),
        "valid": pair.valid,
        "reasons": list(pair.diagnosis.reasons),
        "link_through_obstacle": pair.diagnosis.link_through_obstacle,
        "obstacle_clearance_m": pair.diagnosis.obstacle_clearance,
        "largest_joint_difference_rad": pair.largest_joint_difference,
        "largest_waypoint_distance_rad": pair.largest_waypoint_distance,
    }


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, e.g. class_spread")
    parser.add_argument(
        "--config", type=Path, default=SPREAD_CONFIG, help="measurement config (default: shipped)"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Measures the means of the pairs of expert paths of a dataset.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config, ClassSpreadConfig)
        robot = load_config(CONFIGS_DIR / config.robot, RobotConfig)
        collision = load_config(CONFIGS_DIR / config.collision, CollisionConfig)
        analysis = load_config(CONFIGS_DIR / config.analysis, ModelAnalysisConfig)
        dataset_dir = args.data_dir / config.dataset
        splits = {
            name: load_split(dataset_dir, name, waypoints=config.waypoints, selection="all")
            for name in config.splits
        }
        # Every target is valid itself, so a mean that fails is lost by averaging.
        checks = {
            name: check_targets_once(
                split, name, robot, collision, REPO_ROOT, args.data_dir / TARGET_CHECKS_DIR
            )
            for name, split in splits.items()
        }
        version = next(iter(splits.values())).dataset_version
        resolved = {
            "script": Path(__file__).name,
            "class_spread": to_data(config),
            "robot": to_data(robot),
            "collision": to_data(collision),
            "analysis": to_data(analysis),
            "dataset": {"name": config.dataset, "content_hash": version},
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), resolved, REPO_ROOT)
    # Config, robot model and dataset errors are ValueErrors.
    except (OSError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    def summary_of(pairs: list[PairOutcome]) -> dict:
        return summarize_pairs(
            pairs, analysis.confidence_level, analysis.clearance_edges, collision.safety_margin
        )

    started = time.perf_counter()
    outcomes: dict[str, list[PairOutcome]] = {}
    try:
        for name, split in splits.items():
            outcomes[name] = average_pairs(split, robot, collision, REPO_ROOT)
            logger.info("%s: %d pairs", name, len(outcomes[name]))
    except (AnalysisError, ValueError) as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s", err)
        return 1
    everything = [pair for pairs in outcomes.values() for pair in pairs]
    metrics = {
        "confidence_level": analysis.confidence_level,
        "waypoints": config.waypoints,
        "splits": {name: summary_of(pairs) for name, pairs in outcomes.items()},
        ALL_SPLITS: summary_of(everything),
        "time_s": time.perf_counter() - started,
        # Whether the targets were checked in this run or a record of the same check was found.
        "target_checks": {
            name: {"key": check.key, "reused": check.reused} for name, check in checks.items()
        },
        "pairs": [pair_record(name, pair) for name, pairs in outcomes.items() for pair in pairs],
    }
    write_json(run_dir / METRICS_FILE, metrics)
    for name, summary in (*metrics["splits"].items(), (ALL_SPLITS, metrics[ALL_SPLITS])):
        for kind in ("within_class", "across_classes"):
            logger.info("%s, %s: valid %s", name, kind, summary[kind]["all"]["valid"])
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
