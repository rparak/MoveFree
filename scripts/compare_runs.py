"""Checks that evaluation runs repeat stored ones: the same verdicts and paths, bit for bit.

The reproduction check of C5 (b) across commits: each pair is a stored run of
``scripts/evaluate.py`` and a repeat of it, made later from another commit with
the same config. For every query of a pair:

* the verdicts of the judge must be the same (``movefree.bench.report.VERDICT_FIELDS``);
* the returned path and the timed trajectory must be the same, bit for bit:
  the same dtype, shape and bytes of every stored array, and the same time
  scale (``movefree.bench.report.same_stored_bits``). A query that the clock
  cut in either run is exempt from this, since where the clock cuts a search
  depends on the speed of the machine; the exempt queries are listed.

It is the check of the final report (``movefree.bench.report.reproduction``)
with the comparison of paths by their bits instead of by their values.

The two runs must have measured the same thing: their resolved configs must be
equal, except for the load threshold of the machine (``max_load``). The median
planning time and the load of the machine of both runs are reported for
information; they are not part of the check.

The check writes a new run folder under ``runs/`` with the pairs, the commits
of both runs of each pair and, in ``metrics.json``, the result of every pair.
It exits with 0 if every pair passed and with 1 otherwise.

Usage:
    python scripts/compare_runs.py --name reproduction_check
        --pair runs/<stored run> runs/<repeat>
        [--pair runs/<stored run> runs/<repeat> ...]
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from movefree.bench.report import VERDICT_FIELDS, ReportError, reproduction, same_stored_bits
from movefree.bench.runs import (
    CONFIG_FILE,
    METRICS_FILE,
    RunError,
    create_run,
    stored_git_state,
    write_json,
)
from movefree.bench.stored import PATHS_FILE, StoredPathsError, read_paths

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
EVALUATION_SCRIPT = "evaluate.py"
QUERIES_FILE = "queries.jsonl"
# Keys of the resolved config that may differ between a run and its repeat.
FREE_KEYS = ("max_load",)
MILLISECONDS = 1000.0

logger = logging.getLogger("compare_runs")


class CompareError(RuntimeError):
    """Raised when two runs cannot be compared."""


def config_differences(first: Mapping[str, Any], repeat: Mapping[str, Any]) -> list[str]:
    """The keys of two resolved configs whose values differ, apart from ``FREE_KEYS``."""
    keys = (set(first) | set(repeat)) - set(FREE_KEYS)
    return sorted(key for key in keys if first.get(key) != repeat.get(key))


def read_run(run_dir: Path) -> dict[str, Any]:
    """Reads what the check needs of a finished run of ``scripts/evaluate.py``.

    Args:
        run_dir: Folder of the run.

    Returns:
        Its config, its query records, its stored paths, its commit, and for
        information the median planning time [s] and the 1-minute load
        average of the machine at its start and its end.

    Raises:
        CompareError: If the folder is not a finished evaluation run or a file
            of it cannot be read.
    """
    try:
        config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
        lines = (run_dir / QUERIES_FILE).read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        paths = read_paths(run_dir / PATHS_FILE)
        commit = stored_git_state(run_dir)
    except (OSError, ValueError, yaml.YAMLError, StoredPathsError, RunError) as err:
        raise CompareError(f"cannot read {run_dir}: {err}") from err
    if not isinstance(config, dict) or config.get("script") != EVALUATION_SCRIPT:
        raise CompareError(f"{run_dir} is not a run of {EVALUATION_SCRIPT}")
    if not isinstance(metrics, dict):
        raise CompareError(f"{run_dir}: {METRICS_FILE} is not an object")
    if not all(
        isinstance(record, dict) and isinstance(record.get("scene_seed"), int) for record in records
    ):
        raise CompareError(f"{run_dir}: a line of {QUERIES_FILE} is no query with a scene seed")
    load = metrics.get("load_average") or {}
    moments = ("start", "end")
    return {
        "config": config,
        "records": records,
        "paths": paths,
        "git_commit": commit.commit,
        "work_tree_modified": commit.modified,
        "planning_time_median_s": (metrics.get("planning_time_s") or {}).get("median"),
        "load_1_min": {moment: (load.get(moment) or {}).get("1_min") for moment in moments},
    }


def compare_pair(first_dir: Path, repeat_dir: Path) -> dict[str, Any]:
    """Compares a stored run with its repeat.

    Args:
        first_dir: Folder of the stored run.
        repeat_dir: Folder of its repeat.

    Returns:
        What was measured (method, setting, model); for each of the two runs
        its name, commit, median planning time and load; and the result of
        ``movefree.bench.report.reproduction`` with paths compared by their bits.

    Raises:
        CompareError: If a run cannot be read, or the two did not measure
            the same thing.
    """
    first, repeat = read_run(first_dir), read_run(repeat_dir)
    differences = config_differences(first["config"], repeat["config"])
    if differences:
        raise CompareError(
            f"{first_dir.name} and {repeat_dir.name} measured different things: "
            f"their configs differ in {', '.join(differences)}"
        )
    try:
        check = reproduction(
            first["records"],
            repeat["records"],
            first["paths"],
            repeat["paths"],
            same=same_stored_bits,
        )
    except ReportError as err:
        raise CompareError(f"{first_dir.name} and {repeat_dir.name}: {err}") from err
    runs = {
        role: {
            "run": run_dir.name,
            "git_commit": run["git_commit"],
            "work_tree_modified": run["work_tree_modified"],
            "planning_time_median_s": run["planning_time_median_s"],
            "load_1_min": run["load_1_min"],
        }
        for role, run_dir, run in (("stored", first_dir, first), ("repeat", repeat_dir, repeat))
    }
    config = first["config"]
    return {
        "method": config.get("method"),
        "setting": config.get("setting"),
        "model": config.get("model"),
        **runs,
        **check,
    }


def _summary(result: Mapping[str, Any]) -> str:
    """One line of the log about a pair."""

    def median(run: Mapping[str, Any]) -> str:
        value = run["planning_time_median_s"]
        return (
            "–" if value is None or not math.isfinite(value) else f"{value * MILLISECONDS:.1f} ms"
        )

    def load(run: Mapping[str, Any]) -> str:
        value = run["load_1_min"]["start"]
        return "–" if value is None else f"{value:.2f}"

    stored, repeat = result["stored"], result["repeat"]
    return (
        f"{result['setting']} {result['model'] or ''}: {result['queries']} queries, "
        f"{len(result['verdicts_differ'])} verdicts differ, "
        f"{len(result['paths_differ_without_a_cut'])} paths differ without a cut, "
        f"clock cuts (exempt): {result['clock_cut'] or 'none'}; "
        f"median planning time {median(stored)} (load {load(stored)}) -> "
        f"{median(repeat)} (load {load(repeat)}); "
        f"{'passed' if result['passed'] else 'FAILED'}"
    )


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run of the check")
    parser.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("STORED", "REPEAT"),
        help="a stored evaluation run and its repeat; may be given several times",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Compares every pair and writes the run of the check.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 if every pair passed, 1 otherwise or on an error.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        results = [compare_pair(first, repeat) for first, repeat in args.pair]
        config = {
            "script": Path(__file__).name,
            "pairs": [{"stored": first.name, "repeat": repeat.name} for first, repeat in args.pair],
            "verdict_fields": list(VERDICT_FIELDS),
            "free_config_keys": list(FREE_KEYS),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    except (CompareError, RunError, OSError) as err:
        logger.error("error: %s", err)
        return 1
    passed = all(result["passed"] for result in results)
    write_json(run_dir / METRICS_FILE, {"pairs": results, "passed": passed})
    for result in results:
        logger.info("%s", _summary(result))
    logger.info("wrote %s; %s", run_dir, "every pair passed" if passed else "A PAIR FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
