"""Summarizes the models of stored tuning runs by setting: every number per model and over seeds.

Reads finished runs of ``scripts/tune.py``, grouped by the command line into
settings, and for every model of them its row in the tuning run, the metrics
of its training run and of its analysis run, and the git state of all three.
Nothing is trained or measured again. The run of this script stores, per
setting:

* ``models``: one row per model: the row of the tuning run
  (``movefree.learning.summarize_model``), what its training run records of
  the selection (epochs, selected epoch and the weight of the KL term at it,
  validation passes, the time to load and check the data and to train, whether
  the checks of the targets were reused), the counts of the failure reasons on
  the reported scenes from its analysis, a few numbers derived from those
  (below), and the commit of each of the three runs with whether its work tree
  was clean;
* ``summary``: for every number that all rows of the setting have, the mean,
  the smallest and the largest value and the spread (largest minus smallest)
  over the models, with the values.

Derived numbers of a row: the coverage of every homotopy class (covered scenes
of the scenes where the expert found the class); the drop of the any-of-N rate
when the model is shown the box of another scene (``box_swap_drop_any_of_n``);
of the paths that fail at the box, the share with a link through it; and of
those without a link through it, the share that does not touch the box and
fails only on the safety margin of the checker.

The numbers of the docs are quoted from this run, not from the scratch tables
of a session. A run whose work tree was not clean is reported, not refused.

Usage:
    python scripts/summarize_runs.py --name summary_paths_per_scene
        --setting k5 2026-12-04_2027_paths_k5_s0 2026-12-04_2128_paths_k5_s1 ...
        --setting k10 ...
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from movefree.bench.runs import METRICS_FILE, RunError, create_run, stored_git_state, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
CLASSES = ("left", "right", "over", "under")
logger = logging.getLogger("summarize_runs")


class SummaryError(ValueError):
    """Raised when a tuning run or one of its runs cannot be read."""


def _read_metrics(run_dir: Path) -> dict[str, Any]:
    path = run_dir / METRICS_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise SummaryError(f"cannot read the metrics of {run_dir.name}: {err}") from err


def _git(run_dir: Path) -> dict[str, Any]:
    try:
        state = stored_git_state(run_dir)
    except RunError as err:
        raise SummaryError(str(err)) from err
    return {"commit": state.commit, "clean": not state.modified}


def _share(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def training_record(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """What a training run records of how its model was selected and what it cost.

    Args:
        metrics: The ``metrics.json`` of a run of ``scripts/train.py``.

    Returns:
        The epochs, the selected epoch with the weight of the KL term at it
        (``None`` for a model without one), the number of validation passes,
        the time to load and check the data and to train [s], and whether the
        checks of the training and of the validation targets were reused.
    """
    selected = metrics["selected"]
    checks = metrics["target_checks"]
    return {
        "epochs": metrics["epochs"],
        "selected_epoch": selected["epoch"],
        "kl_weight_at_selection": selected.get("kl_weight"),
        "validation_passes": metrics["validation_passes"]["count"],
        "loading_time_s": metrics["loading_time_s"],
        "training_time_s": metrics["training_time_s"],
        "target_checks_reused": {name: checks[name]["reused"] for name in sorted(checks)},
    }


def failure_record(failures: Mapping[str, Any]) -> dict[str, Any]:
    """The failure reasons of the reported scenes of an analysis, with two derived shares.

    Args:
        failures: ``validation_scenes.failures`` of a run of
            ``scripts/analyze_model.py``.

    Returns:
        The number of paths and of failed ones, the failed paths by reason,
        the paths that fail at the box and how many of them have a link
        through it, and for the others how many do not touch the box; the
        share of the box failures with a link through it, and the share of
        the others that do not touch the box, which fail only on the safety
        margin. A share is ``None`` without a case.
    """
    obstacle = failures["obstacle"]
    without = obstacle["without_a_link_through"]
    return {
        "paths": failures["paths"],
        "failed": failures["failed"],
        "by_reason": dict(failures["by_reason"]),
        "obstacle": obstacle["paths"],
        "link_through_obstacle": obstacle["link_through_obstacle"],
        "without_a_link_through": without["paths"],
        "not_touching": without["not_touching"],
        "link_through_share_of_obstacle_failures": _share(
            obstacle["link_through_obstacle"], obstacle["paths"]
        ),
        "margin_only_share_without_a_link_through": _share(
            without["not_touching"], without["paths"]
        ),
    }


def model_row(row: Mapping[str, Any], runs_dir: Path, tuning_run: Path) -> dict[str, Any]:
    """Everything that is summarized of one model of a tuning run.

    Args:
        row: The row of the model in the ``metrics.json`` of the tuning run.
        runs_dir: Directory of all runs.
        tuning_run: Folder of the tuning run.

    Returns:
        The row of the tuning run with ``tuning_run``, ``training``,
        ``failures``, the derived class coverages and box-swap drop, and the
        git state of the three runs under ``git``.

    Raises:
        SummaryError: If a run of the model cannot be read.
    """
    training_dir = runs_dir / row["training_run"]
    analysis_dir = runs_dir / row["analysis_run"]
    analysis = _read_metrics(analysis_dir)
    result = dict(row)
    result["tuning_run"] = tuning_run.name
    result["training"] = training_record(_read_metrics(training_dir))
    result["failures"] = failure_record(analysis["validation_scenes"]["failures"])
    for name in CLASSES:
        result[f"coverage_{name}"] = _share(row[f"covered_{name}"], row[f"expert_scenes_{name}"])
    result["box_swap_drop_any_of_n"] = row["validation_any_of_n"] - row["box_swap_any_of_n"]
    result["git"] = {
        "tuning": _git(tuning_run),
        "training": _git(training_dir),
        "analysis": _git(analysis_dir),
    }
    return result


def _numbers(row: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    """The numbers of a row by their dotted key; booleans, texts, lists and ``None`` left out."""
    found: dict[str, float] = {}
    for key, value in row.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            found |= _numbers(value, f"{name}.")
        elif (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        ):
            found[name] = float(value)
    return found


def summarize_setting(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Mean, smallest and largest value and spread of every number that all rows have.

    Args:
        rows: The rows of the models of one setting, at least one.

    Returns:
        By dotted key, in the order of the first row: ``mean``, ``min``,
        ``max``, ``spread`` and the ``values`` in the order of the rows.
    """
    numbers = [_numbers(row) for row in rows]
    summary = {}
    for key in numbers[0]:
        if all(key in found for found in numbers[1:]):
            values = [found[key] for found in numbers]
            summary[key] = {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "spread": max(values) - min(values),
                "values": values,
            }
    return summary


def read_setting(tuning_runs: Sequence[str], runs_dir: Path) -> dict[str, Any]:
    """Reads the models of the tuning runs of one setting and summarizes them.

    Args:
        tuning_runs: Folder names of finished runs of ``scripts/tune.py``.
        runs_dir: Directory of all runs.

    Returns:
        ``tuning_runs``, ``models`` (one row per model, in the order of the
        runs and of their models) and ``summary``.

    Raises:
        SummaryError: If a run cannot be read or has no model.
    """
    rows = []
    for name in tuning_runs:
        tuning_run = runs_dir / name
        models = _read_metrics(tuning_run).get("models")
        if not models:
            raise SummaryError(f"{name} is not a finished tuning run with a model")
        rows.extend(model_row(row, runs_dir, tuning_run) for row in models)
    return {"tuning_runs": list(tuning_runs), "models": rows, "summary": summarize_setting(rows)}


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, e.g. summary_paths")
    parser.add_argument(
        "--setting",
        nargs="+",
        action="append",
        required=True,
        metavar=("NAME", "TUNING_RUN"),
        help="a setting: its name, then the folder names of its tuning runs",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Summarizes tuning runs by setting into a run of its own.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        names = [name for name, *_ in args.setting]
        if any(not runs for _, *runs in args.setting):
            raise SummaryError("every --setting needs a name and at least one tuning run")
        if len(set(names)) != len(names):
            raise SummaryError(f"the names of the settings must differ, got {names}")
        settings = {name: read_setting(runs, args.runs_dir) for name, *runs in args.setting}
        config = {
            "script": Path(__file__).name,
            "settings": {name: runs for name, *runs in args.setting},
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    except (KeyError, RunError, SummaryError) as err:
        logger.error("error: %s", err if not isinstance(err, KeyError) else f"missing {err}")
        return 1
    write_json(run_dir / METRICS_FILE, {"settings": settings})
    for name, setting in settings.items():
        summary = setting["summary"]
        logger.info(
            "%s: %d models, any-of-N %.3f (spread %.3f), per sample %.3f (spread %.3f)",
            name,
            len(setting["models"]),
            summary["validation_any_of_n"]["mean"],
            summary["validation_any_of_n"]["spread"],
            summary["validation_per_sample"]["mean"],
            summary["validation_per_sample"]["spread"],
        )
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
