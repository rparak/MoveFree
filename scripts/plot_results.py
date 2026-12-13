"""The figures of the results of phase 5, from a run of the final report and the runs it names.

Reads a run of ``scripts/report_final.py`` (its tables in ``metrics.json``) and,
for the planning times and the time by step, the query logs and the metrics of
the runs that its tables name. Draws, by ``configs/viz/results.yaml``
(``ResultsFiguresConfig``) and ``movefree.viz.results``:

* ``success``: the success rate of every run of every scene set of the config
  that the report holds, with its Wilson interval and a note under its panels
  (``success_note``);
* ``planning_time``: the distribution of the planning times of the timed
  queries, solved or not, of every run of the time table;
* ``step_time``: the mean time of every step of every method over those runs;
* ``stages``: the stage at which every run of IL-Hybrid of the stage table
  ended its queries;
* one figure per curve: the success rate of the runs of pure IL and IL-Hybrid
  of its tables with a CVAE model (not an MSE model of the roles of the
  report) along a column of the runs, with their median planning time
  where the config asks for it.

A figure whose tables the report does not hold yet, or a curve with fewer than
two values along it, is left out and named in the log and in ``metrics.json``,
so that the figures can be drawn after every chain of phase 5.

Every figure is drawn in each style of the config (``styles``): the light
style as ``<figure>.pdf`` and ``.png``, the dark one as ``<figure>_dark.pdf`` and
``.png``, from the same numbers; on dark the stages take the ramp ``dark_stages``.
The run holds the figures, the config, the git commit, the environment and,
last, ``metrics.json``: for every figure the runs it was drawn from and its
files, and the figures left out with the reason.

Usage:
    python scripts/plot_results.py --report runs/<final report run>
        --config configs/viz/results.yaml --name results_figures
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml
from matplotlib.figure import Figure

from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, create_run, write_json
from movefree.config import (
    LEARNED_METHODS,
    METHODS,
    PLOT_STYLES,
    ResultsFiguresConfig,
    load_config,
    to_data,
)
from movefree.viz.plots import plot_style, save_figure, variant_stem
from movefree.viz.results import (
    METHOD_NAMES,
    STAGES,
    CurvePoint,
    RunRate,
    plot_planning_time_ecdf,
    plot_rate_curve,
    plot_stage_shares,
    plot_step_times,
    plot_success_rates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
QUERIES_FILE = "queries.jsonl"
REPORT_SCRIPT = "report_final.py"
# The key of the post-processing among the steps of the config; its time is that of
# the run's post-processing, not one of the step times of its planner.
POSTPROCESSING = "postprocessing"
# The style of the dark variant of a figure.
DARK = PLOT_STYLES[1]
# A curve is drawn from runs at this many values of its column at the least.
MIN_CURVE_VALUES = 2
logger = logging.getLogger("plot_results")

Row = dict[str, Any]


class ResultsError(ValueError):
    """Raised when a report or a run cannot be drawn."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ResultsError(f"cannot read {path}: {err}") from err
    if not isinstance(data, dict):
        raise ResultsError(f"{path} does not hold a mapping")
    return data


def read_report(report_dir: Path) -> tuple[dict[str, list[Row]], tuple[str, ...]]:
    """The tables of a finished run of the final report, and its MSE models.

    Returns:
        The tables by name, and the MSE models of the roles of the report,
        whose runs stand on no curve of the CVAE.

    Raises:
        ResultsError: If the run is not a finished run of ``report_final.py``.
    """
    try:
        config = yaml.safe_load((report_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise ResultsError(f"cannot read the config of {report_dir.name}: {err}") from err
    if not isinstance(config, dict) or config.get("script") != REPORT_SCRIPT:
        raise ResultsError(f"{report_dir.name} is not a run of {REPORT_SCRIPT}")
    metrics = _read_json(report_dir / METRICS_FILE)
    if not isinstance(metrics.get("tables"), dict):
        raise ResultsError(f"{report_dir.name} holds no tables")
    try:
        mse_models = tuple(config["report"]["roles"]["mse_models"])
    except (KeyError, TypeError) as err:
        raise ResultsError(f"{report_dir.name} names no MSE models: {err}") from err
    return metrics["tables"], mse_models


def _evaluation_rows(rows: Sequence[Row]) -> list[Row]:
    """The rows of evaluation runs of a table: those with a success rate."""
    return [row for row in rows if "success" in row and row.get("method") in METHODS]


def run_label(row: Row) -> str:
    """The short name of a run in a figure: its planner seed or its model."""
    if row["method"] == "rrt_connect":
        return f"p{row['planner_seed']}"
    return str(row["model"])


def run_rate(row: Row) -> RunRate:
    """The success rate of a row with its Wilson interval."""
    success = row["success"]
    low, high = success["interval"]
    return RunRate(run_label(row), row["method"], success["count"], success["total"], low, high)


def timed_planning_times(run_dir: Path) -> list[float]:
    """The planning times of the timed queries of a run, solved or not [s].

    The queries of the warm-up and those without a planning time (no scene,
    an error) are left out, as in the timing statistics of the run.
    """
    try:
        lines = (run_dir / QUERIES_FILE).read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError) as err:
        raise ResultsError(f"cannot read the queries of {run_dir.name}: {err}") from err
    return [
        float(record["planning_time"])
        for record in records
        if not record.get("warmup") and record.get("planning_time") is not None
    ]


def step_means(
    rows: Sequence[Row], runs_dir: Path, config: ResultsFiguresConfig
) -> list[tuple[str, dict[str, float]]]:
    """The mean time of every step of the config for every method, over its runs [s].

    The mean of a step of a method is the mean of the step means of its runs
    that have the step; a step with a mean of 0 (never run) is left out.
    """
    per_method: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        metrics = _read_json(runs_dir / row["run"] / METRICS_FILE)
        steps = dict(metrics.get("step_time_s") or {})
        if metrics.get("postprocessing_time_s") is not None:
            steps[POSTPROCESSING] = metrics["postprocessing_time_s"]
        for key, statistics in steps.items():
            per_method.setdefault(row["method"], {}).setdefault(key, []).append(statistics["mean"])
    result = []
    for step in config.steps:
        times = {
            method: sum(values[step.key]) / len(values[step.key])
            for method, values in per_method.items()
            if step.key in values
        }
        result.append((step.label, {method: time for method, time in times.items() if time > 0.0}))
    return result


def curve_rows(
    tables: dict[str, list[Row]], names: Sequence[str], mse_models: Sequence[str]
) -> list[Row]:
    """The runs of the learned methods of some tables with a CVAE model, each run once."""
    rows: dict[str, Row] = {}
    for name in names:
        for row in _evaluation_rows(tables[name]):
            if row["method"] in LEARNED_METHODS and row["model"] not in mse_models:
                rows.setdefault(row["run"], row)
    return list(rows.values())


def curve_points(
    rows: Sequence[Row], column: str, scale: float
) -> list[tuple[str, list[CurvePoint]]]:
    """The runs along a column, scaled as the figure shows it, by method."""
    points: dict[str, list[CurvePoint]] = {}
    for row in rows:
        if row.get(column) is None:
            raise ResultsError(f"the run {row['run']} has no {column}")
        planning = row.get("planning_time_s")
        points.setdefault(row["method"], []).append(
            CurvePoint(
                scale * row[column],
                run_rate(row),
                None if planning is None else planning["median"],
            )
        )
    return [(method, points[method]) for method in LEARNED_METHODS if method in points]


def figures(
    tables: dict[str, list[Row]],
    mse_models: Sequence[str],
    config: ResultsFiguresConfig,
    runs_dir: Path,
) -> tuple[dict[str, tuple[Callable[[bool], Figure], list[str]]], dict[str, str]]:
    """What every figure is drawn from, and the figures left out with the reason.

    Returns:
        By the name of every figure a function that draws it, in the dark
        style if its argument is true, and the runs it is drawn from; by the
        name of every figure left out, the reason.

    Raises:
        ResultsError: If a run cannot be read.
    """
    drawn: dict[str, tuple[Callable[[bool], Figure], list[str]]] = {}
    skipped: dict[str, str] = {}
    sets = [
        (result.title, _evaluation_rows(tables[result.table]))
        for result in config.sets
        if _evaluation_rows(tables.get(result.table, []))
    ]
    if sets:
        rates = [(title, [run_rate(row) for row in rows]) for title, rows in sets]
        drawn["success"] = (
            lambda dark: plot_success_rates(rates, config.methods, config.success_note),
            [row["run"] for _, rows in sets for row in rows],
        )
    else:
        skipped["success"] = "the report holds none of the sets"
    timed = _evaluation_rows(tables.get(config.time_table, []))
    if timed:
        times = [(row["method"], timed_planning_times(runs_dir / row["run"])) for row in timed]
        steps = step_means(timed, runs_dir, config)
        names = [row["run"] for row in timed]
        drawn["planning_time"] = (
            lambda dark: plot_planning_time_ecdf(times, config.methods),
            names,
        )
        drawn["step_time"] = (lambda dark: plot_step_times(steps, config.methods), names)
    else:
        skipped["planning_time"] = skipped["step_time"] = f"no table {config.time_table}"
    hybrid = [
        row
        for row in _evaluation_rows(tables.get(config.stage_table, []))
        if row["method"] == "il_hybrid"
    ]
    if hybrid:
        counts = [
            (
                f"{METHOD_NAMES['il_hybrid']} {run_label(row)}",
                {stage: row["repairs"]["by_stage"].get(stage, 0) for stage in STAGES},
            )
            for row in hybrid
        ]
        drawn["stages"] = (
            lambda dark: plot_stage_shares(counts, config.dark_stages if dark else config.stages),
            [row["run"] for row in hybrid],
        )
    else:
        skipped["stages"] = f"no run of IL-Hybrid in {config.stage_table}"
    for curve in config.curves:
        missing = [name for name in curve.tables if name not in tables]
        if missing:
            skipped[curve.name] = f"no table {', '.join(missing)}"
            continue
        rows = curve_rows(tables, curve.tables, mse_models)
        points = curve_points(rows, curve.column, curve.scale)
        if len({point.x for _, values in points for point in values}) < MIN_CURVE_VALUES:
            skipped[curve.name] = f"fewer than two values of {curve.column}"
            continue
        drawn[curve.name] = (
            lambda dark, curve=curve, points=points: plot_rate_curve(
                points,
                config.methods,
                label=curve.label,
                log_scale=curve.log_scale,
                with_time=curve.with_time,
            ),
            [row["run"] for row in rows],
        )
    return drawn, skipped


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, required=True, help="run of report_final.py")
    parser.add_argument("--config", type=Path, required=True, help="results figure config")
    parser.add_argument("--name", required=True, help="name of the run, e.g. results_figures")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Draws the figures of the results.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report_dir = args.report.resolve()
    runs_dir = args.runs_dir.resolve()
    try:
        # The report and the runs it names are in the folder of all runs, and so is the new run.
        if report_dir.parent != runs_dir:
            raise ResultsError(f"{report_dir} is not a run in {runs_dir}")
        config = load_config(args.config, ResultsFiguresConfig)
        tables, mse_models = read_report(report_dir)
        drawn, skipped = figures(tables, mse_models, config, runs_dir)
        if not drawn:
            raise ResultsError("the report holds nothing to draw")
        # Every figure is drawn before the run folder is made, so a failure leaves nothing.
        made = {}
        for style in config.styles:
            with plot_style(dark=style == DARK):
                made[style] = {name: draw(style == DARK) for name, (draw, _) in drawn.items()}
        stored = {
            "script": Path(__file__).name,
            "report_run": report_dir.name,
            "figures": to_data(config),
        }
        run_dir = create_run(runs_dir, args.name, datetime.datetime.now(), stored, REPO_ROOT)
    # Config, report and run errors are ValueErrors; a row that lacks a key is refused too.
    except (OSError, RunError, ValueError, KeyError, TypeError) as err:
        logger.error("error: %s", err)
        return 1
    files: dict[str, list[str]] = {name: [] for name in drawn}
    for style, figures_of_style in made.items():
        # The colours of the background are those of the style at the time of saving.
        with plot_style(dark=style == DARK):
            for name, figure in figures_of_style.items():
                saved = save_figure(figure, variant_stem(run_dir / name, style))
                files[name] += [file.name for file in saved]
    for name, reason in skipped.items():
        logger.info("left out %s: %s", name, reason)
    write_json(
        run_dir / METRICS_FILE,
        {
            "report_run": report_dir.name,
            "styles": list(config.styles),
            "figures": {
                name: {"runs": runs, "files": files[name]} for name, (_, runs) in drawn.items()
            },
            "skipped": skipped,
        },
    )
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
