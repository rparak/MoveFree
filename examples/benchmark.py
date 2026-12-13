"""Runs the benchmark of the three methods on a few scenes and prints a table.

Each setting of the evaluation config, RRT-Connect (baseline), MoveFree-IL (CVAE)
and MoveFree-IL-Hybrid (CVAE), is run on the scenes of the config with the library function
that ``scripts/evaluate.py`` calls for the published results. Every run is stored
under ``runs/`` with its config, its git commit, every query (``queries.jsonl``)
and its summary (``metrics.json``); the table is read from the summaries. A query
counts as a success if the benchmark's own collision checker accepts its path,
from the start to the goal, and it was planned within the time limit; its timed
trajectory is checked and reported apart.

``--training-run`` names the trained model of the learned methods: by default the
released CVAE of training seed 0, which ``python scripts/fetch_models.py --release
configs/release/v1.0.0.yaml --assets models`` puts under ``runs/``, or a run of ``python
examples/train_model.py``. Given more than once, the learned methods run with each
model and the table shows them side by side, so a new model can be compared with
the released one. RRT-Connect needs no model and runs once.

The default config, ``configs/examples/benchmark.yaml``, takes the first 20 scenes
of the final test. For the published numbers, run the configs of
``configs/evaluation/`` in full with ``scripts/evaluate.py``. Timings depend on the
machine and on what else runs on it. A run folder is named by the minute it starts
and the name of the run, and an existing run is never overwritten.

Usage:
    python examples/benchmark.py
    python examples/benchmark.py --training-run runs/<your run>
        --training-run runs/2026-12-06_1632_final_cvae_s0_base_s0
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

from movefree.bench.evaluation_run import run_evaluation
from movefree.bench.runs import RunError
from movefree.config import (
    LEARNED_METHODS,
    EvaluationConfig,
    ReleaseConfig,
    TrainedModel,
    display_name,
    load_config,
)
from movefree.learning import CheckpointError, TrainedRunError, load_trained_run

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "examples" / "benchmark.yaml"
RELEASE_CONFIG = REPO_ROOT / "configs" / "release" / "v1.0.0.yaml"
RUNS_DIR = REPO_ROOT / "runs"
# How MoveFree-IL-Hybrid came to its paths.
STAGES = {"check": "passed", "repair": "repaired", "fallback": "fell back"}
FETCH = "python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models"


def table(rows: list[tuple[str, str, str, dict]]) -> str:
    """The summaries of the runs as a table of plain text.

    Args:
        rows: The setting, the display name of its method, the trained model
            (``-`` for none) and the content of the ``metrics.json`` of every run.

    Returns:
        The table. A summary that no query of a run has a value for, such as
        the trajectory duration of a run without a path, is shown as ``-``.
    """
    lines = [
        (
            "Setting",
            "Method",
            "Model",
            "Success",
            "Planning time, median (p95)",
            "Duration, median",
            "Stages",
        ),
    ]
    for setting, method, model, metrics in rows:
        queries, planning = metrics["queries"], metrics["planning_time_s"]
        duration = metrics["trajectory_duration_s"]
        stages = "-"
        if metrics.get("repairs") is not None:
            by_stage = metrics["repairs"]["by_stage"]
            stages = " / ".join(
                f"{by_stage.get(stage, 0)} {label}" for stage, label in STAGES.items()
            )
        lines.append(
            (
                setting,
                method,
                model,
                # Of the queries with a scene, as the success rate of the run.
                f"{queries['successes']} of {queries['count'] - queries['no_scene']}",
                "-"
                if planning is None
                else f"{planning['median'] * 1e3:.1f} ({planning['p95'] * 1e3:.1f}) ms",
                "-" if duration is None else f"{duration['median']:.2f} s",
                stages,
            )
        )
    widths = [max(len(line[column]) for line in lines) for column in range(len(lines[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in lines
    )


def released_runs() -> tuple[str, ...]:
    """The folder names of the released training runs."""
    return tuple(load_config(RELEASE_CONFIG, ReleaseConfig).models)


def main(argv: list[str] | None = None) -> int:
    """Runs every setting of the config with every model and prints the table."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=f"released training runs ({FETCH}):\n"
        + "\n".join(f"  runs/{run}" for run in released_runs()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="evaluation config with settings"
    )
    parser.add_argument("--name", default="benchmark", help="name prefix of the runs")
    parser.add_argument(
        "--training-run",
        type=Path,
        action="append",
        help="trained model of the learned methods; repeat to compare models "
        "(default: the model of the config, the released CVAE)",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # 1. The evaluation config: the scenes, the checker, and one setting per method.
    try:
        config = load_config(args.config, EvaluationConfig)
    except ValueError as err:
        parser.error(str(err))
    if not config.settings:
        parser.error(f"{args.config} names no settings")

    # 2. The trained models of the learned methods: those of the config, or those named.
    if args.training_run:
        models = tuple(
            TrainedModel(f"model_{number}", run.resolve())
            for number, run in enumerate(args.training_run, start=1)
        )
        config = dataclasses.replace(config, models=models)
    learned = [setting for setting in config.settings if setting.method in LEARNED_METHODS]
    if learned and not config.models:
        parser.error(f"{args.config} names no trained model")
    # Every model is read before the first run, so that a missing one stops at once.
    kinds = {}
    for model in config.models if learned else ():
        try:
            kinds[model.name] = load_trained_run(REPO_ROOT / model.training_run).training.model
        except (TrainedRunError, CheckpointError) as err:
            released = Path(model.training_run).name in released_runs()
            hint = f"\nfetch the released models with: {FETCH}" if released else ""
            print(f"error: {err}{hint}", file=sys.stderr)
            return 1

    # 3. One run per setting, and per model for a learned method.
    rows = []
    try:
        for setting in config.settings:
            is_learned = setting.method in LEARNED_METHODS
            for model in config.models if is_learned else (None,):
                name = f"{args.name}_{setting.name}"
                if model is not None and len(config.models) > 1:
                    name += f"_{model.name}"
                run = run_evaluation(
                    config,
                    name,
                    runs_dir=args.runs_dir,
                    root=REPO_ROOT,
                    setting=setting.name,
                    model=None if model is None else model.name,
                )
                kind = None if model is None else kinds[model.name]
                shown = "-" if model is None else Path(model.training_run).name
                rows.append((setting.name, display_name(setting.method, kind), shown, run.metrics))
                print(f"stored {run.run_dir}")
    except (OSError, RunError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print()
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
