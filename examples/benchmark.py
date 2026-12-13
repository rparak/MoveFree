"""Runs the benchmark of the three methods on a few scenes and prints a table.

Each setting of the evaluation config, RRT-Connect (baseline), MoveFree-IL (CVAE)
and MoveFree-IL-Hybrid (CVAE), is run by ``scripts/evaluate.py`` on the scenes of
the config, as for the published results. Every run is stored under ``runs/`` with
its config, its git commit, every query (``queries.jsonl``) and its summary
(``metrics.json``); the table is read from the summaries. A query counts as a
success if the benchmark's own collision checker accepts its path, from the start
to the goal, and it was planned within the time limit; its timed trajectory is
checked and reported apart.

The default config, ``configs/examples/benchmark.yaml``, takes the first 20 scenes
of the final test and the released CVAE model of training seed 0, which ``python
scripts/fetch_models.py --release configs/release/v1.0.0.yaml`` puts under
``runs/``. For the published numbers, run the configs of ``configs/evaluation/``
in full. Timings depend on the machine and on what else runs on it.

A run folder is named by the minute it starts and the name of the run, and an
existing run is never overwritten: a second benchmark with the same ``--name``
within the same minute stops with an error of ``scripts/evaluate.py``.

Usage:
    python examples/benchmark.py
    python examples/benchmark.py --config configs/examples/benchmark.yaml --name my_benchmark
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from movefree.bench import RunError, new_run_dir
from movefree.config import LEARNED_METHODS, EvaluationConfig, display_name, load_config
from movefree.learning import CheckpointError, TrainedRunError, load_trained_run

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "examples" / "benchmark.yaml"
RUNS_DIR = REPO_ROOT / "runs"
METRICS_FILE = "metrics.json"
# How MoveFree-IL-Hybrid came to its paths.
STAGES = {"check": "passed", "repair": "repaired", "fallback": "fell back"}
RELEASE_HINT = (
    "fetch the released models with: "
    "python scripts/fetch_models.py --release configs/release/v1.0.0.yaml"
)


def run_setting(
    config_file: Path, name: str, setting: str, model: str | None, runs_dir: Path
) -> Path:
    """Runs one setting of the config with ``scripts/evaluate.py``.

    Args:
        config_file: The evaluation config.
        name: Name of the run.
        setting: Name of the setting.
        model: Name of the trained model of a learned method, or ``None``.
        runs_dir: Directory of all runs.

    Returns:
        The folder of the new run.

    Raises:
        RuntimeError: If the run fails.
        RunError: If its folder is not found.
    """
    before = set(runs_dir.iterdir()) if runs_dir.is_dir() else set()
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate.py"),
        *("--config", str(config_file), "--name", name, "--setting", setting),
        *("--runs-dir", str(runs_dir)),
        *(("--model", model) if model is not None else ()),
    ]
    if subprocess.run(command, check=False).returncode != 0:
        raise RuntimeError(f"the run of setting {setting} failed: see the error above")
    return new_run_dir(runs_dir, before, name)


def table(rows: list[tuple[str, str, dict]]) -> str:
    """The summaries of the runs as a table of plain text.

    Args:
        rows: The setting, the display name of its method and the content of
            the ``metrics.json`` of every run.

    Returns:
        The table. A summary that no query of a run has a value for, such as
        the trajectory duration of a run without a path, is shown as ``-``.
    """
    lines = [
        (
            "Setting",
            "Method",
            "Success",
            "Planning time, median (p95)",
            "Duration, median",
            "Stages",
        ),
    ]
    for setting, method, metrics in rows:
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


def main(argv: list[str] | None = None) -> int:
    """Runs every setting of the config and prints the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="evaluation config with settings"
    )
    parser.add_argument("--name", default="benchmark", help="name prefix of the runs")
    parser.add_argument("--model", help="trained model of the config (default: its first model)")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    args = parser.parse_args(argv)

    config = load_config(args.config, EvaluationConfig)
    if not config.settings:
        parser.error(f"{args.config} names no settings")
    models = {model.name: model for model in config.models}
    model = args.model if args.model is not None else next(iter(models), None)
    model_kind = None
    if any(setting.method in LEARNED_METHODS for setting in config.settings):
        if model not in models:
            parser.error(f"{args.config} names no trained model {model!r}")
        # Checked before the first run, so that a missing model stops the example at once.
        try:
            trained = load_trained_run(REPO_ROOT / models[model].training_run)
        except (TrainedRunError, CheckpointError) as err:
            print(f"error: {err}\n{RELEASE_HINT}", file=sys.stderr)
            return 1
        model_kind = trained.training.model
    rows = []
    try:
        for setting in config.settings:
            learned = setting.method in LEARNED_METHODS
            run_dir = run_setting(
                args.config,
                f"{args.name}_{setting.name}",
                setting.name,
                model if learned else None,
                args.runs_dir,
            )
            metrics = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
            method = display_name(setting.method, model_kind if learned else None)
            rows.append((setting.name, method, metrics))
            print(f"stored {run_dir}")
    except (RuntimeError, RunError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print()
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
