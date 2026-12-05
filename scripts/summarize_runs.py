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

With ``--evaluations`` it also reads finished runs of
``scripts/evaluate_model.py`` that judged models on one split of one dataset,
for example a development set of OOD scenes, together with the evaluation run
of RRT-Connect (``scripts/evaluate.py``) on the same scenes: the same scene
config, robot and collision checker as the dataset, and the same scene seeds as
the split. It stores, per group of evaluation runs:

* ``models``: one row per evaluation run: the any-of-N rate over all scenes of
  the split (a scene where the expert found no path fails), the rates on the
  judged scenes (any of N, per sample, class coverage and the coverage of every
  class), the share of the samples with a link through the box, the failure
  reasons as above, and the git state of the run;
* ``caps``: the scenes of the split, those where the expert found no path and
  which of them RRT-Connect solved in its run, the cap of the model (the share
  of the scenes with an expert path) next to the success rate of RRT-Connect;
* ``summary``: as for a setting.

The numbers of the docs are quoted from this run, not from the scratch tables
of a session. A run whose work tree was not clean is reported, not refused.

Usage:
    python scripts/summarize_runs.py --name summary_paths_per_scene
        --setting k5 2026-12-04_2027_paths_k5_s0 2026-12-04_2128_paths_k5_s1 ...
        --setting k10 ...
        --evaluations ood_place_base 2026-12-05_1913_evaluation_ood_place_rrt_connect
            2026-12-05_1232_evaluation_cvae_ood_place_k20_base_s0 ...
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

import yaml

from movefree.bench.runs import METRICS_FILE, RunError, create_run, stored_git_state, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
CONFIG_FILE = "config.yaml"
QUERIES_FILE = "queries.jsonl"
CLASSES = ("left", "right", "over", "under")
# What the dataset of the model evaluations and the RRT run must share.
SAME_SCENES = ("scenes", "robot", "collision")
# What every model evaluation and the RRT run must share: the robot and the judge.
SAME_JUDGE = ("robot", "collision")
RRT_METHOD = "rrt_connect"
logger = logging.getLogger("summarize_runs")


class SummaryError(ValueError):
    """Raised when a tuning run or one of its runs cannot be read."""


def _read_metrics(run_dir: Path) -> dict[str, Any]:
    path = run_dir / METRICS_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise SummaryError(f"cannot read the metrics of {run_dir.name}: {err}") from err


def _read_config(directory: Path) -> dict[str, Any]:
    path = directory / CONFIG_FILE
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise SummaryError(f"cannot read the config of {directory.name}: {err}") from err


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


def evaluation_row(metrics: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Everything that is summarized of one run of ``scripts/evaluate_model.py``.

    Args:
        metrics: The ``metrics.json`` of the run.
        config: The ``config.yaml`` of the run.

    Returns:
        The training run, the checkpoint and its epoch, the any-of-N rate over
        all scenes of the split, the rates on the judged scenes, the coverage
        of every class that the expert found there, the share of the samples
        with a link through the box and the failure reasons
        (``failure_record``).
    """
    judged = metrics["judged_scenes"]
    failures = metrics["failures"]
    row: dict[str, Any] = {
        "training_run": config["training_run"],
        "checkpoint": config["model"]["checkpoint"],
        "epoch": config["model"]["epoch"],
        "any_of_n_of_all_scenes": metrics["any_of_n_success_of_all_scenes"]["rate"],
        "any_of_n": judged["any_of_n_success"]["rate"],
        "per_sample": judged["per_sample_success"]["rate"],
        "class_coverage": judged["class_coverage"]["rate"],
    }
    for name in CLASSES:
        coverage = judged["classes"].get(name, {}).get("coverage")
        row[f"coverage_{name}"] = coverage["rate"] if coverage else None
    row["share_of_samples_with_a_link_through_the_box"] = _share(
        failures["obstacle"]["link_through_obstacle"], failures["paths"]
    )
    row["failures"] = failure_record(failures)
    return row


def rrt_successes(rrt_run: Path) -> dict[int, bool]:
    """Whether RRT-Connect solved each scene of its evaluation run, by scene seed.

    Args:
        rrt_run: Folder of a finished run of ``scripts/evaluate.py``.

    Returns:
        The verdict of every query of the run, warm-up queries included.

    Raises:
        SummaryError: If its queries cannot be read.
    """
    try:
        lines = (rrt_run / QUERIES_FILE).read_text(encoding="utf-8").splitlines()
        queries = [json.loads(line) for line in lines if line.strip()]
        return {int(query["scene_seed"]): bool(query["success"]) for query in queries}
    except (OSError, ValueError, KeyError) as err:
        raise SummaryError(f"cannot read the queries of {rrt_run.name}: {err}") from err


def _check_same_scenes(
    dataset: Mapping[str, Any], dataset_config: Mapping[str, Any], rrt_config: Mapping[str, Any]
) -> None:
    """Refuses an RRT run that was not run on the scenes of the split of the dataset."""
    if rrt_config["evaluation"]["method"] != RRT_METHOD:
        raise SummaryError(f"the RRT run is a run of {rrt_config['evaluation']['method']}")
    for key in SAME_SCENES:
        if dataset_config[key] != rrt_config[key]:
            raise SummaryError(f"the RRT run has another {key} config than {dataset['name']}")
    evaluation = rrt_config["evaluation"]
    rrt_seeds = (evaluation["first_scene_seed"], evaluation["scene_count"])
    if rrt_seeds != (dataset["first_scene_seed"], dataset["scene_count"]):
        raise SummaryError(
            f"the RRT run has scene seeds {rrt_seeds}, the split {dataset['split']} of "
            f"{dataset['name']} {(dataset['first_scene_seed'], dataset['scene_count'])}"
        )


def evaluation_caps(
    scenes: Mapping[str, Any], rrt_solved: Mapping[int, bool], first_scene_seed: int
) -> dict[str, Any]:
    """The caps of the model and of RRT-Connect on the scenes of a split.

    Args:
        scenes: ``scenes`` of the metrics of a run of
            ``scripts/evaluate_model.py``.
        rrt_solved: Whether RRT-Connect solved each scene, by scene seed.
        first_scene_seed: The first scene seed of the split.

    Returns:
        The number of scenes, the seeds of those where the expert found no
        path and of those of them that RRT-Connect solved, with their counts;
        the cap of the model (the share of the scenes with an expert path) and
        the success rate of RRT-Connect, both over all scenes of the split.

    Raises:
        SummaryError: If the RRT run has no query for a scene of the split.
    """
    count = scenes["of_the_split"]
    split = range(first_scene_seed, first_scene_seed + count)
    missing = [seed for seed in split if seed not in rrt_solved]
    if missing:
        raise SummaryError(f"the RRT run has no query for the scenes {missing}")
    without = [int(seed) for seed in scenes["without_an_expert_path"]]
    if any(seed not in split for seed in without):
        raise SummaryError(f"scenes without an expert path outside the split: {without}")
    solved = [seed for seed in without if rrt_solved[seed]]
    return {
        "scenes": count,
        "without_an_expert_path": len(without),
        "without_an_expert_path_seeds": without,
        "solved_by_rrt_without_an_expert_path": len(solved),
        "solved_by_rrt_without_an_expert_path_seeds": solved,
        "model_cap": (count - len(without)) / count,
        "rrt_success_rate": sum(rrt_solved[seed] for seed in split) / count,
    }


def read_evaluations(
    rrt_run: str, evaluation_runs: Sequence[str], runs_dir: Path, data_dir: Path
) -> dict[str, Any]:
    """Reads model evaluations on one split of one dataset with the RRT run on its scenes.

    Args:
        rrt_run: Folder name of a finished run of ``scripts/evaluate.py``.
        evaluation_runs: Folder names of finished runs of
            ``scripts/evaluate_model.py``, all on the same split of one dataset.
        runs_dir: Directory of all runs.
        data_dir: Directory of all datasets.

    Returns:
        ``rrt_run``, ``evaluation_runs``, ``caps``, ``models`` (one row per
        evaluation run, with its name and git state) and ``summary``.

    Raises:
        SummaryError: If a run cannot be read, the runs are not on the same
            split of one dataset, the RRT run is not a run of RRT-Connect on
            its scenes, a model was judged with another robot or collision
            config than the RRT run, or the runs disagree on the scenes
            without an expert path.
    """
    rrt_dir = runs_dir / rrt_run
    rrt_config = _read_config(rrt_dir)
    rows = []
    datasets = []
    scenes = []
    for name in evaluation_runs:
        run_dir = runs_dir / name
        metrics = _read_metrics(run_dir)
        config = _read_config(run_dir)
        for key in SAME_JUDGE:
            if config[key] != rrt_config[key]:
                raise SummaryError(f"{name} has another {key} config than {rrt_run}")
        row = {"evaluation_run": name, **evaluation_row(metrics, config), "git": _git(run_dir)}
        rows.append(row)
        datasets.append(config["dataset"])
        scenes.append(metrics["scenes"])
    keys = ("name", "content_hash", "split", "first_scene_seed", "scene_count")
    if any(
        {key: data[key] for key in keys} != {key: datasets[0][key] for key in keys}
        for data in datasets[1:]
    ):
        raise SummaryError(f"{list(evaluation_runs)} are not on the same split of one dataset")
    if any(
        found["without_an_expert_path"] != scenes[0]["without_an_expert_path"]
        for found in scenes[1:]
    ):
        raise SummaryError(f"{list(evaluation_runs)} disagree on the scenes without a path")
    _check_same_scenes(datasets[0], _read_config(data_dir / datasets[0]["name"]), rrt_config)
    _read_metrics(rrt_dir)  # A finished run only.
    caps = evaluation_caps(scenes[0], rrt_successes(rrt_dir), datasets[0]["first_scene_seed"])
    caps["rrt_git"] = _git(rrt_dir)
    return {
        "rrt_run": rrt_run,
        "evaluation_runs": list(evaluation_runs),
        "caps": caps,
        "models": rows,
        "summary": summarize_setting(rows),
    }


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, e.g. summary_paths")
    parser.add_argument(
        "--setting",
        nargs="+",
        action="append",
        default=[],
        metavar=("NAME", "TUNING_RUN"),
        help="a setting: its name, then the folder names of its tuning runs",
    )
    parser.add_argument(
        "--evaluations",
        nargs="+",
        action="append",
        default=[],
        metavar="ARG",
        help=(
            "NAME RRT_RUN EVALUATION_RUN [EVALUATION_RUN ...]: model evaluations on one "
            "dataset split: a name, the RRT-Connect run on its scenes, then the folder "
            "names of the runs of scripts/evaluate_model.py"
        ),
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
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
        if not args.setting and not args.evaluations:
            raise SummaryError("give at least one --setting or --evaluations")
        names = [name for name, *_ in args.setting + args.evaluations]
        if any(not runs for _, *runs in args.setting):
            raise SummaryError("every --setting needs a name and at least one tuning run")
        if any(not runs[1:] for _, *runs in args.evaluations):
            raise SummaryError("every --evaluations needs a name, an RRT run and an evaluation run")
        groups = [runs for _, *runs in args.setting + args.evaluations]
        if any(len(set(runs)) != len(runs) for runs in groups):
            raise SummaryError("a run is named twice in one --setting or --evaluations")
        if len(set(names)) != len(names):
            raise SummaryError(f"the names of the settings must differ, got {names}")
        settings = {name: read_setting(runs, args.runs_dir) for name, *runs in args.setting}
        evaluations = {
            name: read_evaluations(rrt, runs, args.runs_dir, args.data_dir)
            for name, rrt, *runs in args.evaluations
        }
        config = {
            "script": Path(__file__).name,
            "settings": {name: runs for name, *runs in args.setting},
            "evaluations": {
                name: {"rrt_run": rrt, "evaluation_runs": runs}
                for name, rrt, *runs in args.evaluations
            },
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    except (KeyError, RunError, SummaryError) as err:
        logger.error("error: %s", err if not isinstance(err, KeyError) else f"missing {err}")
        return 1
    write_json(run_dir / METRICS_FILE, {"settings": settings, "evaluations": evaluations})
    for name, group in evaluations.items():
        caps = group["caps"]
        logger.info(
            "%s: %d models, any-of-N of all scenes %.3f (spread %.3f); model cap %.3f, "
            "RRT %.3f; %d scenes without an expert path, %d of them solved by RRT",
            name,
            len(group["models"]),
            group["summary"]["any_of_n_of_all_scenes"]["mean"],
            group["summary"]["any_of_n_of_all_scenes"]["spread"],
            caps["model_cap"],
            caps["rrt_success_rate"],
            caps["without_an_expert_path"],
            caps["solved_by_rrt_without_an_expert_path"],
        )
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
