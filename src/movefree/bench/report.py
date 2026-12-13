"""The verdicts on the success criteria C1 to C5 from stored runs.

The rules (``docs/decisions/0009-how-results-are-judged.md``):

* every criterion is reported for each of the three model seeds and as their
  mean, and passes only if it passes for all three (C5 aside);
* **C1:** the success rate of MoveFree-IL-Hybrid of each model seed is at least a share
  (99 %) of the mean success rate of RRT-Connect over its planner seeds, on
  the final test set;
* **C2:** the mean of the median planning times of RRT-Connect over its
  planner seeds, divided by the median planning time of MoveFree-IL-Hybrid of each
  model seed, is at least a factor (5); the timed runs are made twice and C2
  passes only if it passes in both;
* **C3:** the success rate of MoveFree-IL with N = 16 of each model seed is at
  least a rate (80 %), with its Wilson interval reported;
* **C4:** the worst CVAE seed beats the best MSE seed, strictly, both in the
  per-sample success rate and in the class coverage;
* **C5:** (a) every run that the report reads traces to its commit, config,
  seed and dataset hash; (b) a reproduction check matches: the same verdicts
  for every query and the same path for every query without a clock cut.

The functions here take plain numbers and records, so that they can be tested
without stored runs; ``scripts/report_final.py`` reads the runs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from movefree.bench.runs import (
    CONFIG_FILE,
    DATASET_VERSION_FILE,
    METRICS_FILE,
    RunError,
    commit_is_ancestor,
    stored_git_state,
)
from movefree.bench.stored import StoredQuery
from movefree.config.evaluation import LEARNED_METHODS
from movefree.config.report import FinalReportConfig
from movefree.learning import rate_with_interval

VERDICT_FIELDS = (
    "success",
    "path_valid",
    "over_time_limit",
    "trajectory_reaches_goal",
    "trajectory_collision_free",
    "trajectory_within_limits",
    "trajectory_valid",
)
"""The verdicts of the judge on a query that a reproduction must repeat."""


class ReportError(ValueError):
    """Raised when the runs of a report do not fit its rules."""


@dataclass(frozen=True)
class Successes:
    """The solved queries of a run among those with a scene."""

    count: int
    total: int

    @property
    def rate(self) -> float:
        """The success rate; NaN without a query."""
        return self.count / self.total if self.total else math.nan


def successes_of(metrics: Mapping[str, Any]) -> Successes:
    """The successes of an evaluation run, from its ``metrics.json``."""
    queries = metrics["queries"]
    return Successes(queries["successes"], queries["count"] - queries["no_scene"])


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values))


def _exactly(value: float) -> Fraction:
    """A threshold of a config as the decimal fraction it is written as (0.99 is 99/100)."""
    return Fraction(str(value))


def verdict_c1(
    hybrid: Sequence[tuple[str, Successes]],
    rrt: Sequence[tuple[str, Successes]],
    share: float,
    confidence: float,
) -> dict[str, Any]:
    """C1: the success rate of MoveFree-IL-Hybrid of every model against that of RRT-Connect.

    The rates are compared as exact fractions of their counts, so that a rate on
    the threshold passes whatever the rounding of floating point.

    Args:
        hybrid: The run of MoveFree-IL-Hybrid of every model, by its name.
        rrt: The run of RRT-Connect of every planner seed, by its name.
        share: Share of the mean success rate of RRT-Connect to reach.
        confidence: Level of the Wilson intervals.
    """
    if not hybrid or not rrt:
        raise ReportError("C1 needs runs of MoveFree-IL-Hybrid and of RRT-Connect")
    reference = sum((Fraction(run.count, run.total) for _, run in rrt), Fraction(0)) / len(rrt)
    if reference == 0:
        raise ReportError("C1: RRT-Connect solved no query, so there is no rate to compare with")
    seeds = [
        {
            "run": name,
            "rate": rate_with_interval(run.count, run.total, confidence),
            "share_of_rrt": run.rate / float(reference),
            "passed": Fraction(run.count, run.total) >= _exactly(share) * reference,
        }
        for name, run in hybrid
    ]
    return {
        "rrt_connect": [{"run": name, "rate": run.rate} for name, run in rrt],
        "rrt_connect_mean_rate": float(reference),
        "required_share": share,
        "seeds": seeds,
        "mean_rate": _mean([run.rate for _, run in hybrid]),
        "passed": all(seed["passed"] for seed in seeds),
    }


def verdict_c2(
    timings: Sequence[tuple[Sequence[tuple[str, float]], Sequence[tuple[str, float]]]],
    speedup: float,
) -> dict[str, Any]:
    """C2: the median planning time of MoveFree-IL-Hybrid against RRT-Connect, in every timing.

    Args:
        timings: For every timed set of runs, the median planning time of
            MoveFree-IL-Hybrid of every model and of RRT-Connect of every planner seed,
            each by the name of its run [s].
        speedup: The factor by which MoveFree-IL-Hybrid must be faster.
    """
    if not timings:
        raise ReportError("C2 needs at least one timing")
    rounds = []
    for hybrid, rrt in timings:
        if not hybrid or not rrt:
            raise ReportError(
                "C2 needs runs of MoveFree-IL-Hybrid and of RRT-Connect in every timing"
            )
        reference = _mean([median for _, median in rrt])
        if any(median <= 0.0 for _, median in hybrid):
            raise ReportError("C2: a median planning time of MoveFree-IL-Hybrid is not positive")
        seeds = [
            {
                "run": name,
                "median_s": median,
                "speedup": reference / median,
                "passed": reference / median >= speedup,
            }
            for name, median in hybrid
        ]
        rounds.append(
            {
                "rrt_connect": [{"run": name, "median_s": median} for name, median in rrt],
                "rrt_connect_mean_median_s": reference,
                "seeds": seeds,
                "mean_speedup": _mean([seed["speedup"] for seed in seeds]),
                "passed": all(seed["passed"] for seed in seeds),
            }
        )
    return {
        "required_speedup": speedup,
        "timings": rounds,
        "passed": all(timing["passed"] for timing in rounds),
    }


def verdict_c3(
    il: Sequence[tuple[str, Successes]], rate: float, confidence: float
) -> dict[str, Any]:
    """C3: the success rate of MoveFree-IL of every model against a rate, as exact fractions."""
    if not il:
        raise ReportError("C3 needs runs of MoveFree-IL")
    seeds = [
        {
            "run": name,
            "rate": rate_with_interval(run.count, run.total, confidence),
            "passed": Fraction(run.count, run.total) >= _exactly(rate),
        }
        for name, run in il
    ]
    return {
        "required_rate": rate,
        "seeds": seeds,
        "mean_rate": _mean([run.rate for _, run in il]),
        "passed": all(seed["passed"] for seed in seeds),
    }


def verdict_c4(
    cvae: Sequence[tuple[str, float, float]], mse: Sequence[tuple[str, float, float]]
) -> dict[str, Any]:
    """C4: the worst CVAE seed against the best MSE seed, strictly, in both rates.

    Args:
        cvae: The per-sample success rate and the class coverage of every
            CVAE seed, by the name of its run.
        mse: The same of every MSE seed.
    """
    if not cvae or not mse:
        raise ReportError("C4 needs runs of the CVAE and of the MSE baseline")
    names = ("per_sample_success", "class_coverage")
    rates = {}
    for index, name in enumerate(names, start=1):
        worst = min(seed[index] for seed in cvae)
        best = max(seed[index] for seed in mse)
        rates[name] = {
            "cvae": [{"run": seed[0], "rate": seed[index]} for seed in cvae],
            "mse": [{"run": seed[0], "rate": seed[index]} for seed in mse],
            "cvae_mean": _mean([seed[index] for seed in cvae]),
            "mse_mean": _mean([seed[index] for seed in mse]),
            "worst_cvae": worst,
            "best_mse": best,
            "passed": worst > best,
        }
    return {**rates, "passed": all(rates[name]["passed"] for name in names)}


def same_stored(first: StoredQuery, repeat: StoredQuery) -> bool:
    """Whether two stored queries have the same path and the same timed trajectory, bit for bit."""
    if (first.path is None) != (repeat.path is None):
        return False
    if first.path is not None and not np.array_equal(first.path, repeat.path):
        return False
    if (first.trajectory is None) != (repeat.trajectory is None):
        return False
    if first.trajectory is None:
        return True
    one, other = first.trajectory, repeat.trajectory
    return (
        one.time_scale == other.time_scale
        and np.array_equal(one.spline.parameters, other.spline.parameters)
        and np.array_equal(one.spline.knots, other.spline.knots)
        and np.array_equal(one.gridpoints, other.gridpoints)
        and np.array_equal(one.path_velocities, other.path_velocities)
    )


def same_bits(first: np.ndarray | None, repeat: np.ndarray | None) -> bool:
    """Whether two arrays are the same bit for bit: dtype, shape and bytes; or both missing.

    Stricter than ``np.array_equal``, which takes ``-0.0`` for ``0.0`` and
    compares values across dtypes.
    """
    if first is None or repeat is None:
        return first is None and repeat is None
    return (
        first.dtype == repeat.dtype
        and first.shape == repeat.shape
        and first.tobytes() == repeat.tobytes()
    )


def same_stored_bits(first: StoredQuery, repeat: StoredQuery) -> bool:
    """Whether two stored queries have the same path and timed trajectory, bit for bit.

    Every array of the path and of the trajectory must pass ``same_bits``,
    and the time scales must have the same bits.
    """
    if not same_bits(first.path, repeat.path):
        return False
    if first.trajectory is None or repeat.trajectory is None:
        return first.trajectory is None and repeat.trajectory is None
    one, other = first.trajectory, repeat.trajectory
    pairs = (
        (one.spline.parameters, other.spline.parameters),
        (one.spline.knots, other.spline.knots),
        (one.gridpoints, other.gridpoints),
        (one.path_velocities, other.path_velocities),
    )
    if np.float64(one.time_scale).tobytes() != np.float64(other.time_scale).tobytes():
        return False
    return all(same_bits(np.asarray(a), np.asarray(b)) for a, b in pairs)


def reproduction(
    first: Sequence[Mapping[str, Any]],
    repeat: Sequence[Mapping[str, Any]],
    first_paths: Mapping[int, StoredQuery],
    repeat_paths: Mapping[int, StoredQuery],
    same: Callable[[StoredQuery, StoredQuery], bool] = same_stored,
) -> dict[str, Any]:
    """C5(b) for one method: a run and its repeat.

    Args:
        first: The query records of the first run (``queries.jsonl``).
        repeat: Those of the repeat.
        first_paths: The stored paths of the first run, by scene seed.
        repeat_paths: Those of the repeat.
        same: Whether two stored queries count as the same path:
            ``same_stored`` (equal values, the check of the final report) or
            ``same_stored_bits`` (the same bits).

    Returns:
        The queries compared, those whose verdicts differ, those cut by the
        clock in either run, those without a cut whose path or trajectory
        differs, and whether the check passed: no verdict differs and no
        path of a query without a cut.

    Raises:
        ReportError: If the two runs did not ask the same queries.
    """
    by_seed = {record["scene_seed"]: record for record in first}
    again = {record["scene_seed"]: record for record in repeat}
    if len(by_seed) != len(first) or len(again) != len(repeat):
        raise ReportError("a run has two records of one scene")
    if sorted(by_seed) != sorted(again) or sorted(first_paths) != sorted(repeat_paths):
        raise ReportError("a run and its repeat must ask the same queries")
    if sorted(by_seed) != sorted(first_paths):
        raise ReportError("the stored paths of a run must be those of its queries")
    verdicts, cut, paths = [], [], []
    try:
        for seed in sorted(by_seed):
            one, other = by_seed[seed], again[seed]
            if any(one[field] != other[field] for field in VERDICT_FIELDS):
                verdicts.append(seed)
            if one["clock_cut"] or other["clock_cut"]:
                cut.append(seed)
            elif not same(first_paths[seed], repeat_paths[seed]):
                paths.append(seed)
    except KeyError as err:
        raise ReportError(f"a record of a reproduction run has no {err}") from err
    return {
        "queries": len(by_seed),
        "verdicts_differ": verdicts,
        "clock_cut": cut,
        "paths_differ_without_a_cut": paths,
        "passed": not verdicts and not paths,
    }


def trace_run(run_dir: Path, runs_dir: Path, repo_root: Path) -> dict[str, Any]:
    """C5 (a) for one run: its commit, config, seed and dataset hash.

    A run traces if it is finished (``metrics.json``), its config is
    readable, it was made from a clean work tree at a commit that the
    repository holds, it names its seed, and, where it uses a model or a
    dataset, the content hash of the dataset is stored: with the run for
    ``scripts/evaluate_model.py``, with the training run of its model for the
    learned methods of ``scripts/evaluate.py`` and for
    ``scripts/measure_inference.py``. A run of RRT-Connect uses no dataset; its
    scenes are those of the scene config that its config stores.

    Args:
        run_dir: Folder of the run.
        runs_dir: Folder of all runs, where a training run named by its
            folder name is found.
        repo_root: Root of the repository; a training run named by a path
            relative to it is found there.

    Returns:
        The run, its script, commit, seed, model seed, dataset hash, the
        problems found and whether it traced (no problem).
    """
    record: dict[str, Any] = {"run": Path(run_dir).name}
    problems: list[str] = []
    if not (Path(run_dir) / METRICS_FILE).is_file():
        problems.append(f"not finished: no {METRICS_FILE}")
    try:
        config = yaml.safe_load((Path(run_dir) / CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        return record | {"problems": [*problems, f"no readable config: {err}"], "traced": False}
    if not isinstance(config, dict):
        return record | {"problems": [*problems, "the config is not a mapping"], "traced": False}
    record["script"] = config.get("script")
    try:
        git = stored_git_state(Path(run_dir))
        record["commit"] = git.commit
        if git.modified:
            problems.append("made from a modified work tree")
        if not commit_is_ancestor(repo_root, git.commit):
            problems.append(f"the commit {git.commit} is not in the history of HEAD")
    except RunError as err:
        problems.append(str(err))
    training_run = None
    try:
        if record["script"] == "evaluate.py":
            record["seed"] = config["evaluation"]["planner_seed"]
            if config["method"] in LEARNED_METHODS:
                training_run = repo_root / config["planner"]["training_run"]
        elif record["script"] == "evaluate_model.py":
            record["seed"] = config["seed"]
            record["dataset_hash"] = config["dataset"]["content_hash"] or None
            training_run = Path(runs_dir) / config["training_run"]
        elif record["script"] == "measure_inference.py":
            record["seed"] = config["candidate_seed"]
            training_run = repo_root / config["training_run"]
        else:
            problems.append(f"runs of {record['script']} are not traced by the report")
    except (KeyError, TypeError) as err:
        problems.append(f"the config does not name {err}")
    traced_scripts = ("evaluate.py", "evaluate_model.py", "measure_inference.py")
    seed = record.get("seed")
    if record.get("script") in traced_scripts and (
        not isinstance(seed, int) or isinstance(seed, bool)
    ):
        problems.append("the config names no seed")
    if training_run is not None:
        model = _trace_training(training_run, repo_root)
        record["model_seed"] = model["seed"]
        record["model_dataset_hash"] = model["dataset_hash"]
        problems.extend(model["problems"])
    if record.get("script") == "evaluate_model.py":
        # Only evaluate_model.py stores the model as a mapping; the other scripts name it.
        model_data = config.get("model")
        trained_on = model_data.get("trained_on") if isinstance(model_data, dict) else None
        hash_trained_on = trained_on.get("content_hash") if isinstance(trained_on, dict) else None
        if training_run is not None and hash_trained_on != record.get("model_dataset_hash"):
            problems.append(
                "the model of the run was trained on another dataset than its run names"
            )
    if record.get("script") == "evaluate_model.py" and not record.get("dataset_hash"):
        problems.append("the config names no dataset hash")
    return record | {"problems": problems, "traced": not problems}


def _trace_training(run_dir: Path, repo_root: Path) -> dict[str, Any]:
    """The seed and the dataset hash of a training run, with what is missing."""
    problems = []
    seed = dataset_hash = None
    if not (run_dir / METRICS_FILE).is_file():
        problems.append(f"the training run {run_dir.name} is not finished: no {METRICS_FILE}")
    try:
        git = stored_git_state(run_dir)
        if git.modified:
            problems.append(f"the training run {run_dir.name} was made from a modified work tree")
        if not commit_is_ancestor(repo_root, git.commit):
            problems.append(f"the commit of the training run {run_dir.name} is not in the history")
    except RunError as err:
        problems.append(str(err))
    try:
        config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        seed = config["training"]["seed"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as err:
        problems.append(f"the training run {run_dir.name} names no seed: {err}")
    else:
        if not isinstance(seed, int) or isinstance(seed, bool):
            problems.append(f"the training run {run_dir.name} names no seed: {seed!r}")
            seed = None
    try:
        lines = (run_dir / DATASET_VERSION_FILE).read_text(encoding="utf-8").split()
    except OSError as err:
        problems.append(f"the training run {run_dir.name} names no dataset: {err}")
    else:
        if lines:
            dataset_hash = lines[0]
        else:
            problems.append(f"the training run {run_dir.name} names no dataset: empty file")
    return {"seed": seed, "dataset_hash": dataset_hash, "problems": problems}


def named_runs(report: FinalReportConfig) -> list[str]:
    """Every run that the report config names, once, in its order.

    Args:
        report: The config of the final report.

    Returns:
        The run folders of every role, in the order of the roles, each once.
    """
    names: list[str] = []
    groups: list[Sequence[str]] = [
        report.final_test.all(),
        report.timing_repeat.all(),
        *(ood.runs.all() for ood in report.ood_sets),
        report.c4_cvae,
        report.c4_mse,
        report.coverage,
        *((pair.first, pair.repeat) for pair in report.reproduction),
        *(ablation.runs for ablation in report.ablations),
        report.inference,
    ]
    for group in groups:
        names.extend(name for name in group if name not in names)
    return names
