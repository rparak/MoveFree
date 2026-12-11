"""The final report: the verdicts on C1 to C5 and the tables of phase 5, from stored runs.

Reads a report config (``configs/report/*.yaml``, ``FinalReportConfig``) that
names the run folders of phase 5 by their role and says what every role
expects, checks every run against its role, and computes the verdicts by
``movefree.bench.report`` and the rules of the owner (``docs/DECISIONS.md``,
2026-12-08):

* **C1, C2, C3** from the runs of ``scripts/evaluate.py`` on the final test set:
  RRT-Connect with one run per setting of its planner seeds, pure IL and
  IL-Hybrid with the settings of the roles and one run per model; C2 from
  these runs and from their repeat;
* **C4** from the runs of ``scripts/evaluate_model.py`` of the CVAE and of the
  MSE models on the test split, with the N of C4;
* **C5** (a) from every run that the config names, (b) from one reproduction
  pair per method.

A criterion is reported as complete only when all of its runs are there; until
then it is incomplete and cannot pass, so that a report written after the
first chain shows no premature verdict. The checks refuse a run that does not
fit its role before anything is written:

* a run of ``evaluate.py`` must be of its method, must have measured the scenes
  of the evaluation config of its set with its judge (robot, scenes, collision
  checker, post-processing, scene seeds, warm-up and tolerances), must be of a
  setting of its role and of a model of the roles, each at most once, and must
  have measured what they stand for in the evaluation config: the planner
  config with the N and repair budget of the setting and the training run of
  the model, and the planner seed of the setting;
* the repeat of the timed runs must measure the settings, models, planners,
  planner seeds, scenes and judge of the first runs, in other run folders;
* a run of C4 or of the coverage must be of ``evaluate_model.py`` on the split
  of the roles with its N, with a model of the right kind, and judge the
  training run of a model of its role in the final test, each once, on the
  dataset that the model was trained on, all on one dataset;
* a run of the inference timing must time the setting of pure IL or of
  IL-Hybrid of the roles with a model of the roles, on the final test;
* a reproduction pair must be two runs of its method of the settings and the
  model of the roles on the reproduction set of the roles, with the number of
  scenes of the roles, measuring the same, from one commit.

The run of this script holds the report config, the git commit, the
environment, ``report.md`` (the verdicts and the tables to read) and, last,
``metrics.json``: the verdicts, the traceability of every run, the reproduction
checks and the rows of every table.

Usage:
    python scripts/report_final.py --config configs/report/final.yaml --name final_report
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from movefree.bench.report import (
    ReportError,
    reproduction,
    successes_of,
    trace_run,
    verdict_c1,
    verdict_c2,
    verdict_c3,
    verdict_c4,
)
from movefree.bench.runs import (
    CONFIG_FILE,
    METRICS_FILE,
    RunError,
    create_run,
    stored_git_state,
    write_json,
)
from movefree.bench.stored import PATHS_FILE, StoredPathsError, read_paths
from movefree.config import (
    CollisionConfig,
    EvaluationConfig,
    FinalReportConfig,
    ILHybridPlannerConfig,
    ILPlannerConfig,
    MethodRuns,
    PostProcessingConfig,
    RobotConfig,
    RolesConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    display_name,
    load_config,
    to_data,
)
from movefree.config.evaluation import LEARNED_METHODS
from movefree.learning import rate_with_interval

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
QUERIES_FILE = "queries.jsonl"
REPORT_FILE = "report.md"
METHOD_ORDER = ("rrt_connect", "il", "il_hybrid")
# What a setting of a run replaces in its evaluation config, and the lists of the
# config that grow as runs are added; the rest must be the config of its set.
_PER_RUN = ("method", "planner", "planner_seed", "settings", "models")
_JUDGE = ("robot", "scenes", "collision", "postprocessing")
# The schema of the planner config of every method.
PLANNER_SCHEMAS = {
    "rrt_connect": RRTConnectPlannerConfig,
    "il": ILPlannerConfig,
    "il_hybrid": ILHybridPlannerConfig,
}
logger = logging.getLogger("report_final")

Run = tuple[str, dict[str, Any], dict[str, Any]]


def _read(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The config and the metrics of a finished run."""
    try:
        config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, ValueError) as err:
        raise ReportError(f"cannot read the run {run_dir.name}: {err}") from err
    if not isinstance(config, dict) or not isinstance(metrics, dict):
        raise ReportError(f"{run_dir.name} is not a finished run")
    return config, metrics


def expected_set(evaluation_file: Path) -> dict[str, Any]:
    """What every run of a scene set must have stored: the evaluation config and its judge.

    Args:
        evaluation_file: The evaluation config of the set, relative to ``configs/``.

    Returns:
        The evaluation config without what a run replaces, and the robot,
        scene, collision and post-processing configs, as plain data; with the
        planner seed, the settings and the models of the config.
    """
    evaluation = load_config(CONFIGS_DIR / evaluation_file, EvaluationConfig)
    return {
        "file": str(evaluation_file),
        "evaluation": _common(to_data(evaluation)),
        "planner_seed": evaluation.planner_seed,
        "settings": {setting.name: setting for setting in evaluation.settings},
        "models": {model.name: model for model in evaluation.models},
        "robot": to_data(load_config(CONFIGS_DIR / evaluation.robot, RobotConfig)),
        "scenes": to_data(load_config(CONFIGS_DIR / evaluation.scenes, SceneConfig)),
        "collision": to_data(load_config(CONFIGS_DIR / evaluation.collision, CollisionConfig)),
        "postprocessing": to_data(
            load_config(CONFIGS_DIR / evaluation.postprocessing, PostProcessingConfig)
        ),
    }


def _common(evaluation: dict[str, Any]) -> dict[str, Any]:
    """A stored evaluation config without what a run replaces."""
    return {key: value for key, value in evaluation.items() if key not in _PER_RUN}


def expected_run(
    expected: dict[str, Any], setting_name: str | None, model_name: str | None
) -> dict[str, Any]:
    """What a run of evaluate.py of a setting and a model of a set must have stored.

    The planner config is built as ``scripts/evaluate.py`` builds it: the
    config file of the setting with the N and the repair budget of the setting
    and the training run of the model.

    Args:
        expected: The set (``expected_set``).
        setting_name: The setting of the run.
        model_name: Its model; None for RRT-Connect.

    Returns:
        The method, the planner config file, the planner seed and the planner
        config as plain data.

    Raises:
        ReportError: If the set has no such setting or model, or the method
            of the setting and the model do not go together.
    """
    setting = expected["settings"].get(setting_name)
    if setting is None:
        raise ReportError(f"{expected['file']} has no setting {setting_name}")
    if (setting.method in LEARNED_METHODS) != (model_name is not None):
        raise ReportError(f"the setting {setting_name} does not go with the model {model_name}")
    planner = load_config(CONFIGS_DIR / setting.planner, PLANNER_SCHEMAS[setting.method])
    changes: dict[str, Any] = {}
    if setting.candidates is not None:
        changes["candidates"] = setting.candidates
    if setting.repair_budget is not None:
        changes["repair_budget"] = setting.repair_budget
    if model_name is not None:
        model = expected["models"].get(model_name)
        if model is None:
            raise ReportError(f"{expected['file']} has no model {model_name}")
        changes["training_run"] = model.training_run
    seed = expected["planner_seed"] if setting.planner_seed is None else setting.planner_seed
    return {
        "method": setting.method,
        "planner_file": str(setting.planner),
        "planner_seed": seed,
        "planner": to_data(dataclasses.replace(planner, **changes)),
    }


def check_run(name: str, config: dict[str, Any], expected: dict[str, Any], role: str) -> None:
    """A run of evaluate.py measured the scenes of its set with its judge, and its setting.

    Raises:
        ReportError: If the run measured other scenes, with another judge, or
            another planner, planner seed or model than its setting and model
            in the set stand for.
    """
    if config.get("script") != "evaluate.py":
        raise ReportError(f"{role}: {name} is not a run of evaluate.py")
    if _common(config["evaluation"]) != expected["evaluation"] or any(
        config[key] != expected[key] for key in _JUDGE
    ):
        raise ReportError(
            f"{role}: {name} did not measure the scenes of {expected['file']} with its judge"
        )
    want = expected_run(expected, config.get("setting"), config.get("model"))
    stored = config["evaluation"]
    if (
        config["method"] != want["method"]
        or stored["method"] != want["method"]
        or stored["planner"] != want["planner_file"]
        or stored["planner_seed"] != want["planner_seed"]
        or config["planner"] != want["planner"]
    ):
        raise ReportError(
            f"{role}: {name} did not measure the setting {config.get('setting')} with the "
            f"model {config.get('model')} of {expected['file']}"
        )


def read_set(
    runs: MethodRuns, expected: dict[str, Any], roles: RolesConfig, runs_dir: Path, role: str
) -> dict[str, list[Run]]:
    """Reads the runs of the methods on one scene set and checks them against their roles.

    Args:
        runs: The run folders by method.
        expected: What the runs of the set must have stored (``expected_set``).
        roles: What the runs of every role must be.
        runs_dir: Folder of all runs.
        role: Name of the set, for the messages.

    Returns:
        By method, the name, config and metrics of every run: RRT-Connect in
        the order of its settings in the roles, the learned methods in the
        order of the models.

    Raises:
        ReportError: If a run does not fit its role.
    """
    allowed = {"rrt_connect": roles.rrt_connect, "il": (roles.il,), "il_hybrid": (roles.il_hybrid,)}
    read: dict[str, list[Run]] = {}
    for method in METHOD_ORDER:
        found = []
        for name in getattr(runs, method):
            config, metrics = _read(runs_dir / name)
            if config.get("script") != "evaluate.py" or config.get("method") != method:
                raise ReportError(f"{role}: {name} is not a run of {method} by evaluate.py")
            if config.get("setting") not in allowed[method]:
                raise ReportError(
                    f"{role}: {name} is of the setting {config.get('setting')}, not of "
                    f"{list(allowed[method])}"
                )
            if method != "rrt_connect" and config.get("model") not in roles.models:
                raise ReportError(f"{role}: {name} is of the model {config.get('model')}")
            check_run(name, config, expected, role)
            found.append((name, config, metrics))
        key = "setting" if method == "rrt_connect" else "model"
        order = roles.rrt_connect if method == "rrt_connect" else roles.models
        keys = [config[key] for _, config, _ in found]
        if len(set(keys)) != len(keys):
            raise ReportError(f"{role}: the runs of {method} repeat a {key}: {keys}")
        read[method] = sorted(found, key=lambda run: order.index(run[1][key]))
    return read


def _complete(runs: Sequence[Run], key: str, wanted: Sequence[str]) -> bool:
    return [config[key] for _, config, _ in runs] == list(wanted)


def _missing(**parts: Sequence[str]) -> dict[str, Any]:
    """The verdict of a criterion whose runs are not all there yet."""
    return {"measured": False, "incomplete": True, "needs": dict(parts), "passed": False}


def _successes(runs: Sequence[Run]) -> list:
    named = []
    for name, _, metrics in runs:
        successes = successes_of(metrics)
        if successes.total == 0:
            raise ReportError(f"{name} has no query with a scene")
        named.append((name, successes))
    return named


def _medians(runs: Sequence[Run]) -> list[tuple[str, float]]:
    medians = []
    for name, _, metrics in runs:
        planning = metrics.get("planning_time_s")
        if planning is None:
            raise ReportError(f"{name} has no timed query")
        medians.append((name, planning["median"]))
    return medians


def _identity(config: dict[str, Any]) -> tuple[Any, ...]:
    """What a run measured: its setting and model, planner, planner seed, scenes and judge.

    Not the lists of settings and models of its evaluation config, which grow
    as runs are added.
    """
    evaluation = config["evaluation"]
    return (
        config["method"],
        config["setting"],
        config["model"],
        config["planner"],
        evaluation["planner_seed"],
        _common(evaluation),
        *(config[key] for key in _JUDGE),
    )


def _training_scene_fraction(config: dict[str, Any]) -> float | None:
    """The share of the training scenes of the model of a learned run, from its training run."""
    return _of_training_run(config, ("data", "train_scene_fraction"))


def _model_kind(config: dict[str, Any]) -> str | None:
    """The kind of the model of a learned run (``mse`` or ``cvae``), from its training run."""
    return _of_training_run(config, ("model",))


def _of_training_run(config: dict[str, Any], keys: tuple[str, ...]) -> Any:  # noqa: ANN401
    """A value of the training config of the model of a learned run; ``None`` for RRT-Connect."""
    training_run = (config.get("planner") or {}).get("training_run")
    if training_run is None:
        return None
    try:
        text = (REPO_ROOT / training_run / CONFIG_FILE).read_text(encoding="utf-8")
        value = yaml.safe_load(text)["training"]
        for key in keys:
            value = value[key]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as err:
        raise ReportError(f"cannot read the training run {training_run}: {err}") from err
    return value


def evaluation_row(
    name: str, config: dict[str, Any], metrics: dict[str, Any], level: float
) -> dict[str, Any]:
    """One row of the tables: what an evaluation run measured, with what it was."""
    queries = metrics["queries"]
    total = queries["count"] - queries["no_scene"]
    if total == 0:
        raise ReportError(f"{name} has no query with a scene")
    repairs = metrics.get("repairs")
    planner = config.get("planner") or {}

    def statistic(key: str, value: str) -> float | None:
        values = metrics.get(key)
        return None if values is None else values[value]

    return {
        "run": name,
        "method": config["method"],
        "setting": config.get("setting"),
        "model": config.get("model"),
        "model_kind": _model_kind(config),
        "planner_seed": config["evaluation"]["planner_seed"],
        "candidates": planner.get("candidates"),
        "repair_budget": planner.get("repair_budget"),
        "training_scene_fraction": _training_scene_fraction(config),
        "success": rate_with_interval(queries["successes"], total, level),
        "errors": queries["errors"],
        "over_time_limit": queries["over_time_limit"],
        "clock_cut": queries.get("clock_cut"),
        "planning_time_s": metrics["planning_time_s"],
        "step_time_s": metrics["step_time_s"],
        "postprocessing_median_s": statistic("postprocessing_time_s", "median"),
        "path_length_median_rad": statistic("path_length_rad", "median"),
        "duration_median_s": statistic("trajectory_duration_s", "median"),
        "path_min_clearance_m": statistic("path_min_clearance_m", "min"),
        "trajectories": {
            key: metrics["trajectories"][key] for key in ("count", "valid", "slowed_down")
        },
        "repairs": None
        if repairs is None
        else {
            key: repairs[key]
            for key in ("by_stage", "repair_share", "fallback_share", "fallback_successes")
        },
        "load_average": metrics.get("load_average"),
        "max_load": config.get("max_load"),
    }


def _rows(read: dict[str, list[Run]], level: float) -> list[dict[str, Any]]:
    return [
        evaluation_row(name, config, metrics, level)
        for method in METHOD_ORDER
        for name, config, metrics in read[method]
    ]


def read_model_runs(
    names: Sequence[str],
    runs_dir: Path,
    roles: RolesConfig,
    expected: dict[str, Any],
    models: Sequence[str],
    samples: int,
    kind: str,
    role: str,
) -> list[Run]:
    """Reads runs of evaluate_model.py and checks them against their role.

    Each must be on the split of the roles with N samples, of a model of the
    kind, and judge the training run of one of the models of the role in the
    final test, each at most once, on the dataset that the model was trained on.

    Args:
        names: The run folders.
        runs_dir: Folder of all runs.
        roles: What the runs of every role must be.
        expected: The final test set (``expected_set``), whose models name
            their training runs.
        models: The models of the role.
        samples: N of the role.
        kind: The kind of the models, ``cvae`` or ``mse``.
        role: Name of the role, for the messages.

    Returns:
        The name, config and metrics of every run, in the order of the models.
    """
    training_runs = {}
    for model in models:
        if model not in expected["models"]:
            raise ReportError(f"{role}: {expected['file']} has no model {model}")
        training_runs[Path(expected["models"][model].training_run).name] = model
    found = []
    for name in names:
        config, metrics = _read(runs_dir / name)
        if config.get("script") != "evaluate_model.py":
            raise ReportError(f"{role}: {name} is not a run of evaluate_model.py")
        if config["dataset"]["split"] != roles.split or config["samples"] != samples:
            raise ReportError(
                f"{role}: {name} is not on the {roles.split} split with N = {samples}"
            )
        if config["training"]["model"] != kind:
            raise ReportError(f"{role}: {name} is of a {config['training']['model']} model")
        # The test split of the dataset the model was trained on, not one of another set.
        if config["dataset"]["content_hash"] != config["model"]["trained_on"]["content_hash"]:
            raise ReportError(
                f"{role}: {name} judged its model on another dataset than it was trained on"
            )
        model = training_runs.get(config["training_run"])
        if model is None:
            raise ReportError(
                f"{role}: {name} judged {config['training_run']}, not a model of {list(models)}"
            )
        found.append((model, (name, config, metrics)))
    judged = [model for model, _ in found]
    if len(set(judged)) != len(judged):
        raise ReportError(f"{role}: a model is judged twice: {judged}")
    return [run for _, run in sorted(found, key=lambda item: list(models).index(item[0]))]


def _judged_rates(runs: Sequence[Run]) -> list[tuple[str, float, float]]:
    rates = []
    for name, _, metrics in runs:
        judged = metrics["judged_scenes"]
        rates.append((name, judged["per_sample_success"]["rate"], judged["class_coverage"]["rate"]))
    return rates


def criteria(report: FinalReportConfig, runs_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The verdicts on C1 to C4 and the tables of the runs, with every role checked.

    Returns:
        The verdicts by criterion (incomplete without all their runs) and the
        rows of every table.
    """
    roles = report.roles
    level = report.criteria.confidence_level
    verdicts: dict[str, Any] = {}
    tables: dict[str, Any] = {}
    final = expected_set(roles.final_test)
    test = read_set(report.final_test, final, roles, runs_dir, "final_test")
    tables["final_test"] = _rows(test, level)
    rrt_complete = _complete(test["rrt_connect"], "setting", roles.rrt_connect)
    hybrid_complete = _complete(test["il_hybrid"], "model", roles.models)
    if rrt_complete and hybrid_complete:
        verdicts["C1"] = verdict_c1(
            _successes(test["il_hybrid"]),
            _successes(test["rrt_connect"]),
            report.criteria.c1_share,
            level,
        )
    else:
        verdicts["C1"] = _missing(rrt_connect=roles.rrt_connect, il_hybrid=roles.models)
    repeat = read_set(report.timing_repeat, final, roles, runs_dir, "timing_repeat")
    if repeat["il"]:
        raise ReportError("the repeat of the timed runs holds no run of pure IL")
    if any(repeat.values()):
        tables["timing_repeat"] = _rows(repeat, level)
    repeat_complete = _complete(repeat["rrt_connect"], "setting", roles.rrt_connect) and (
        _complete(repeat["il_hybrid"], "model", roles.models)
    )
    # Every run of both is checked against its setting and model, so a complete repeat
    # measures what the first runs did.
    if rrt_complete and hybrid_complete and repeat_complete:
        timings = [
            (_medians(runs["il_hybrid"]), _medians(runs["rrt_connect"])) for runs in (test, repeat)
        ]
        verdicts["C2"] = verdict_c2(timings, report.criteria.c2_speedup)
    else:
        verdicts["C2"] = _missing(
            rrt_connect=roles.rrt_connect, il_hybrid=roles.models, timings=["first", "repeat"]
        )
    if _complete(test["il"], "model", roles.models):
        verdicts["C3"] = verdict_c3(_successes(test["il"]), report.criteria.c3_rate, level)
    else:
        verdicts["C3"] = _missing(il=roles.models)
    cvae = read_model_runs(
        report.c4_cvae, runs_dir, roles, final, roles.models, roles.c4_samples, "cvae", "C4"
    )
    mse = read_model_runs(
        report.c4_mse, runs_dir, roles, final, roles.mse_models, roles.c4_samples, "mse", "C4"
    )
    coverage = read_model_runs(
        report.coverage,
        runs_dir,
        roles,
        final,
        roles.models,
        roles.coverage_samples,
        "cvae",
        "coverage",
    )
    datasets = {
        (config["dataset"]["name"], config["dataset"]["content_hash"])
        for _, config, _ in [*cvae, *mse, *coverage]
    }
    if len(datasets) > 1:
        raise ReportError(
            f"C4 and coverage: the runs judged the models on different datasets: {datasets}"
        )
    if len(cvae) == len(roles.models) and len(mse) == len(roles.mse_models):
        verdicts["C4"] = verdict_c4(_judged_rates(cvae), _judged_rates(mse))
    else:
        verdicts["C4"] = _missing(cvae=roles.models, mse=roles.mse_models)
    tables["coverage"] = [
        {
            "run": name,
            "training_run": config["training_run"],
            "samples": config["samples"],
            "class_coverage": metrics["judged_scenes"]["class_coverage"],
        }
        for name, config, metrics in coverage
    ]
    for ood in report.ood_sets:
        read = read_set(ood.runs, expected_set(ood.evaluation), roles, runs_dir, ood.name)
        tables[ood.name] = _rows(read, level)
    for ablation in report.ablations:
        rows = []
        for name in ablation.runs:
            config, metrics = _read(runs_dir / name)
            check_run(name, config, final, ablation.name)
            rows.append(evaluation_row(name, config, metrics, level))
        tables[ablation.name] = rows
    tables["inference"] = inference_rows(report.inference, runs_dir, roles, final)
    return verdicts, tables


def inference_rows(
    names: Sequence[str], runs_dir: Path, roles: RolesConfig, expected: dict[str, Any]
) -> list[dict[str, Any]]:
    """The timing of the inference of every named run of measure_inference.py.

    Each must time the setting of pure IL or of IL-Hybrid of the roles with a
    model of the roles, on the scenes of the final test, with the N and the
    planner seed of its setting and the training run of its model.
    """
    rows = []
    for name in names:
        config, metrics = _read(runs_dir / name)
        if config.get("script") != "measure_inference.py":
            raise ReportError(f"inference: {name} is not a run of measure_inference.py")
        setting, model = config.get("setting"), config.get("model")
        if setting not in (roles.il, roles.il_hybrid) or model not in roles.models:
            raise ReportError(f"inference: {name} timed {setting} with {model}")
        expected_setting = expected["settings"].get(setting)
        expected_model = expected["models"].get(model)
        if (
            expected_setting is None
            or expected_model is None
            or _common(config["evaluation"]) != expected["evaluation"]
            or config["samples"] != expected_setting.candidates
            or config["planner_seed"]
            != (
                expected["planner_seed"]
                if expected_setting.planner_seed is None
                else expected_setting.planner_seed
            )
            or config["training_run"] != str(expected_model.training_run)
        ):
            raise ReportError(
                f"inference: {name} did not time {setting} with {model} of {expected['file']}"
            )
        rows.append(
            {
                "run": name,
                "setting": config["setting"],
                "model": config["model"],
                "samples": config["samples"],
                "devices": metrics["devices"],
                "load_average": metrics["load_average"],
            }
        )
    return rows


def reproductions(report: FinalReportConfig, runs_dir: Path) -> list[dict[str, Any]]:
    """C5 (b): every reproduction pair compared query by query."""
    roles = report.roles
    if not report.reproduction:
        return []
    expected = expected_set(roles.reproduction)
    settings = {
        "rrt_connect": roles.rrt_connect,
        "il": (roles.il,),
        "il_hybrid": (roles.il_hybrid,),
    }
    checks = []
    for pair in report.reproduction:
        configs = {}
        for name in (pair.first, pair.repeat):
            config, _ = _read(runs_dir / name)
            if config.get("script") != "evaluate.py" or config.get("method") != pair.method:
                raise ReportError(f"C5: {name} is not a run of {pair.method} by evaluate.py")
            if config.get("setting") not in settings[pair.method] or (
                pair.method != "rrt_connect" and config.get("model") not in roles.models
            ):
                raise ReportError(
                    f"C5: {name} is of the setting {config.get('setting')} and the model "
                    f"{config.get('model')}, not of the roles"
                )
            check_run(name, config, expected, "C5")
            if config["evaluation"]["scene_count"] != roles.reproduction_scenes:
                raise ReportError(
                    f"C5: {name} has {config['evaluation']['scene_count']} scenes, not "
                    f"{roles.reproduction_scenes}"
                )
            configs[name] = config
        if _identity(configs[pair.first]) != _identity(configs[pair.repeat]):
            raise ReportError(f"C5: {pair.first} and {pair.repeat} measured different things")
        stored = {}
        for name in (pair.first, pair.repeat):
            try:
                lines = (runs_dir / name / QUERIES_FILE).read_text(encoding="utf-8").splitlines()
                records = [json.loads(line) for line in lines if line.strip()]
                paths = read_paths(runs_dir / name / PATHS_FILE)
                commit = stored_git_state(runs_dir / name).commit
            except (OSError, ValueError, StoredPathsError, RunError) as err:
                raise ReportError(f"C5: cannot read {name}: {err}") from err
            stored[name] = (records, paths, commit)
        (records, paths, commit), (again, again_paths, again_commit) = (
            stored[pair.first],
            stored[pair.repeat],
        )
        check = reproduction(records, again, paths, again_paths)
        check["same_commit"] = commit == again_commit
        check["passed"] = check["passed"] and check["same_commit"]
        checks.append({"method": pair.method, "first": pair.first, "repeat": pair.repeat, **check})
    return checks


def named_runs(report: FinalReportConfig) -> list[str]:
    """Every run that the report config names, once, in its order."""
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


def verdict_c5(traces: list[dict[str, Any]], checks: list[dict[str, Any]]) -> dict[str, Any]:
    """C5: every named run traced, and one reproduction pair per method that matched."""
    traced = all(trace["traced"] for trace in traces)
    if sorted(check["method"] for check in checks) != sorted(METHOD_ORDER):
        return _missing(reproduction=list(METHOD_ORDER)) | {"traced": traced}
    reproduced = all(check["passed"] for check in checks)
    return {"traced": traced, "reproduced": reproduced, "passed": traced and reproduced}


def _state(verdict: dict[str, Any]) -> str:
    if verdict.get("incomplete"):
        return "incomplete"
    return "pass" if verdict["passed"] else "fail"


def markdown(verdicts: dict[str, Any], tables: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    """The verdicts, their numbers per seed and every table as Markdown, for reading.

    The methods have their names for readers (``movefree.config.display_name``).
    """
    lines = ["# Final report", "", "| Criterion | Verdict | Per seed |", "| --- | --- | --- |"]
    lines += [
        f"| {name} | {_state(verdict)} | {_details(name, verdict)} |"
        for name, verdict in verdicts.items()
    ]
    for set_name, rows in tables.items():
        if not rows or "success" not in rows[0]:
            continue
        lines += [
            "",
            f"## {set_name}",
            "",
            "| Run | Method | Setting | Model | Success | Median / p95 planning time [ms] |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            planning = row["planning_time_s"]
            times = (
                "–"
                if planning is None
                else f"{planning['median'] * 1e3:.1f} / {planning['p95'] * 1e3:.1f}"
            )
            method = display_name(row["method"], row.get("model_kind"))
            lines.append(
                f"| {row['run']} | {method} | {row['setting']} | {row['model'] or '–'} | "
                f"{_rate(row['success'])} | {times} |"
            )
    lines += _c4_lines(verdicts.get("C4", {}))
    lines += _coverage_lines(tables.get("coverage", []))
    lines += _reproduction_lines(checks)
    lines += _inference_lines(tables.get("inference", []))
    return "\n".join(lines) + "\n"


def _rate(rate: dict[str, Any]) -> str:
    low, high = rate["interval"]
    return (
        f"{rate['count']}/{rate['total']} ({rate['rate'] * 100:.1f} %, "
        f"{low * 100:.1f}–{high * 100:.1f})"
    )


def _seed(run: str) -> str:
    """The model or planner seed that ends the name of a run, for short labels."""
    return run.rsplit("_", 1)[-1]


def _details(name: str, verdict: dict[str, Any]) -> str:
    """The numbers per seed behind a verdict, in one cell; a dash for an incomplete criterion.

    Raises:
        ReportError: If the verdict of a complete criterion lacks a number.
    """
    if verdict.get("incomplete"):
        return "–"
    try:
        if name == "C1":
            return ", ".join(
                f"{_seed(seed['run'])} {seed['rate']['rate'] * 100:.1f} % "
                f"({seed['share_of_rrt'] * 100:.1f} % of RRT-Connect)"
                for seed in verdict["seeds"]
            )
        if name == "C2":
            return "; ".join(
                ", ".join(
                    f"{_seed(seed['run'])} {seed['speedup']:.2f}x" for seed in timing["seeds"]
                )
                for timing in verdict["timings"]
            )
        if name == "C3":
            return ", ".join(
                f"{_seed(seed['run'])} {seed['rate']['rate'] * 100:.1f} %"
                for seed in verdict["seeds"]
            )
        if name == "C4":
            return "; ".join(
                f"{label}: worst CVAE {verdict[key]['worst_cvae'] * 100:.1f} %, "
                f"best MSE {verdict[key]['best_mse'] * 100:.1f} %"
                for key, label in (
                    ("per_sample_success", "per-sample success"),
                    ("class_coverage", "class coverage"),
                )
            )
        if name == "C5":
            return f"traced: {verdict['traced']}, reproduced: {verdict['reproduced']}"
    except (KeyError, TypeError) as err:
        raise ReportError(f"the verdict of {name} lacks its numbers: {err!r}") from err
    raise ReportError(f"no details for the criterion {name}")


def _c4_lines(verdict: dict[str, Any]) -> list[str]:
    """The table of C4: the rates of every model on the test split; none while incomplete.

    Raises:
        ReportError: If the verdict of a complete C4 lacks a rate.
    """
    if not verdict or verdict.get("incomplete"):
        return []
    try:
        rows = [
            (kind, success["run"], success["rate"], coverage["rate"])
            for kind in ("cvae", "mse")
            for success, coverage in zip(
                verdict["per_sample_success"][kind],
                verdict["class_coverage"][kind],
                strict=True,
            )
        ]
    except (KeyError, TypeError, ValueError) as err:
        raise ReportError(f"the verdict of C4 lacks its rates: {err!r}") from err
    lines = [
        "",
        "## C4: the CVAE and the MSE baseline on the test split",
        "",
        "| Model | Run | Per-sample success | Class coverage |",
        "| --- | --- | --- | --- |",
    ]
    lines += [
        f"| {kind.upper()} | {run} | {success * 100:.1f} % | {coverage * 100:.1f} % |"
        for kind, run, success, coverage in rows
    ]
    return lines


def _coverage_lines(rows: list[dict[str, Any]]) -> list[str]:
    """The table of the coverage of the homotopy classes by the N candidates of the planners."""
    if not rows:
        return []
    lines = [
        "",
        f"## Coverage of the homotopy classes by N = {rows[0]['samples']} candidates",
        "",
        "| Run | Training run | Class coverage |",
        "| --- | --- | --- |",
    ]
    for row in rows:
        coverage = row["class_coverage"]
        low, high = coverage["interval"]
        lines.append(
            f"| {row['run']} | {row['training_run']} | {coverage['rate'] * 100:.1f} % "
            f"({low * 100:.1f}–{high * 100:.1f}, {coverage['scenes']} scenes) |"
        )
    return lines


def _reproduction_lines(checks: list[dict[str, Any]]) -> list[str]:
    """The table of C5 (b): every reproduction pair compared query by query."""
    if not checks:
        return []
    lines = [
        "",
        "## C5 (b): reproduction",
        "",
        "| Method | Run | Repeat | Queries | Verdicts differ | Clock cuts "
        "| Paths differ without a cut | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for check in checks:
        cuts = ", ".join(str(seed) for seed in check["clock_cut"]) or "none"
        # The pairs plan with a model of the roles, a final CVAE.
        kind = None if check["method"] == "rrt_connect" else "cvae"
        lines.append(
            f"| {display_name(check['method'], kind)}"
            f" | {check['first']} | {check['repeat']} | {check['queries']} | "
            f"{len(check['verdicts_differ'])} | {cuts} | "
            f"{len(check['paths_differ_without_a_cut'])} | {check['passed']} |"
        )
    return lines


def _inference_lines(rows: list[dict[str, Any]]) -> list[str]:
    """The table of the timing of the inference, per device."""
    if not rows:
        return []
    lines = [
        "",
        "## Inference of the model",
        "",
        "| Run | Model | N | Device | Median / p95 per call [ms] | Largest difference "
        "from the CPU [rad] |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        for device, timing in row["devices"].items():
            if not timing.get("available"):
                lines.append(
                    f"| {row['run']} | {row['model']} | {row['samples']} | {device} "
                    "| unavailable | – |"
                )
                continue
            times = timing["time_s"]
            difference = timing.get("max_difference_from_cpu_rad")
            lines.append(
                f"| {row['run']} | {row['model']} | {row['samples']} | {device} | "
                f"{times['median'] * 1e3:.3f} / {times['p95'] * 1e3:.3f} | "
                f"{'–' if difference is None else f'{difference:.1e}'} |"
            )
    return lines


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="report config")
    parser.add_argument("--name", required=True, help="name of the run, e.g. final_report")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Writes the final report.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        report = load_config(args.config, FinalReportConfig)
        verdicts, tables = criteria(report, args.runs_dir)
        traces = [
            trace_run(args.runs_dir / name, args.runs_dir, REPO_ROOT) for name in named_runs(report)
        ]
        checks = reproductions(report, args.runs_dir)
        verdicts["C5"] = verdict_c5(traces, checks)
        text = markdown(verdicts, tables, checks)
        metrics = {
            "criteria": verdicts,
            "traceability": traces,
            "reproduction": checks,
            "tables": tables,
        }
        # The metrics must be valid JSON before the run folder is made.
        json.dumps(metrics, allow_nan=False)
        config = {"script": Path(__file__).name, "report": to_data(report)}
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, run and rule errors are ValueErrors; a run that lacks a key is refused too.
    except (OSError, RunError, ValueError, KeyError, TypeError) as err:
        logger.error("error: %s", err)
        return 1
    (run_dir / REPORT_FILE).write_text(text, encoding="utf-8")
    write_json(run_dir / METRICS_FILE, metrics)
    for name, verdict in verdicts.items():
        logger.info("%s: %s", name, _state(verdict))
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
