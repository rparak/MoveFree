"""Compares the quality of the paths of the methods, from the stored runs of a final report.

Reads an analysis config (``configs/analysis/path_quality.yaml``,
``PathQualityConfig``). Its final report names, in its tables, the runs of
``scripts/evaluate.py`` of every scene set. Nothing is planned again: every
number comes from the paths and trajectories that the runs stored
(``paths.npz``), checked against their records (``queries.jsonl``) by
``movefree.bench.quality``.

For every set, the methods are compared on paired queries, the scenes that
every compared method solved:

* **three-way:** RRT-Connect, MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE).
  Model seed s<i> is paired with RRT-Connect of planner seed i, or with the one
  run of RRT-Connect of a set that has one;
* **two-way:** RRT-Connect and MoveFree-IL-Hybrid alone, which keeps the scenes
  that MoveFree-IL fails, split by the stage at which MoveFree-IL-Hybrid ended
  the query: a candidate passed the check, a candidate was repaired, or it fell
  back to RRT-Connect, whose paths those are.

Each comparison reports, per pairing, the number of paired queries and the
median and a high percentile of each number per method, and their mean over the
pairings. The example scenes are chosen by the rule of the config and reported
with the numbers of every method.

The run holds the config, the git commit, the environment, ``quality.jsonl``
(the numbers of every solved query of every run), ``report.md`` (the tables)
and, last, ``metrics.json``.

Usage (one line):
    python scripts/analyze_path_quality.py
        --config configs/analysis/path_quality.yaml --name path_quality
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from movefree.bench.homotopy import Passage, homotopy_class, tool_path
from movefree.bench.quality import (
    METRICS,
    TIMES,
    PathQuality,
    QualityError,
    by_stage,
    compare,
    executed_samples,
    mean_over_pairings,
    path_quality,
    percentile_key,
    scene_of_class,
)
from movefree.bench.report import same_stored_bits
from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, create_run, write_json
from movefree.bench.stored import PATHS_FILE, StoredPathsError, StoredQuery, read_paths
from movefree.config import (
    HYBRID_STAGES,
    CollisionConfig,
    PathQualityConfig,
    RobotConfig,
    SceneConfig,
    display_name,
    from_dict,
    load_config,
    to_data,
)
from movefree.robots import RobotModel
from movefree.scenes import SceneGenerator, build_scene_model

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
QUERIES_FILE = "queries.jsonl"
QUALITY_FILE = "quality.jsonl"
REPORT_FILE = "report.md"
REPORT_SCRIPT = "report_final.py"
EVALUATE_SCRIPT = "evaluate.py"
RRT, IL, HYBRID = "rrt_connect", "il", "il_hybrid"
THREE_WAY = (RRT, IL, HYBRID)
TWO_WAY = (RRT, HYBRID)
# The kind of the models of the learned methods that are compared.
CVAE = "cvae"
# How each number is written in the tables: its unit and its decimals.
UNITS = {
    "duration": "s",
    "tcp_length": "m",
    "joint_length": "rad",
    "waypoints": "",
    "planning_time": "s",
    "postprocessing_time": "s",
    "end_to_end": "s",
}
DECIMALS = {
    "duration": 2,
    "tcp_length": 3,
    "joint_length": 2,
    "waypoints": 0,
    "planning_time": 3,
    "postprocessing_time": 3,
    "end_to_end": 2,
}
TITLES = {
    "duration": "Duration",
    "tcp_length": "TCP length",
    "joint_length": "Joint length",
    "waypoints": "Waypoints",
    "planning_time": "Planning",
    "postprocessing_time": "Post-processing",
    "end_to_end": "End-to-end",
}
STAGE_TITLES = {
    "check": "candidate passed",
    "repair": "repaired",
    "fallback": "fell back (RRT-Connect paths)",
}
# The name of a model of the report, whose number is its seed: s0, s1, ...
MODEL_NAME = re.compile(r"s(0|[1-9][0-9]*)")
logger = logging.getLogger("analyze_path_quality")


class AnalysisError(ValueError):
    """Raised when the runs of the report cannot be compared."""


@dataclasses.dataclass(frozen=True)
class Run:
    """What the analysis reads of one run of ``scripts/evaluate.py``.

    Attributes:
        name: The run folder.
        method: Its method.
        model: Its model, ``None`` for RRT-Connect.
        planner_seed: Its planner seed.
        config: Its stored config.
        records: The record of every query without the warm-up, by scene seed.
        quality: The numbers of every solved query, by scene seed.
        stored: What the run stored of every solved query, by scene seed.
        tool_of: The tool positions of configurations of its robot.
        max_joint_step: The largest joint step between two samples of its judge [rad].
    """

    name: str
    method: str
    model: str | None
    planner_seed: int
    config: dict[str, Any]
    records: dict[int, dict[str, Any]]
    quality: dict[int, PathQuality]
    stored: dict[int, StoredQuery]
    tool_of: Callable[[np.ndarray], np.ndarray]
    max_joint_step: float

    def stages(self) -> dict[int, str]:
        """The stage of every solved query, by scene seed."""
        return {seed: self.records[seed].get("stage") for seed in self.quality}

    def tool(self, seed: int) -> np.ndarray:
        """The tool positions along the executed motion of a solved query [m]."""
        return self.tool_of(executed_samples(self.stored[seed], self.max_joint_step))


def _read_json(path: Path) -> dict[str, Any]:
    """Reads a JSON file that holds an object."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AnalysisError(f"{path} does not hold an object")
    return data


def read_report(runs_dir: Path, report_run: str) -> dict[str, list[dict[str, Any]]]:
    """The tables of a finished run of the final report.

    Args:
        runs_dir: Directory of all runs.
        report_run: Run folder of the report.

    Returns:
        The rows of every table of the report, by the name of the table.

    Raises:
        AnalysisError: If the run is not a finished run of the report.
    """
    report_dir = runs_dir / report_run
    config = yaml.safe_load((report_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("script") != REPORT_SCRIPT:
        raise AnalysisError(f"{report_dir} is not a run of {REPORT_SCRIPT}")
    metrics_file = report_dir / METRICS_FILE
    if not metrics_file.is_file():
        raise AnalysisError(f"{report_dir} is not finished: it has no {METRICS_FILE}")
    tables = _read_json(metrics_file).get("tables")
    if not isinstance(tables, dict):
        raise AnalysisError(f"{report_dir} holds no tables")
    return tables


class ToolPaths:
    """The tool center point along configurations, one robot model per robot config."""

    def __init__(self, root: Path) -> None:
        """Prepares the models.

        Args:
            root: Directory that the MJCF path of a robot config is relative to.
        """
        self._root = root
        self._models: dict[str, Callable[[np.ndarray], np.ndarray]] = {}

    def of(self, robot: Mapping[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
        """The forward kinematics of the tool of a robot config, as a run stored it."""
        key = json.dumps(robot, sort_keys=True)
        if key not in self._models:
            config = from_dict(RobotConfig, dict(robot))
            model = build_scene_model(config, [], self._root)
            binding = RobotModel.from_model(model, config)
            self._models[key] = lambda configurations: tool_path(model, binding, configurations)
        return self._models[key]


def read_run(runs_dir: Path, row: Mapping[str, Any], tools: ToolPaths) -> Run:
    """Reads one run of a table of the report and computes the numbers of its solved queries.

    Args:
        runs_dir: Directory of all runs.
        row: The row of the run in a table of the report.
        tools: The forward kinematics of the robots of the runs.

    Returns:
        The run, with the numbers of every solved query.

    Raises:
        AnalysisError: If the run is not a run of ``scripts/evaluate.py`` of the
            method of its row.
        QualityError: If a stored path does not match its record.
        StoredPathsError: If the stored paths cannot be read.
    """
    name = row["run"]
    run_dir = runs_dir / name
    config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("script") != EVALUATE_SCRIPT:
        raise AnalysisError(f"{run_dir} is not a run of {EVALUATE_SCRIPT}")
    if config.get("method") != row["method"]:
        raise AnalysisError(
            f"{run_dir} is of the method {config.get('method')}, not {row['method']}"
        )
    records = {}
    for line in (run_dir / QUERIES_FILE).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if not record.get("warmup"):
            records[int(record["scene_seed"])] = record
    stored = read_paths(run_dir / PATHS_FILE)
    tool_of = tools.of(config["robot"])
    max_joint_step = from_dict(CollisionConfig, config["collision"]).max_joint_step
    quality, solved = {}, {}
    for seed, record in records.items():
        if not record.get("success"):
            continue
        if seed not in stored:
            raise QualityError(f"{name}: scene {seed} is solved but has no stored path")
        samples = executed_samples(stored[seed], max_joint_step)
        quality[seed] = path_quality(record, stored[seed], samples, tool_of(samples))
        solved[seed] = stored[seed]
    return Run(
        name=name,
        method=row["method"],
        model=row.get("model"),
        planner_seed=int(config["evaluation"]["planner_seed"]),
        config=config,
        records=records,
        quality=quality,
        stored=solved,
        tool_of=tool_of,
        max_joint_step=max_joint_step,
    )


def runs_of_set(
    runs_dir: Path, name: str, rows: Sequence[Mapping[str, Any]], tools: ToolPaths
) -> dict[str, list[Run]]:
    """The runs of one set by method: RRT-Connect by planner seed, the others by model.

    Raises:
        AnalysisError: If the set lacks a method, or a learned method lacks a model of the other.
    """
    by_method: dict[str, list[Run]] = {method: [] for method in THREE_WAY}
    for row in rows:
        if row.get("method") not in by_method:
            raise AnalysisError(f"{name}: a run of an unknown method {row.get('method')}")
        if row["method"] != RRT and row.get("model_kind") != CVAE:
            raise AnalysisError(
                f"{name}: {row['run']} is of a model of the kind {row.get('model_kind')}, "
                f"not {CVAE}"
            )
        logger.info("reading %s", row["run"])
        by_method[row["method"]].append(read_run(runs_dir, row, tools))
    by_method[RRT].sort(key=lambda run: run.planner_seed)
    for method in (IL, HYBRID):
        by_method[method].sort(key=lambda run: model_seed(run.model))
    for method, runs in by_method.items():
        if not runs:
            raise AnalysisError(f"{name}: no run of {method}")
    models = [[run.model for run in by_method[method]] for method in (IL, HYBRID)]
    if models[0] != models[1] or len(set(models[0])) != len(models[0]):
        raise AnalysisError(
            f"{name}: MoveFree-IL has the models {models[0]}, the hybrid {models[1]}"
        )
    return by_method


def model_seed(model: str | None) -> int:
    """The seed of a model of the report, from its name: 2 for ``s2``.

    Raises:
        AnalysisError: If the name is not that of a model seed.
    """
    match = MODEL_NAME.fullmatch(str(model))
    if match is None:
        raise AnalysisError(f"a model of the report is named s<seed>, got {model!r}")
    return int(match.group(1))


def baseline(rrt: Sequence[Run], seed: int) -> Run:
    """The run of RRT-Connect of a planner seed, or the one run of a set that has one.

    Raises:
        AnalysisError: If RRT-Connect has neither a run of the seed nor one run.
    """
    by_seed = {run.planner_seed: run for run in rrt}
    if len(by_seed) == 1:
        return next(iter(by_seed.values()))
    if seed not in by_seed:
        raise AnalysisError(f"RRT-Connect has no run of planner seed {seed}")
    return by_seed[seed]


def pairings(by_method: Mapping[str, Sequence[Run]]) -> list[dict[str, Run]]:
    """The runs that are compared with each other: model seed i with planner seed i.

    A set with one run of RRT-Connect pairs it with every model.

    Raises:
        AnalysisError: If RRT-Connect has neither the planner seed of a model nor one run.
    """
    hybrids = {run.model: run for run in by_method[HYBRID]}
    return [
        {RRT: baseline(by_method[RRT], model_seed(il.model)), IL: il, HYBRID: hybrids[il.model]}
        for il in by_method[IL]
    ]


def _without_seeds(comparison: Mapping[str, Any]) -> dict[str, Any]:
    """A comparison without its list of seeds, which ``quality.jsonl`` holds."""
    return {key: value for key, value in comparison.items() if key != "seeds"}


def compare_set(by_method: Mapping[str, Sequence[Run]], percentile: float) -> dict[str, Any]:
    """The three-way and the two-way comparison of one set, per pairing and their mean."""
    per_pairing = []
    for runs in pairings(by_method):
        three = compare({method: runs[method].quality for method in THREE_WAY}, percentile)
        two = compare({method: runs[method].quality for method in TWO_WAY}, percentile)
        stages = by_stage(
            runs[HYBRID].quality,
            runs[HYBRID].stages(),
            {RRT: runs[RRT].quality},
            two["seeds"],
            percentile,
        )
        # With the same model and seed, a query that MoveFree-IL solves is one that the
        # hybrid ends with the same candidate: the path and the trajectory, bit for bit.
        same = sum(
            same_stored_bits(runs[IL].stored[seed], runs[HYBRID].stored[seed])
            for seed in three["seeds"]
        )
        per_pairing.append(
            {
                "model": runs[IL].model,
                "planner_seed": runs[RRT].planner_seed,
                "runs": {method: run.name for method, run in runs.items()},
                "solved": {method: len(run.quality) for method, run in runs.items()},
                "three_way": _without_seeds(three),
                "hybrid_same_as_il": same,
                "two_way": _without_seeds(two),
                "two_way_by_stage": stages,
            }
        )
    return {
        "pairings": per_pairing,
        "mean": {
            "three_way": mean_over_pairings([pairing["three_way"] for pairing in per_pairing]),
            "two_way": mean_over_pairings([pairing["two_way"] for pairing in per_pairing]),
            "two_way_by_stage": {
                stage: mean_over_pairings(
                    [
                        {
                            "paired": pairing["two_way_by_stage"].get(stage, {}).get("queries", 0),
                            "methods": pairing["two_way_by_stage"].get(stage, {}).get("methods"),
                        }
                        for pairing in per_pairing
                    ]
                )
                for stage in HYBRID_STAGES
                if any(stage in pairing["two_way_by_stage"] for pairing in per_pairing)
            },
        },
    }


def _run_of(runs: Sequence[Run], *, model: str | None = None, seed: int | None = None) -> Run:
    """The run of a model, or of a planner seed, among the runs of one method."""
    found = [
        run
        for run in runs
        if (model is None or run.model == model) and (seed is None or run.planner_seed == seed)
    ]
    if len(found) != 1:
        raise AnalysisError(
            f"expected one run of model {model} and seed {seed}, found {len(found)}"
        )
    return found[0]


def example_runs(by_method: Mapping[str, Sequence[Run]], model: str, seed: int) -> dict[str, Run]:
    """The runs of the example scenes of a set.

    They are those of the model ``model`` and the run of RRT-Connect of the
    planner seed ``seed``, or the one run of RRT-Connect of a set that has one.
    """
    return {
        RRT: baseline(by_method[RRT], seed),
        IL: _run_of(by_method[IL], model=model),
        HYBRID: _run_of(by_method[HYBRID], model=model),
    }


def passages_of(runs: Mapping[str, Run], root: Path) -> Callable[[int], dict[str, str]]:
    """How each run passes the box of a scene, by its seed; the scenes are made once each.

    The scene of a seed is generated again from the stored config of the run of
    RRT-Connect; the report checked that the three runs measured the same scenes.
    """
    config = runs[RRT].config
    generator = SceneGenerator(
        from_dict(RobotConfig, config["robot"]),
        from_dict(SceneConfig, config["scenes"]),
        from_dict(CollisionConfig, config["collision"]),
        root,
    )
    known: dict[int, dict[str, str]] = {}

    def passages(seed: int) -> dict[str, str]:
        if seed not in known:
            scene = generator.generate(seed)
            if len(scene.obstacles) != 1:
                raise AnalysisError(f"scene {seed} has {len(scene.obstacles)} obstacles, not one")
            known[seed] = {
                method: homotopy_class(run.tool(seed), scene.obstacles)[0].value
                for method, run in runs.items()
                if seed in run.quality
            }
        return known[seed]

    return passages


def example_entry(
    runs: Mapping[str, Run], seed: int, table: str, passages: Mapping[str, str] | None
) -> dict[str, Any]:
    """An example scene: its set and seed, and per method its outcome and numbers."""
    methods = {}
    for method, run in runs.items():
        record = run.records[seed]
        quality = run.quality.get(seed)
        methods[method] = {
            "run": run.name,
            "success": bool(record.get("success")),
            "status": record.get("status"),
            "stage": record.get("stage"),
            "planning_time": record.get("planning_time"),
            "passage": None if passages is None else passages.get(method),
            "quality": None if quality is None else dataclasses.asdict(quality),
        }
    return {"table": table, "scene_seed": seed, "methods": methods}


def choose_examples(
    sets: Mapping[str, Mapping[str, Sequence[Run]]], config: PathQualityConfig, root: Path
) -> dict[str, Any]:
    """The example scenes by the rule of the config.

    Raises:
        AnalysisError: If a class or the out-of-distribution scene has no scene.
    """
    rule = config.examples
    runs = example_runs(sets[rule.table], rule.model, rule.planner_seed)
    solved = sorted(set.intersection(*(set(run.quality) for run in runs.values())))
    passages = passages_of(runs, root)
    chosen: dict[str, Any] = {}
    for passage in rule.passages:
        Passage(passage)
        found = scene_of_class(solved, passages, passage, rule.levels)
        if found is None:
            raise AnalysisError(f"no scene of {rule.table} passes the box {passage} at any level")
        seed, level = found
        chosen[passage] = {
            **example_entry(runs, seed, rule.table, passages(seed)),
            "level": level,
            "level_methods": list(rule.levels[level]),
        }
    ood_runs = example_runs(sets[rule.ood_table], rule.model, rule.planner_seed)
    ood = [
        seed
        for seed in sorted(ood_runs[HYBRID].quality)
        if seed in ood_runs[RRT].quality
        and seed not in ood_runs[IL].quality
        and ood_runs[HYBRID].records[seed].get("stage") == rule.ood_stage
    ]
    if not ood:
        raise AnalysisError(f"no scene of {rule.ood_table} fits the rule of the OOD scene")
    ood_passages = passages_of(ood_runs, root)
    chosen[rule.ood_table] = example_entry(ood_runs, ood[0], rule.ood_table, ood_passages(ood[0]))
    return {"rule": to_data(rule), "scenes": chosen}


def quality_lines(sets: Mapping[str, Mapping[str, Sequence[Run]]]) -> list[str]:
    """One JSON line per solved query of every run of every set."""
    lines = []
    for name, by_method in sets.items():
        for runs in by_method.values():
            for run in runs:
                for seed, quality in sorted(run.quality.items()):
                    entry = {
                        "set": name,
                        "run": run.name,
                        "method": run.method,
                        "model": run.model,
                        "planner_seed": run.planner_seed,
                        "scene_seed": seed,
                        "stage": run.records[seed].get("stage"),
                        **dataclasses.asdict(quality),
                        "end_to_end": quality.end_to_end,
                    }
                    lines.append(json.dumps(entry, allow_nan=False))
    return lines


def _name(method: str) -> str:
    """The display name of a compared method."""
    return display_name(method, None if method == RRT else CVAE)


def _number(value: float, metric: str) -> str:
    """A number of a table, with the decimals of its metric."""
    return f"{value:.{DECIMALS[metric]}f}"


def _header(metric: str) -> str:
    """The header of a metric, with its unit."""
    unit = UNITS[metric]
    return TITLES[metric] + (f" [{unit}]" if unit else "")


def statistics_table(methods: Mapping[str, Any], high: str) -> list[str]:
    """A table with a row per method and the median and the high percentile of every metric."""
    if not methods:
        return ["No query was solved by every method."]
    head = ["Method", *(f"{_header(metric)}, median / {high}" for metric in METRICS)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for method, metrics in methods.items():
        cells = [
            " / ".join(_number(metrics[metric][key], metric) for key in ("median", high))
            for metric in METRICS
        ]
        lines.append("| " + " | ".join([_name(method), *cells]) + " |")
    return lines


def end_to_end_table(mean: Mapping[str, Any], high: str) -> list[str]:
    """A table of the end-to-end time of the two-way queries: by stage and in total.

    Each part and the total are statistics of their own over the queries; the
    total is summed per query first, so its median is not the sum of the medians
    of the parts. A row is the mean over the pairings that have its queries, so
    the queries of the stages add up to those of all only when every pairing
    has every stage.
    """
    head = [
        "Stage",
        "Pairings",
        "Queries",
        "Method",
        *(f"{_header(time)}, median / {high}" for time in TIMES),
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    groups = [
        (STAGE_TITLES.get(stage, stage), split) for stage, split in mean["two_way_by_stage"].items()
    ]
    for title, split in [*groups, ("all", mean["two_way"])]:
        for method, numbers in split["methods"].items():
            cells = [
                " / ".join(_number(numbers[time][key], time) for key in ("median", high))
                for time in TIMES
            ]
            row = [title, str(split["pairings"]), f"{split['paired']:.1f}", _name(method), *cells]
            lines.append("| " + " | ".join(row) + " |")
    return lines


def markdown(results: Mapping[str, Any], examples: Mapping[str, Any], percentile: float) -> str:
    """The tables of the analysis, to read."""
    high = percentile_key(percentile)
    lines = [
        "# Path quality of the methods",
        "",
        "From the stored paths and trajectories of the runs of the final report; nothing "
        "was planned again. Paired queries: the scenes that every compared method solved. "
        f"Median / {high}; the mean over the pairings (model seed s<i> with planner seed "
        "p<i>, or with the one RRT-Connect run of a set). MoveFree-IL returns the fixed "
        "number of waypoints of its model by construction; a path that MoveFree-IL-Hybrid "
        "repaired or found by its fallback does not.",
    ]
    for name, result in results.items():
        mean = result["mean"]
        lines += ["", f"## {name}", ""]
        three = mean["three_way"]
        lines += [
            f"Three-way, mean of {three['pairings']} pairings, "
            f"{three['paired']:.1f} paired queries on average:",
            "",
            *statistics_table(three["methods"], high),
            "",
        ]
        two = mean["two_way"]
        lines += [
            f"Two-way, mean of {two['pairings']} pairings, "
            f"{two['paired']:.1f} paired queries on average:",
            "",
            *statistics_table(two["methods"], high),
        ]
        for stage, split in mean["two_way_by_stage"].items():
            lines += [
                "",
                f"Two-way, {STAGE_TITLES.get(stage, stage)}: mean of {split['pairings']} "
                f"pairings, {split['paired']:.1f} queries on average:",
                "",
                *statistics_table(split["methods"], high),
            ]
        if mean["two_way"]["methods"]:
            lines += [
                "",
                "End-to-end time of the two-way queries, from the query to the robot at the "
                "goal: planning + post-processing + duration, summed per query before its "
                "median and its high percentile are taken. The build of the collision model "
                "of the scene is not included, as in the planning time of the benchmark. "
                "Mean of the pairings that have the queries of a row:",
                "",
                *end_to_end_table(mean, high),
            ]
        lines += [
            "",
            "Per pairing:",
            "",
            "| Model | RRT-Connect seed | Three-way queries | Of them, the same path and "
            "trajectory in MoveFree-IL and the hybrid | Two-way queries |",
            "|---|---|---|---|---|",
        ]
        for pairing in result["pairings"]:
            lines.append(
                f"| {pairing['model']} | p{pairing['planner_seed']} | "
                f"{pairing['three_way']['paired']} | {pairing['hybrid_same_as_il']} | "
                f"{pairing['two_way']['paired']} |"
            )
        for pairing in result["pairings"]:
            lines += [
                "",
                f"Two-way by the stage of MoveFree-IL-Hybrid, {pairing['model']} with "
                f"p{pairing['planner_seed']}:",
            ]
            for stage, split in pairing["two_way_by_stage"].items():
                lines += [
                    "",
                    f"{STAGE_TITLES.get(stage, stage)}: {split['queries']} queries",
                    "",
                    *statistics_table(split["methods"], high),
                ]
    lines += ["", "## Example scenes", ""]
    head = [
        "Scene",
        "Method",
        "Passage",
        "Stage",
        _header("planning_time"),
        *(_header(metric) for metric in METRICS),
    ]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for title, scene in examples["scenes"].items():
        for method, entry in scene["methods"].items():
            quality = entry["quality"]
            numbers = (
                [_number(quality[metric], metric) for metric in METRICS]
                if quality
                else ["no path"] * len(METRICS)
            )
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"{title}, {scene['table']} {scene['scene_seed']}",
                        _name(method),
                        entry["passage"] or "",
                        STAGE_TITLES.get(entry["stage"], "") if entry["stage"] else "",
                        _number(entry["planning_time"], "planning_time"),
                        *numbers,
                    ]
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="analysis config")
    parser.add_argument("--name", required=True, help="name of the run, e.g. path_quality")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Writes the analysis of the path quality.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config, PathQualityConfig)
        tables = read_report(args.runs_dir, config.report_run)
        tools = ToolPaths(REPO_ROOT)
        sets = {}
        for name in config.sets:
            if name not in tables or not tables[name]:
                raise AnalysisError(f"the report has no runs in the table {name}")
            sets[name] = runs_of_set(args.runs_dir, name, tables[name], tools)
        results = {
            name: compare_set(by_method, config.percentile) for name, by_method in sets.items()
        }
        examples = choose_examples(sets, config, REPO_ROOT)
        lines = quality_lines(sets)
        text = markdown(results, examples, config.percentile)
        metrics = {
            "report_run": config.report_run,
            "metrics": list(METRICS),
            "percentile": config.percentile,
            "sets": results,
            "examples": examples,
        }
        # The metrics must be valid JSON before the run folder is made.
        json.dumps(metrics, allow_nan=False)
        stored = {"script": Path(__file__).name, "analysis": to_data(config)}
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), stored, REPO_ROOT)
    # Config, run and rule errors are ValueErrors; a run that lacks a key is refused too.
    except (OSError, RunError, StoredPathsError, ValueError, KeyError, TypeError) as err:
        logger.error("error: %s", err)
        return 1
    (run_dir / QUALITY_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / REPORT_FILE).write_text(text, encoding="utf-8")
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
