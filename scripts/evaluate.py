"""Benchmarks one method on one set of scenes.

Reads an evaluation config (``configs/evaluation/*.yaml``), generates the
scenes of its scene set, gives the planner of the method one query per scene
through the interface that all methods share, and judges every result apart
from the planner (``movefree.bench.evaluation``): is the path collision-free
for the checker of the evaluation, does it reach the goal within the time
limit, and is the timed trajectory collision-free and within the limits of
the robot. The evaluation builds its own collision model of every scene and
measures clearances and the use of the limits itself.

Timing protocol (docs/PROJECT.md): the queries run one after the other in
this one process, with the time limit of the planner config for each; times
are wall-clock times per query; the first queries of the run are planned and
judged, but left out of the timing statistics. The planning time is the time
to the geometric path, split into the steps of the method; the time of the
post-processing and the time to build the collision model of a scene are
reported apart from it. A path that arrives after the time limit is not a
success. The machine, the library versions and the thread settings of the
environment are stored with the run, and the load average of the machine at
the start and at the end of the run with its metrics; the end includes the
load of the run itself.

The methods are RRT-Connect, pure IL and IL-Hybrid. A learned method loads its
model once, when its planner is built, before the first query; loading is not
part of any time. An evaluation config may name planner settings and trained
models: ``--setting`` measures one setting in place of the method and planner
of the config (and, where it names one, the planner seed), ``--model`` uses one
model in place of the training run of the planner config (and is needed for a
learned method when the config names models), and the run stores both names,
the config with the method and planner it measured, and the resolved planner
config. For IL-Hybrid the metrics add the frequency of local repairs and
fallbacks and the fraction of the paths repaired. With ``--max-load`` a run
does not start, and writes nothing, while the 1-minute load average of the
machine is above that value; its exit code is ``EXIT_LOADED``, so that a chain
of runs can start it again later; a run stores the value it was given
(``docs/DECISIONS.md``, 2026-12-07).

A planner that raises an exception fails that query (status ``error``, with
the message in ``queries.jsonl`` and the traceback in the log); the run goes
on. A scene whose construction check fails ends the run: that is an error of
the scene generator, not of a method.

The run folder under ``runs/`` holds the resolved configuration, the git
commit, the environment, one line per finished query in ``queries.jsonl``,
the path and the timed trajectory of every query in ``paths.npz``
(``movefree.bench.stored``) and, last, ``metrics.json``. An existing run is
never overwritten. A run that was interrupted has no ``metrics.json`` and is
started again under a new name: its times would not be those of one
uninterrupted run.

Comparing methods means comparing their runs on the same scenes. The verdict
on the success criteria C1 to C5 needs the final runs of all three methods.

Usage:
    python scripts/evaluate.py --config configs/evaluation/development.yaml
        --name evaluation_development_rrt_connect
    python scripts/evaluate.py --config configs/evaluation/choice_validation.yaml
        --setting il_hybrid_n16_b0p2 --model s0 --max-load 2.5
        --name choice_il_hybrid_n16_b0p2_s0
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import torch

from movefree.bench.evaluation import (
    EvaluationRecord,
    Planner,
    run_benchmark,
    summarize_evaluation,
)
from movefree.bench.runs import METRICS_FILE, RunError, create_run, load_average, write_json
from movefree.bench.stored import PATHS_FILE, PathStore
from movefree.bench.survey import QueryLog
from movefree.config import (
    LEARNED_METHODS,
    METHODS,
    CollisionConfig,
    EvaluationConfig,
    ILHybridPlannerConfig,
    ILPlannerConfig,
    PlannerSetting,
    PostProcessingConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    TrainedModel,
    load_config,
    to_data,
)
from movefree.hybrid import load_il_hybrid_planner, load_il_planner
from movefree.planning import RRTConnectPlanner
from movefree.scenes import Scene, SceneGenerationError, SceneGenerator

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
QUERIES_FILE = "queries.jsonl"
# Environment variables that set how many threads numerical libraries use; their values
# are stored with a run. Planning and collision checks run in one thread whatever they say.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

EXIT_LOADED = 3
"""Exit code of a run that did not start because the machine was loaded."""
LearnedConfig = TypeVar("LearnedConfig", ILPlannerConfig, ILHybridPlannerConfig)

logger = logging.getLogger("evaluate")


@dataclasses.dataclass(frozen=True)
class Choice:
    """What a run measures in place of the method and planner of its config, if anything.

    Attributes:
        setting: The planner setting of the run; ``None`` for the method and
            planner of the config.
        model: The trained model of a learned method; ``None`` for the
            training run of its planner config.
    """

    setting: PlannerSetting | None
    model: TrainedModel | None


def _rrt_connect(
    robot: RobotConfig,
    collision: CollisionConfig,
    postprocessing: PostProcessingConfig,
    planner_file: Path,
    choice: Choice,
) -> tuple[Planner, float, Any]:
    """Builds the RRT-Connect planner; returns it with its time limit and its config data."""
    config = load_config(planner_file, RRTConnectPlannerConfig)
    planner = RRTConnectPlanner(robot, collision, config, REPO_ROOT, postprocessing)
    return planner, config.time_limit, to_data(config)


def _learned_config(
    planner_file: Path, schema: type[LearnedConfig], choice: Choice
) -> LearnedConfig:
    """The config of a learned planner with the values that the setting and the model change."""
    config = load_config(planner_file, schema)
    changes: dict[str, Any] = {}
    if choice.setting is not None and choice.setting.candidates is not None:
        changes["candidates"] = choice.setting.candidates
    if choice.setting is not None and choice.setting.repair_budget is not None:
        changes["repair_budget"] = choice.setting.repair_budget
    if choice.model is not None:
        changes["training_run"] = choice.model.training_run
    return dataclasses.replace(config, **changes)


def _il(
    robot: RobotConfig,
    collision: CollisionConfig,
    postprocessing: PostProcessingConfig,
    planner_file: Path,
    choice: Choice,
) -> tuple[Planner, float, Any]:
    """Builds pure IL with its model, loaded once; returns it as ``_rrt_connect`` does."""
    config = _learned_config(planner_file, ILPlannerConfig, choice)
    planner = load_il_planner(robot, collision, config, REPO_ROOT, postprocessing)
    return planner, config.time_limit, to_data(config)


def _il_hybrid(
    robot: RobotConfig,
    collision: CollisionConfig,
    postprocessing: PostProcessingConfig,
    planner_file: Path,
    choice: Choice,
) -> tuple[Planner, float, Any]:
    """Builds IL-Hybrid with its model, loaded once; returns it as ``_rrt_connect`` does."""
    config = _learned_config(planner_file, ILHybridPlannerConfig, choice)
    planner = load_il_hybrid_planner(robot, collision, config, REPO_ROOT, postprocessing)
    return planner, config.time_limit, to_data(config)


# How the planner of every method is built from its config file. Each entry returns
# the planner, the time limit of a query [s] and the planner config as plain data.
BUILDERS: dict[
    str,
    Callable[
        [RobotConfig, CollisionConfig, PostProcessingConfig, Path, Choice],
        tuple[Planner, float, Any],
    ],
] = {"rrt_connect": _rrt_connect, "il": _il, "il_hybrid": _il_hybrid}
if set(BUILDERS) != set(METHODS):
    raise RuntimeError("scripts/evaluate.py builds other methods than the evaluation config names")


def chosen(evaluation: EvaluationConfig, setting: str | None, model: str | None) -> Choice:
    """The setting and the model that a run measures, as its arguments name them.

    Args:
        evaluation: The evaluation config.
        setting: Name of a planner setting of the config, or ``None``.
        model: Name of a trained model of the config, or ``None``.

    Returns:
        The setting and the model.

    Raises:
        ValueError: If the config has no setting or model of that name, if a
            model is named for a method that is not learned, or if none is
            named for a learned method of a config that names models.
    """
    choice = Choice(
        setting=None if setting is None else evaluation.setting(setting),
        model=None if model is None else evaluation.model(model),
    )
    method = evaluation.method if choice.setting is None else choice.setting.method
    if choice.model is not None and method not in LEARNED_METHODS:
        raise ValueError(f"a model is used by a learned method only, not by {method}")
    # A run of another model than intended would otherwise go unnoticed under its name.
    if choice.model is None and method in LEARNED_METHODS and evaluation.models:
        raise ValueError(f"the config names models: {method} needs one, given by --model")
    return choice


def scenes_of(generator: SceneGenerator, scene_seeds: range) -> Iterator[tuple[int, Scene | None]]:
    """Generates the scenes of a scene set, one at a time.

    Args:
        generator: The scene generator.
        scene_seeds: The scene seeds of the set.

    Yields:
        Every scene seed with its scene, or with ``None`` if the generator
        finds no valid scene for it.
    """
    for scene_seed in scene_seeds:
        try:
            yield scene_seed, generator.generate(scene_seed)
        except SceneGenerationError:
            yield scene_seed, None


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="evaluation config")
    parser.add_argument(
        "--name", required=True, help="name of the run, e.g. evaluation_development_rrt_connect"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--setting", help="a planner setting of the config, in place of its method and planner"
    )
    parser.add_argument(
        "--model", help="a trained model of the config, in place of that of the planner config"
    )
    parser.add_argument(
        "--max-load",
        type=float,
        help=(
            "the largest 1-minute load average of the machine at which the run starts; above "
            f"it nothing is written and the exit code is {EXIT_LOADED}"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the benchmark.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure, ``EXIT_LOADED`` if the
        load of the machine is above ``--max-load`` at the start.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        # Read first, before this run loads the machine itself.
        load_at_start = load_average()
        logger.info("load average at the start: %s", load_at_start)
        if args.max_load is not None and load_at_start["1_min"] > args.max_load:
            logger.error(
                "not started: the 1-minute load average %.2f is above %.2f",
                load_at_start["1_min"],
                args.max_load,
            )
            return EXIT_LOADED
        evaluation = load_config(args.config, EvaluationConfig)
        choice = chosen(evaluation, args.setting, args.model)
        # A setting replaces the method and the planner of the config for this run.
        measured = evaluation
        if choice.setting is not None:
            seed = choice.setting.planner_seed
            measured = dataclasses.replace(
                evaluation,
                method=choice.setting.method,
                planner=choice.setting.planner,
                planner_seed=evaluation.planner_seed if seed is None else seed,
            )
        robot_config = load_config(CONFIGS_DIR / evaluation.robot, RobotConfig)
        scenes = load_config(CONFIGS_DIR / evaluation.scenes, SceneConfig)
        collision = load_config(CONFIGS_DIR / evaluation.collision, CollisionConfig)
        postprocessing = load_config(CONFIGS_DIR / evaluation.postprocessing, PostProcessingConfig)
        planner, time_limit, planner_data = BUILDERS[measured.method](
            robot_config, collision, postprocessing, CONFIGS_DIR / measured.planner, choice
        )
        generator = SceneGenerator(robot_config, scenes, collision, REPO_ROOT)
        config = {
            "script": Path(__file__).name,
            # The config with the method and the planner that the run measured.
            "evaluation": to_data(measured),
            "setting": None if choice.setting is None else choice.setting.name,
            "model": None if choice.model is None else choice.model.name,
            "method": measured.method,
            "robot": to_data(robot_config),
            "scenes": to_data(scenes),
            "collision": to_data(collision),
            "planner": planner_data,
            "postprocessing": to_data(postprocessing),
            "time_limit": time_limit,
            # The largest load at which the run was allowed to start; None without a limit.
            "max_load": args.max_load,
            "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
            # The threads of PyTorch, which a learned method sets when it is built.
            "torch_threads": (
                torch.get_num_threads() if measured.method in LEARNED_METHODS else None
            ),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config and robot model errors are ValueErrors.
    except (OSError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    paths = PathStore(len(robot_config.joints))
    with QueryLog(run_dir / QUERIES_FILE, EvaluationRecord) as log:
        run_benchmark(
            planner,
            scenes_of(generator, evaluation.scene_seeds),
            log,
            evaluation=measured,
            robot_config=robot_config,
            collision=collision,
            root=REPO_ROOT,
            time_limit=time_limit,
            logger=logger,
            paths=paths,
        )
        metrics = summarize_evaluation(log.read())
    paths.write(run_dir / PATHS_FILE)
    load_at_end = load_average()
    metrics["load_average"] = {"start": load_at_start, "end": load_at_end}
    write_json(run_dir / METRICS_FILE, metrics)

    logger.info("queries: %s", metrics["queries"])
    logger.info("planning time [s]: %s", metrics["planning_time_s"])
    logger.info("planning time by step [s]: %s", metrics["step_time_s"])
    logger.info("post-processing time [s]: %s", metrics["postprocessing_time_s"])
    logger.info("trajectories: %s", metrics["trajectories"])
    if metrics["repairs"] is not None:
        logger.info("repairs and fallbacks: %s", metrics["repairs"])
    logger.info("load average at the end: %s", load_at_end)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
