"""An evaluation run: one method benchmarked on one set of scenes, stored in a run folder.

The work of ``scripts/evaluate.py`` as a function, ``run_evaluation``, so that a
benchmark can be run from code as well (``examples/benchmark.py``). It generates
the scenes of the scene set of an evaluation config, gives the planner of the
method one query per scene through the interface that all methods share, and
judges every result apart from the planner (``movefree.bench.evaluation``): is
the path collision-free for the checker of the evaluation, does it reach the
goal within the time limit, and is the timed trajectory collision-free and
within the limits of the robot. The evaluation builds its own collision model of
every scene and measures clearances and the use of the limits itself.

Timing protocol: the queries run one after the other in the calling process,
with the time limit of the planner config for each; times are wall-clock times
per query; the first queries of the run are planned and judged, but left out of
the timing statistics. The planning time is the time to the geometric path,
split into the steps of the method; the time of the post-processing and the
time to build the collision model of a scene are reported apart from it. A path
that arrives after the time limit is not a success. The machine, the library
versions and the thread settings of the environment are stored with the run,
and the load average of the machine at the start and at the end of the run with
its metrics; the end includes the load of the run itself.

A learned method loads its model once, when its planner is built, before the
first query; loading is not part of any time. A setting of the config replaces
its method and planner (and, where it names one, the planner seed) for one run;
a model of the config replaces the training run of the planner config. With
``max_load`` a run does not start, and writes nothing, while the 1-minute load
average of the machine is above that value.

A planner that raises an exception fails that query (status ``error``, with the
message in ``queries.jsonl`` and the traceback in the log); the run goes on. A
scene whose construction check fails ends the run: that is an error of the
scene generator, not of a method.

The run folder holds the resolved configuration, the git commit, the
environment, one line per finished query in ``queries.jsonl``, the path and the
timed trajectory of every query in ``paths.npz`` (``movefree.bench.stored``)
and, last, ``metrics.json``. An existing run is never overwritten. A run that
was interrupted has no ``metrics.json`` and is started again under a new name:
its times would not be those of one uninterrupted run.

The module is imported as ``movefree.bench.evaluation_run``, not through
``movefree.bench``: it builds the learned planners, whose package imports
``movefree.bench`` itself.
"""

from __future__ import annotations

import dataclasses
import datetime
import logging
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
from movefree.bench.runs import (
    METRICS_FILE,
    create_run,
    load_average,
    thread_environment,
    write_json,
)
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
from movefree.learning.dataset import QUERIES_FILE
from movefree.planning import RRTConnectPlanner
from movefree.scenes import Scene, SceneGenerationError, SceneGenerator

EVALUATION_SCRIPT = "evaluate.py"
"""Name of the script that the configuration of an evaluation run records."""

LearnedConfig = TypeVar("LearnedConfig", ILPlannerConfig, ILHybridPlannerConfig)

logger = logging.getLogger(__name__)


class MachineLoadedError(RuntimeError):
    """Raised when a run does not start because the load of the machine is above its limit."""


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


@dataclasses.dataclass(frozen=True)
class EvaluationRun:
    """A finished evaluation run.

    Attributes:
        run_dir: The run folder.
        metrics: The content of its ``metrics.json``
            (``movefree.bench.evaluation.summarize_evaluation``, with the load
            average of the machine).
    """

    run_dir: Path
    metrics: dict[str, Any]


Builder = Callable[
    [RobotConfig, CollisionConfig, PostProcessingConfig, Path, Choice, Path],
    tuple[Planner, float, Any],
]


def _rrt_connect(
    robot: RobotConfig,
    collision: CollisionConfig,
    postprocessing: PostProcessingConfig,
    planner_file: Path,
    choice: Choice,
    root: Path,
) -> tuple[Planner, float, Any]:
    """Builds the RRT-Connect planner; returns it with its time limit and its config data."""
    config = load_config(planner_file, RRTConnectPlannerConfig)
    planner = RRTConnectPlanner(robot, collision, config, root, postprocessing)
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
    root: Path,
) -> tuple[Planner, float, Any]:
    """Builds pure IL with its model, loaded once; returns it as ``_rrt_connect`` does."""
    config = _learned_config(planner_file, ILPlannerConfig, choice)
    planner = load_il_planner(robot, collision, config, root, postprocessing)
    return planner, config.time_limit, to_data(config)


def _il_hybrid(
    robot: RobotConfig,
    collision: CollisionConfig,
    postprocessing: PostProcessingConfig,
    planner_file: Path,
    choice: Choice,
    root: Path,
) -> tuple[Planner, float, Any]:
    """Builds IL-Hybrid with its model, loaded once; returns it as ``_rrt_connect`` does."""
    config = _learned_config(planner_file, ILHybridPlannerConfig, choice)
    planner = load_il_hybrid_planner(robot, collision, config, root, postprocessing)
    return planner, config.time_limit, to_data(config)


BUILDERS: dict[str, Builder] = {"rrt_connect": _rrt_connect, "il": _il, "il_hybrid": _il_hybrid}
"""How the planner of every method is built from its config file. Each entry returns the
planner, the time limit of a query [s] and the planner config as plain data."""
if set(BUILDERS) != set(METHODS):
    raise RuntimeError("the evaluation builds other methods than the evaluation config names")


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


def run_evaluation(
    evaluation: EvaluationConfig,
    name: str,
    *,
    runs_dir: Path,
    root: Path,
    setting: str | None = None,
    model: str | None = None,
    max_load: float | None = None,
    configs_dir: Path | None = None,
) -> EvaluationRun:
    """Benchmarks one method on the scene set of an evaluation config, in a new run folder.

    Args:
        evaluation: The evaluation config.
        name: Name of the run; the folder is ``<YYYY-MM-DD_HHMM>_<name>``.
        runs_dir: Directory of all runs.
        root: Repository root: the git state, the robot model and the training
            runs of the learned methods are read from it.
        setting: Name of a planner setting of the config, measured in place of
            its method and planner; ``None`` for those of the config.
        model: Name of a trained model of the config, used in place of the
            training run of the planner config; needed for a learned method
            when the config names models.
        max_load: The largest 1-minute load average of the machine at which
            the run starts; ``None`` for no limit. It is stored with the run.
        configs_dir: Directory that the paths of the evaluation config are
            relative to; defaults to ``root / "configs"``.

    Returns:
        The finished run.

    Raises:
        MachineLoadedError: If the load of the machine is above ``max_load``;
            nothing is written then.
        ConfigError, RobotModelError, TrainedRunError: As ``ValueError``s, if a
            config, the robot model or a trained model is unusable, or the
            setting or model is not one of the config; no folder is made then.
        RunError: If the name is invalid or the folder exists.
        OSError: If a file cannot be read or written.
    """
    configs_dir = root / "configs" if configs_dir is None else configs_dir
    # Read first, before this run loads the machine itself.
    load_at_start = load_average()
    logger.info("load average at the start: %s", load_at_start)
    if max_load is not None and load_at_start["1_min"] > max_load:
        raise MachineLoadedError(
            f"not started: the 1-minute load average {load_at_start['1_min']:.2f} is above "
            f"{max_load:.2f}"
        )
    choice = chosen(evaluation, setting, model)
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
    robot_config = load_config(configs_dir / evaluation.robot, RobotConfig)
    scenes = load_config(configs_dir / evaluation.scenes, SceneConfig)
    collision = load_config(configs_dir / evaluation.collision, CollisionConfig)
    postprocessing = load_config(configs_dir / evaluation.postprocessing, PostProcessingConfig)
    planner, time_limit, planner_data = BUILDERS[measured.method](
        robot_config, collision, postprocessing, configs_dir / measured.planner, choice, root
    )
    generator = SceneGenerator(robot_config, scenes, collision, root)
    config = {
        "script": EVALUATION_SCRIPT,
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
        "max_load": max_load,
        # Planning and collision checks run in one thread whatever these variables say.
        "thread_environment": thread_environment(),
        # The threads of PyTorch, which a learned method sets when it is built.
        "torch_threads": (torch.get_num_threads() if measured.method in LEARNED_METHODS else None),
    }
    run_dir = create_run(runs_dir, name, datetime.datetime.now(), config, root)

    paths = PathStore(len(robot_config.joints))
    with QueryLog(run_dir / QUERIES_FILE, EvaluationRecord) as log:
        run_benchmark(
            planner,
            scenes_of(generator, evaluation.scene_seeds),
            log,
            evaluation=measured,
            robot_config=robot_config,
            collision=collision,
            root=root,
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
    return EvaluationRun(run_dir, metrics)
