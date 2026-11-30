"""Surveys a scene distribution: solvability and homotopy classes of RRT-Connect paths.

Generates scenes from a scene config, plans in each of them with several
planner seeds, and writes the outcome to a new run folder under ``runs/``:
the resolved configuration, the git commit, the environment, one line per
finished query in ``queries.jsonl`` and, last, ``metrics.json``.

Every query is written to disk as soon as it has finished. A run without
``metrics.json`` did not finish; ``--resume`` continues it with the queries
that are missing, using the configuration stored in the run. It refuses to do
so if the code is not in the state the run was started from, or if another
survey is writing to the run. Ctrl-C stops a survey within a second.

The searches have no time limit and end at the iteration limit of the planner
config, so the statuses and labels are the same on every machine. The queries
run in parallel, so the planning times are not benchmark timings.

``--unsolved-scenes-of`` starts a survey of the scenes that a finished survey
left unsolved, with the configs of that survey; together with
``--max-iterations`` it shows whether a longer search solves them.

Usage:
    python scripts/survey_scenes.py --name survey_train --scene-count 1000 --planner-seeds 5
    python scripts/survey_scenes.py --resume runs/2026-11-30_1525_survey_train
    python scripts/survey_scenes.py --name long_search --unsolved-scenes-of runs/<survey>
        --planner-seeds 2 --max-iterations 200000
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
import multiprocessing
import os
import queue
import signal
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from movefree.bench.runs import (
    CONFIG_FILE,
    METRICS_FILE,
    GitState,
    RunError,
    create_run,
    git_state,
    stored_git_state,
    write_json,
)
from movefree.bench.survey import (
    NO_SCENE,
    QueryLog,
    QueryRecord,
    SceneSurveyor,
    pending_queries,
    read_queries,
    summarize,
)
from movefree.config import (
    CollisionConfig,
    CountRange,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.planning import PlanStatus

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
QUERIES_FILE = "queries.jsonl"
# Config files of a new run, relative to configs/, unless the command line names others.
DEFAULT_CONFIGS = {
    "robot": Path("robots") / "ur5e.yaml",
    "scenes": Path("scenes") / "train.yaml",
    "collision": Path("collision") / "checker.yaml",
    "planner": Path("planners") / "rrt_connect.yaml",
}
# Arguments that describe the scenes and configs of a survey from config files; a survey
# of the unsolved scenes of an earlier run takes them from that run.
FRESH_SURVEY_ARGUMENTS = ("scene_count", "first_scene_seed", "obstacle_count", *DEFAULT_CONFIGS)
# Arguments that describe a new run; a resumed run takes all of them from its folder.
NEW_RUN_ARGUMENTS = (
    "name",
    "planner_seeds",
    "unsolved_scenes_of",
    "max_iterations",
    *FRESH_SURVEY_ARGUMENTS,
)
# The progress is logged about this many times per survey.
PROGRESS_REPORTS = 10
# How long the survey waits for a finished query before it looks for a failed worker [s].
POLL_INTERVAL_S = 0.5

logger = logging.getLogger("survey_scenes")

Configs = tuple[RobotConfig, SceneConfig, CollisionConfig, RRTConnectPlannerConfig]
Scene = tuple[int, tuple[int, ...]]


class SurveyError(RuntimeError):
    """Raised when a survey cannot be started, resumed or finished."""


def survey_scenes(
    surveyor: SceneSurveyor,
    next_scene: Callable[[], Scene | None],
    hand_over: Callable[[QueryRecord | str], None],
    parent_is_alive: Callable[[], bool],
) -> None:
    """The work of one worker: surveys scenes until there are none left.

    Args:
        surveyor: The surveyor of the worker.
        next_scene: Gives the next scene seed with its planner seeds, or
            ``None`` when the work is done.
        hand_over: Takes every finished query at once. If the worker fails, it
            takes the traceback as text instead, so the main process can stop.
        parent_is_alive: Tells whether the main process still exists; without
            it the worker stops after the query it is planning.
    """

    def finish(record: QueryRecord) -> None:
        if not parent_is_alive():
            raise SystemExit(1)
        hand_over(record)

    try:
        while (scene := next_scene()) is not None:
            surveyor.survey(*scene, on_query=finish)
    except Exception:
        hand_over(traceback.format_exc())
        raise


def _work(configs: Configs, scenes: multiprocessing.Queue, finished: multiprocessing.Queue) -> None:
    """Entry point of a worker process."""
    # Ctrl-C reaches every process of the terminal; the main process decides what happens.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = multiprocessing.parent_process()
    survey_scenes(
        SceneSurveyor(*configs, REPO_ROOT),
        scenes.get,
        finished.put,
        lambda: parent is not None and parent.is_alive(),
    )


def _survey_all(pending: list[Scene], log: QueryLog, workers: int, configs: Configs) -> None:
    """Plans the pending queries in worker processes and logs each one when it has finished.

    Whatever ends the survey early (a failed or killed worker, Ctrl-C), the
    workers are stopped at once; queries that have finished by then are kept.

    Raises:
        SurveyError: If a worker failed or died.
    """
    context = multiprocessing.get_context("spawn")
    scenes: multiprocessing.Queue = context.Queue()
    finished: multiprocessing.Queue = context.Queue()
    workers = min(workers, len(pending))
    for scene in pending:
        scenes.put(scene)
    for _ in range(workers):
        scenes.put(None)
    processes = [
        context.Process(target=_work, args=(configs, scenes, finished), daemon=True)
        for _ in range(workers)
    ]
    total = sum(len(planner_seeds) for _, planner_seeds in pending)
    report_every = max(1, total // PROGRESS_REPORTS)
    written = 0

    def write(item: QueryRecord | str) -> None:
        nonlocal written
        if isinstance(item, str):
            raise SurveyError(f"a worker failed:\n{item}")
        log.append(item)
        written += 1
        if written % report_every == 0:
            logger.info("%d of %d queries", written, total)

    def write_what_has_arrived() -> None:
        while True:
            try:
                write(finished.get_nowait())
            except queue.Empty:
                return

    # Ctrl-C only sets a flag, which the loop below reads between two queries; an
    # exception at an arbitrary point could leave a queue half read.
    interrupted = False

    def interrupt(*_: object) -> None:
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        for process in processes:
            process.start()
        while written < total and not interrupted:
            try:
                write(finished.get(timeout=POLL_INTERVAL_S))
            except queue.Empty:
                if not any(process.is_alive() for process in processes):
                    raise SurveyError("all workers ended before the survey was finished") from None
            died = [process.exitcode for process in processes if process.exitcode]
            if died:
                # A worker that failed has sent its traceback; writing it raises the error.
                write_what_has_arrived()
                raise SurveyError(f"a worker died with exit code {died[0]}")
        if interrupted:
            # Keep what has finished already and has not been read yet.
            write_what_has_arrived()
            raise KeyboardInterrupt
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        started = [process for process in processes if process.pid is not None]
        for process in started:
            process.terminate()
        for process in started:
            process.join()
        # Nothing is read from the queues any more; do not wait for them at exit.
        scenes.cancel_join_thread()
        finished.cancel_join_thread()


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--resume", type=Path, metavar="RUN_DIR", help="continue this unfinished run"
    )
    parser.add_argument("--name", help="name of a new run, e.g. survey_train")
    for option, default in DEFAULT_CONFIGS.items():
        parser.add_argument(
            f"--{option}", type=Path, help=f"config of a new run (default: {default})"
        )
    parser.add_argument(
        "--obstacle-count",
        type=int,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="override the obstacle count range of the scene config",
    )
    parser.add_argument("--scene-count", type=int, help="number of scenes of a new run")
    parser.add_argument(
        "--first-scene-seed", type=int, help="first scene seed of a new run (default: 0)"
    )
    parser.add_argument(
        "--planner-seeds", type=int, help="number of planner seeds per scene of a new run"
    )
    parser.add_argument(
        "--unsolved-scenes-of",
        type=Path,
        metavar="RUN_DIR",
        help="new run on the scenes that this finished survey left unsolved, with its configs",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        help="override the iteration limit of the search in the planner config of a new run",
    )
    parser.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1, help="number of worker processes"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def _new_run(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    """Creates the run folder of a new survey from the command-line arguments."""
    if args.name is None or args.planner_seeds is None:
        raise SurveyError("a new run needs --name and --planner-seeds")
    if args.planner_seeds < 1:
        raise SurveyError("--planner-seeds must be at least 1")
    config = {
        "script": Path(__file__).name,
        **(_follow_up_survey(args) if args.unsolved_scenes_of else _fresh_survey(args)),
    }
    config["planner_seeds"] = list(range(args.planner_seeds))
    # The searches end at the iteration limit; planner.time_limit is not applied.
    config["time_limit_applied"] = False
    if args.max_iterations is not None:
        config["planner"]["rrt_connect"]["max_iterations"] = args.max_iterations
    # Fails here, before the run folder exists, if a config or the robot model is unusable.
    _configs(config)
    return create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT), config


def _fresh_survey(args: argparse.Namespace) -> dict[str, Any]:
    """Scenes and configs of a survey that is described by config files and a seed range."""
    if args.scene_count is None:
        raise SurveyError("a new run needs --scene-count or --unsolved-scenes-of")
    first_scene_seed = args.first_scene_seed or 0
    if args.scene_count < 1 or first_scene_seed < 0:
        raise SurveyError("counts must be at least 1 and seeds must not be negative")
    paths = {
        option: getattr(args, option) or CONFIGS_DIR / default
        for option, default in DEFAULT_CONFIGS.items()
    }
    scenes = load_config(paths["scenes"], SceneConfig)
    if args.obstacle_count:
        minimum, maximum = args.obstacle_count
        scenes = dataclasses.replace(scenes, obstacle_count=CountRange(min=minimum, max=maximum))
    return {
        "scene_seeds": {"first": first_scene_seed, "count": args.scene_count},
        "robot": to_data(load_config(paths["robot"], RobotConfig)),
        "scenes": to_data(scenes),
        "collision": to_data(load_config(paths["collision"], CollisionConfig)),
        "planner": to_data(load_config(paths["planner"], RRTConnectPlannerConfig)),
    }


def _follow_up_survey(args: argparse.Namespace) -> dict[str, Any]:
    """Scenes and configs of a survey of the scenes that an earlier survey left unsolved."""
    given = [name for name in FRESH_SURVEY_ARGUMENTS if getattr(args, name) is not None]
    if given:
        options = ", ".join("--" + name.replace("_", "-") for name in given)
        raise SurveyError(
            f"{options} cannot be combined with --unsolved-scenes-of: the scenes and "
            "configs are those of the earlier run"
        )
    earlier_dir = args.unsolved_scenes_of
    if not (earlier_dir / METRICS_FILE).is_file():
        raise SurveyError(f"{earlier_dir} is not a finished run: {METRICS_FILE} is missing")
    earlier = yaml.safe_load((earlier_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if not isinstance(earlier, dict) or earlier.get("script") != Path(__file__).name:
        raise SurveyError(f"{earlier_dir} is not a run of {Path(__file__).name}")
    started_from, now = stored_git_state(earlier_dir), git_state(REPO_ROOT)
    if started_from != now:
        raise SurveyError(
            f"{earlier_dir} was made from {_describe(started_from)}, but the code is at "
            f"{_describe(now)}; its scenes are generated again and must come from the same code"
        )
    solved_scenes, generated_scenes = set(), set()
    for record in read_queries(earlier_dir / QUERIES_FILE):
        if record.status != NO_SCENE:
            generated_scenes.add(record.scene_seed)
        if record.status == PlanStatus.SUCCESS.value:
            solved_scenes.add(record.scene_seed)
    unsolved = sorted(generated_scenes - solved_scenes)
    if not unsolved:
        raise SurveyError(f"{earlier_dir} has no unsolved scene")
    return {
        "scene_seeds": {"list": unsolved, "unsolved_scenes_of": earlier_dir.name},
        "robot": earlier["robot"],
        "scenes": earlier["scenes"],
        "collision": earlier["collision"],
        "planner": earlier["planner"],
    }


def _scene_seeds(config: dict[str, Any]) -> list[int]:
    """The scene seeds of a survey: a range, or the list of a follow-up survey."""
    seeds = config["scene_seeds"]
    if "list" in seeds:
        return [int(seed) for seed in seeds["list"]]
    return list(range(seeds["first"], seeds["first"] + seeds["count"]))


def _unfinished_run(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    """Reads the configuration of a run that is to be resumed and checks that it can be."""
    given = [name for name in NEW_RUN_ARGUMENTS if getattr(args, name) is not None]
    if given:
        options = ", ".join("--" + name.replace("_", "-") for name in given)
        raise SurveyError(
            f"{options} cannot be combined with --resume: a resumed run keeps its configuration"
        )
    run_dir = args.resume
    config_file = run_dir / CONFIG_FILE
    if not config_file.is_file():
        raise SurveyError(f"{run_dir} is not a run folder: {CONFIG_FILE} is missing")
    if (run_dir / METRICS_FILE).exists():
        raise SurveyError(f"{run_dir} is finished: it has {METRICS_FILE}")
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("script") != Path(__file__).name:
        raise SurveyError(f"{run_dir} is not a run of {Path(__file__).name}")
    started_from, now = stored_git_state(run_dir), git_state(REPO_ROOT)
    if started_from != now:
        raise SurveyError(
            f"the run was started from {_describe(started_from)}, but the code is at "
            f"{_describe(now)}; a run must be finished by the code that started it"
        )
    return run_dir, config


def _describe(code: GitState) -> str:
    """Names a state of the code in an error message."""
    if not code.modified:
        return f"commit {code.commit[:7]}"
    digest = "unknown" if code.digest is None else code.digest[:7]
    return f"commit {code.commit[:7]} with uncommitted changes ({digest})"


def _configs(config: dict[str, Any]) -> Configs:
    """Builds the typed configs of a survey from its stored configuration and tries them."""
    configs = (
        from_dict(RobotConfig, config["robot"]),
        from_dict(SceneConfig, config["scenes"]),
        from_dict(CollisionConfig, config["collision"]),
        from_dict(RRTConnectPlannerConfig, config["planner"]),
    )
    SceneSurveyor(*configs, REPO_ROOT)
    return configs


def main(argv: list[str] | None = None) -> int:
    """Runs or resumes a survey.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure or interruption.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.workers < 1:
            raise SurveyError("--workers must be at least 1")
        run_dir, config = _unfinished_run(args) if args.resume else _new_run(args)
        configs = _configs(config)
        scene_seeds = _scene_seeds(config)
        log = QueryLog(run_dir / QUERIES_FILE)
    # Config, query log and robot model errors are ValueErrors.
    except (KeyError, OSError, RunError, SurveyError, ValueError, yaml.YAMLError) as err:
        logger.error("error: %s", err)
        return 1

    resume_hint = f"continue with: python scripts/{Path(__file__).name} --resume {run_dir}"
    with log:
        try:
            if (run_dir / METRICS_FILE).exists():
                # Another survey finished the run between the first look and the lock.
                raise SurveyError(f"{run_dir} is finished: it has {METRICS_FILE}")
            pending = pending_queries(scene_seeds, config["planner_seeds"], log.read())
            total = len(scene_seeds) * len(config["planner_seeds"])
            missing = sum(len(planner_seeds) for _, planner_seeds in pending)
            logger.info(
                "%d of %d queries are finished, planning %d", total - missing, total, missing
            )
            _survey_all(pending, log, args.workers, configs)
        except (SurveyError, ValueError) as err:
            logger.error("error: %s", err)
            if not (run_dir / METRICS_FILE).exists():
                logger.error(resume_hint)
            return 1
        except KeyboardInterrupt:
            logger.error("interrupted; %s", resume_hint)
            return 1
        metrics = summarize(log.read())
        write_json(run_dir / METRICS_FILE, metrics)

    logger.info("queries: %s", metrics["queries"])
    logger.info("solvability: %s", metrics["solvability"])
    logger.info("passages: %s", metrics["passages"])
    logger.info("distinct classes per scene: %s", metrics["distinct_classes_per_scene"])
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
