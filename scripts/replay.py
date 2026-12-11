"""Renders scenes with a planned path, as images, frame sequences or in a window.

For every scene seed the scene is generated from the scene config, a path is
searched with RRT-Connect and shortened by shortcut and prune (both without a
time limit, so what a picture shows is a pure function of its seeds), and the
path gets the post-processing of every method: a spline, and a timed
trajectory along it. The scene is drawn: the robot at the start, a
see-through ghost of the robot at the goal, the box, the floor, and the tool
path of the spline as a line, with the waypoints of the path after shortcut
and prune as markers. A ring marks the start of the path, a
filled marker its goal, and an arrow in its middle points toward the goal.
The box has lines along the edges that the camera sees.
``--raw-path`` adds the raw search path as a thin grey line, and
``--class-colors`` draws the path in the colour of its homotopy class instead
of the one path colour. The camera frames each scene on what it shows, unless
the render config sets a fixed camera.

``--evaluation-run`` draws, instead of planning, the paths that a finished run
of ``scripts/evaluate.py`` stored, of any method: the path that the method
returned and the timed trajectory that the run judged, for the scene seeds
given, with the robot, scene, collision and post-processing configs of that
run and its planner seed. Nothing is planned or post-processed again. A query
without a path is drawn as a scene without a path. ``metrics.json`` gives for
every scene what the run recorded of the query: its outcome, its planning
time and, for IL-Hybrid, the stage at which it ended.

If a path gets no timed trajectory, the scene is drawn with the path after
shortcut and prune, which has corners at its waypoints, and a warning says so:
the line that is drawn is always the curve of the motion that is played.

Modes:

* ``image``: one still image per scene, offscreen.
* ``frames``: the motion along the path as a sequence of images, offscreen.
* ``window``: the motion played in a viewer window, in a loop. Nothing is
  stored. The window draws the scene in one pass: its shadows have harder
  edges than those of the offscreen images, and an edge of the box shows
  through a ghost in front of it. The edges follow the camera when it is
  moved.
  On macOS this mode must be started with ``mjpython`` instead of ``python``,
  because the viewer has to run on the main thread there.

The motion that is played is the timed trajectory, in real time. A path
without one is played at a constant joint-space speed along its straight
segments (``playback`` in the render config), which is not a timed
trajectory; ``metrics.json`` says for every scene which of the two it shows.

The offscreen modes write a new run folder under ``runs/``: the resolved
configuration, the git commit, the environment, the images under ``figures/``
or ``frames/`` and, last, ``metrics.json`` with the outcome of every scene.
``--frames-per-second`` sets the frame rate of a motion for one run instead of
that of the render config.

Usage:
    python scripts/replay.py --mode image --name render_train --scene-seeds 0 1 2
        --planner-seed 0
    python scripts/replay.py --mode frames --name frames_ood
        --scenes configs/scenes/ood.yaml --scene-seeds 3 --planner-seed 0 --raw-path
    python scripts/replay.py --mode frames --name frames_final_test_il
        --evaluation-run runs/<date>_final_test_il_n16_s0 --scene-seeds 121005
    mjpython scripts/replay.py --mode window --scene-seeds 0 --planner-seed 0
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from matplotlib import image as mpl_image

from movefree.bench.runs import (
    CONFIG_FILE,
    METRICS_FILE,
    RunError,
    create_run,
    write_json,
)
from movefree.bench.stored import PATHS_FILE, StoredPathsError, read_paths
from movefree.config import (
    CollisionConfig,
    PostProcessingConfig,
    RenderConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.optim import PostProcessStatus, Trajectory
from movefree.planning import PlanStatus
from movefree.scenes import Scene, SceneGenerationError, SceneGenerator
from movefree.viz import (
    PathOverlay,
    PlannedScene,
    SceneRenderer,
    plan_for_display,
    planned_path_overlay,
    playback_frames,
    raw_path_overlay,
    stored_for_display,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
FIGURES_DIR = "figures"
FRAMES_DIR = "frames"
MODES = ("image", "frames", "window")
# Config files, relative to configs/, unless the command line names others.
DEFAULT_CONFIGS = {
    "robot": (Path("robots") / "ur5e.yaml", RobotConfig),
    "scenes": (Path("scenes") / "train.yaml", SceneConfig),
    "collision": (Path("collision") / "checker.yaml", CollisionConfig),
    "planner": (Path("planners") / "rrt_connect.yaml", RRTConnectPlannerConfig),
    "postprocessing": (Path("planners") / "postprocessing.yaml", PostProcessingConfig),
    "render": (Path("viz") / "render.yaml", RenderConfig),
}
TIMED_MOTION = "timed trajectory along the spline, played in real time"
UNTIMED_MOTION = (
    "constant joint-space speed along the straight segments of the path after shortcut and "
    "prune; not a timed trajectory"
)
NO_MOTION = "none: the start at rest"
SPLINE_LINE = "spline"
PATH_LINE = "path after shortcut and prune"
EVALUATION_SCRIPT = "evaluate.py"
EVALUATION_QUERIES = "queries.jsonl"
# The configs that an evaluation run stored and that decide its scenes and its motions.
EVALUATION_CONFIGS = ("robot", "scenes", "collision", "postprocessing")

logger = logging.getLogger("replay")


class ReplayError(RuntimeError):
    """Raised when a replay cannot be started."""


def overlays_of(
    planned: PlannedScene, render: RenderConfig, with_raw_path: bool
) -> list[PathOverlay]:
    """The paths to draw for a planned scene: the planned path and, if asked, the raw one.

    Args:
        planned: The planned scene.
        render: Render config.
        with_raw_path: Also draw the raw search path.

    Returns:
        The overlays, the raw path first so that the planned one is drawn
        over it; empty if there is no path. A stored path has no raw path. The line of the planned
        path is the curve of the motion that is played: the spline if the
        path has a timed trajectory, and the path after shortcut and prune
        otherwise, also if it has a spline that could not be timed. Its
        markers are the waypoints of that path either way, and with class
        colours it has the colour of the label of that path, which is the
        label that a dataset stores.
    """
    if planned.shortened is None:
        return []
    overlays = []
    if with_raw_path and planned.raw is not None:
        overlays.append(raw_path_overlay(render, planned.raw.tool_positions))
    # A scene has one box; the label against it colours the path.
    passage = planned.shortened.passages[0] if planned.shortened.passages else None
    line = planned.shortened.tool_positions
    if planned.trajectory is not None and planned.spline_positions is not None:
        line = planned.spline_positions
    overlays.append(
        planned_path_overlay(render, line, planned.shortened.waypoint_positions, passage)
    )
    return overlays


def shown_configurations(planned: PlannedScene, render: RenderConfig) -> list[np.ndarray]:
    """The configurations of the robot that the camera should keep in the picture.

    Args:
        planned: The planned scene.
        render: Render config; its playback decides the frames of a motion.

    Returns:
        The start, the goal and every frame of the playback, so that the
        robot stays in the picture also between two waypoints [rad].
    """
    shown = [np.array(planned.scene.q_start), np.array(planned.scene.q_goal)]
    return [*shown, *frames_of(planned, render)]


@dataclasses.dataclass(frozen=True)
class Drawing:
    """What is drawn for a planned scene.

    Attributes:
        overlays: The lines, in the order in which they are drawn.
        shown: The configurations that the camera keeps in the picture [rad].
    """

    overlays: list[PathOverlay]
    shown: list[np.ndarray]


def drawing_of(planned: PlannedScene, render: RenderConfig, *, with_raw_path: bool) -> Drawing:
    """Gathers what is drawn for a planned scene.

    Args:
        planned: The planned scene.
        render: Render config.
        with_raw_path: Also draw the raw search path.

    Returns:
        The paths of ``overlays_of`` and the configurations that the camera
        keeps in the picture.
    """
    overlays = overlays_of(planned, render, with_raw_path)
    return Drawing(overlays, shown_configurations(planned, render))


def still_image(
    renderer: SceneRenderer,
    planned: PlannedScene,
    overlays: Sequence[PathOverlay],
) -> np.ndarray:
    """Draws a planned scene at rest: the robot at the start, the ghost at the goal.

    Args:
        renderer: Renderer of the scene.
        planned: The planned scene.
        overlays: Paths to draw.

    Returns:
        The image.
    """
    q_start, q_goal = np.array(planned.scene.q_start), np.array(planned.scene.q_goal)
    return renderer.render(q_start, ghost=q_goal, overlays=overlays)


def motion_images(
    renderer: SceneRenderer,
    planned: PlannedScene,
    render: RenderConfig,
    overlays: Sequence[PathOverlay],
) -> Iterator[np.ndarray]:
    """Draws the frames of the motion of a planned scene, the ghost at the goal in each.

    Args:
        renderer: Renderer of the scene.
        planned: The planned scene.
        render: Render config; its playback decides the frames.
        overlays: Paths to draw.

    Yields:
        The image of every frame, from the robot at the start to the robot at the goal.
    """
    q_goal = np.array(planned.scene.q_goal)
    for q in frames_of(planned, render):
        yield renderer.render(q, ghost=q_goal, overlays=overlays)


def frames_of(planned: PlannedScene, render: RenderConfig) -> np.ndarray:
    """The configurations of the frames that show a planned scene in motion.

    Args:
        planned: The planned scene.
        render: Render config; its playback sets speed, frame rate and holds.

    Returns:
        The frames of the playback, shape ``(frames, dof)`` [rad]: the timed
        trajectory in real time, or without one the path after shortcut and
        prune at a constant speed, with the start and the goal at rest for
        the hold time. A scene without a path gives the start at rest, for
        the two hold times.
    """
    waypoints = np.array(planned.scene.q_start)[None, :]
    if planned.shortened is not None:
        waypoints = planned.shortened.waypoints
    return playback_frames(waypoints, render.playback, planned.trajectory)


def outcome_of(planned: PlannedScene) -> dict[str, Any]:
    """What ``metrics.json`` says about a planned scene.

    Args:
        planned: The planned scene.

    Returns:
        JSON-serializable facts: seeds, status and, for a solved scene, the
        waypoint counts, joint-space lengths [rad] and homotopy labels of the
        raw and of the shortened path, and the labels of the spline. For
        every scene: the outcome of the post-processing, the duration of the
        timed trajectory [s], which curve the line of the planned path
        follows and what kind of motion a playback of the scene shows.
    """
    outcome: dict[str, Any] = {
        "scene_seed": planned.scene.seed,
        "planner_seed": planned.planner_seed,
        "status": planned.status.value,
        "iterations": planned.iterations,
    }
    for name, path in (("raw_path", planned.raw), ("shortened_path", planned.shortened)):
        outcome[name] = None
        if path is not None:
            outcome[name] = {
                "waypoints": len(path.waypoints),
                "length": path.length,
                "passages": [passage.value for passage in path.passages],
            }
    trajectory = planned.trajectory
    outcome["spline_passages"] = (
        None
        if planned.spline_passages is None
        else [passage.value for passage in planned.spline_passages]
    )
    outcome["postprocessing"] = (
        None if planned.postprocessing is None else planned.postprocessing.value
    )
    outcome["trajectory_duration"] = None if trajectory is None else trajectory.duration
    if planned.shortened is None:
        outcome["line"], outcome["motion"] = None, NO_MOTION
    elif trajectory is None:
        outcome["line"], outcome["motion"] = PATH_LINE, UNTIMED_MOTION
    else:
        outcome["line"], outcome["motion"] = SPLINE_LINE, TIMED_MOTION
    return outcome


@dataclasses.dataclass(frozen=True)
class EvaluatedQuery:
    """What a run of ``scripts/evaluate.py`` holds of one query.

    Attributes:
        record: Its line of ``queries.jsonl``.
        path: The waypoints of the returned path [rad]; ``None`` without one.
        trajectory: The timed trajectory that the run judged; ``None`` without one.
    """

    record: dict[str, Any]
    path: np.ndarray | None
    trajectory: Trajectory | None


def evaluation_configs(evaluation_run: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reads the configs that decide the scenes and the motions of a finished evaluation run.

    Args:
        evaluation_run: Folder of the run of ``scripts/evaluate.py``.

    Returns:
        The robot, scene, collision and post-processing configs that the run
        stored, as typed configs by their option names; and what it measured:
        its ``method``, ``setting``, ``model`` and ``planner_seed``.

    Raises:
        ReplayError: If the folder is not a finished evaluation run, or does
            not store these configs.
        ConfigError: If the stored configs do not match the schemas of today.
    """
    try:
        stored = yaml.safe_load((evaluation_run / CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise ReplayError(f"cannot read the evaluation run {evaluation_run}: {err}") from err
    if not isinstance(stored, dict) or stored.get("script") != EVALUATION_SCRIPT:
        raise ReplayError(f"{evaluation_run} is not a run of {EVALUATION_SCRIPT}")
    if not (evaluation_run / METRICS_FILE).is_file():
        raise ReplayError(f"{evaluation_run} is not finished: it has no {METRICS_FILE}")
    missing = [option for option in EVALUATION_CONFIGS if option not in stored]
    if missing or not isinstance(stored.get("evaluation"), dict):
        raise ReplayError(
            f"{evaluation_run} does not store its {', '.join(missing) or 'evaluation'} config"
        )
    configs = {
        option: from_dict(DEFAULT_CONFIGS[option][1], stored[option], source=str(evaluation_run))
        for option in EVALUATION_CONFIGS
    }
    measured = {
        "method": stored.get("method"),
        "setting": stored.get("setting"),
        "model": stored.get("model"),
        "planner_seed": stored["evaluation"].get("planner_seed"),
    }
    if not isinstance(measured["planner_seed"], int):
        raise ReplayError(f"{evaluation_run} does not store its planner seed")
    return configs, measured


def evaluation_queries(
    evaluation_run: Path, scene_seeds: Sequence[int]
) -> dict[int, EvaluatedQuery]:
    """Finds what an evaluation run holds of the queries of some scenes.

    Args:
        evaluation_run: Folder of the run of ``scripts/evaluate.py``.
        scene_seeds: Seeds of the scenes that are drawn.

    Returns:
        The record, the path and the trajectory of the query of every scene seed.

    Raises:
        ReplayError: If the queries or the paths of the run cannot be read,
            or the run holds no query of a seed.
    """
    try:
        lines = (evaluation_run / EVALUATION_QUERIES).read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        paths = read_paths(evaluation_run / PATHS_FILE)
    except (OSError, ValueError, StoredPathsError) as err:
        raise ReplayError(f"cannot read the queries of {evaluation_run}: {err}") from err
    by_seed = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("scene_seed"), int):
            raise ReplayError(f"{evaluation_run}: a query without a scene seed")
        by_seed[record["scene_seed"]] = record
    missing = [seed for seed in scene_seeds if seed not in by_seed or seed not in paths]
    if missing:
        raise ReplayError(f"{evaluation_run} holds no query of scene seed(s) {missing}")
    return {
        seed: EvaluatedQuery(by_seed[seed], paths[seed].path, paths[seed].trajectory)
        for seed in scene_seeds
    }


def evaluated_scene(
    configs: dict[str, Any], scene: Scene, query: EvaluatedQuery, planner_seed: int
) -> PlannedScene:
    """The planned scene of a stored query, for drawing.

    Raises:
        ReplayError: If the recorded outcome is not one that the planners
            give, or the stored path does not belong to the scene.
    """
    record = query.record
    try:
        status = PlanStatus(record.get("status"))
        processed = record.get("postprocessing_status")
        postprocessing = None if processed is None else PostProcessStatus(processed)
        return stored_for_display(
            configs["robot"],
            scene,
            configs["collision"],
            REPO_ROOT,
            path=query.path,
            trajectory=query.trajectory,
            status=status,
            postprocessing=postprocessing,
            planner_seed=planner_seed,
        )
    except ValueError as err:
        raise ReplayError(f"scene {scene.seed}: the stored query does not fit: {err}") from err


def evaluation_outcome(record: dict[str, Any]) -> dict[str, Any]:
    """What ``metrics.json`` repeats of the record of a stored query."""
    keys = ("success", "status", "planning_time", "stage", "path_valid", "trajectory_valid")
    return {key: record.get(key) for key in keys}


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, required=True, help="what to produce")
    parser.add_argument("--name", help="name of the run of an offscreen mode, e.g. render_train")
    for option, (default, _) in DEFAULT_CONFIGS.items():
        parser.add_argument(f"--{option}", type=Path, help=f"config file (default: {default})")
    parser.add_argument(
        "--scene-seeds", type=int, nargs="+", required=True, metavar="SEED", help="scene seeds"
    )
    parser.add_argument(
        "--planner-seed",
        type=int,
        help="seed of the search and of the shortcut; not with --evaluation-run",
    )
    parser.add_argument(
        "--raw-path", action="store_true", help="also draw the raw RRT-Connect path"
    )
    parser.add_argument(
        "--class-colors",
        action="store_true",
        help="draw the path in the colour of its homotopy class instead of the one path colour",
    )
    parser.add_argument(
        "--frames-per-second",
        type=int,
        metavar="N",
        help="frames and window mode: frame rate of the motion instead of that of the "
        "render config",
    )
    parser.add_argument(
        "--evaluation-run",
        type=Path,
        metavar="RUN_DIR",
        help="image and frames mode: draw the paths and trajectories that this finished run "
        "of scripts/evaluate.py stored, with its configs and planner seed, instead of planning",
    )
    parser.add_argument(
        "--loops",
        type=int,
        help="window mode: close the window after this many playbacks "
        "(default: play until the window is closed)",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def _check_arguments(args: argparse.Namespace) -> None:
    """Checks the combination of the arguments."""
    if args.evaluation_run is None and args.planner_seed is None:
        raise ReplayError("--planner-seed is needed, unless --evaluation-run gives it")
    if any(seed < 0 for seed in args.scene_seeds) or (args.planner_seed or 0) < 0:
        raise ReplayError("seeds must not be negative")
    if len(set(args.scene_seeds)) != len(args.scene_seeds):
        raise ReplayError("--scene-seeds names a seed twice")
    if args.mode == "window":
        if len(args.scene_seeds) != 1:
            raise ReplayError("the window mode shows one scene: give one scene seed")
        if args.name is not None:
            raise ReplayError(
                "--name belongs to the offscreen modes; the window mode stores nothing"
            )
        if args.loops is not None and args.loops < 1:
            raise ReplayError("--loops must be at least 1")
    else:
        if args.loops is not None:
            raise ReplayError("--loops belongs to the window mode")
        if args.name is None:
            raise ReplayError(f"the {args.mode} mode writes a run and needs --name")
    if args.frames_per_second is not None:
        if args.mode == "image":
            raise ReplayError("--frames-per-second belongs to a motion: the frames or window mode")
        if args.frames_per_second < 1:
            raise ReplayError("--frames-per-second must be at least 1")
    if args.evaluation_run is not None:
        if args.mode == "window":
            raise ReplayError("--evaluation-run draws images or frames: not the window mode")
        given = [
            f"--{option}"
            for option in (*EVALUATION_CONFIGS, "planner", "planner_seed")
            if getattr(args, option) is not None
        ]
        flags = ["--raw-path"] if args.raw_path else []
        if given or flags:
            raise ReplayError(
                "--evaluation-run draws what the run stored, with its configs and planner seed: "
                f"it cannot be combined with {', '.join([*given, *flags]).replace('_', '-')}"
            )


def _warn_if_labels_differ(scene_seed: int, planned: PlannedScene) -> None:
    """Warns if the spline that is drawn passes the box otherwise than the path does."""
    if planned.spline_passages is not None and planned.spline_passages != (
        planned.shortened.passages
    ):
        logger.warning(
            "warning: scene %d: the spline passes the obstacle %s, the path after shortcut "
            "and prune %s; labels and class colours are those of the path",
            scene_seed,
            [passage.value for passage in planned.spline_passages],
            [passage.value for passage in planned.shortened.passages],
        )


def _save(path: Path, image: np.ndarray) -> None:
    """Writes an image to a file that must not exist yet."""
    with path.open("xb") as file:
        mpl_image.imsave(file, image, format="png")


def _play_in_window(
    renderer: SceneRenderer,
    planned: PlannedScene,
    render: RenderConfig,
    overlays: Sequence[PathOverlay],
    loops: int | None,
) -> None:
    """Plays the motion of a planned scene in a viewer window until it is closed."""
    import mujoco.viewer  # Needs a display; imported only where a window is opened.

    q_goal = np.array(planned.scene.q_goal)
    frames = frames_of(planned, render)
    frame_time = 1.0 / render.playback.frames_per_second
    try:
        viewer = mujoco.viewer.launch_passive(
            renderer.model, renderer.data, show_left_ui=False, show_right_ui=False
        )
    except RuntimeError as err:
        raise ReplayError(f"cannot open a viewer window: {err}") from err
    with viewer:
        camera = renderer.camera()
        with viewer.lock():
            viewer.cam.type = camera.type
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
            viewer.opt.sitegroup[:] = renderer.option.sitegroup
        played = 0
        while viewer.is_running() and (loops is None or played < loops):
            for q in frames:
                if not viewer.is_running():
                    break
                shown = time.perf_counter()
                with viewer.lock():
                    renderer.set_configuration(q)
                    # Again for every frame: which edges of the box are seen depends on
                    # the camera, which can be moved in the window.
                    viewer.user_scn.ngeom = 0
                    renderer.decorate(viewer.user_scn, q_goal, overlays, camera=viewer.cam)
                viewer.sync()
                time.sleep(max(0.0, frame_time - (time.perf_counter() - shown)))
            played += 1


def main(argv: list[str] | None = None) -> int:
    """Renders the scenes.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        _check_arguments(args)
        configs = {
            option: load_config(getattr(args, option) or CONFIGS_DIR / default, schema)
            for option, (default, schema) in DEFAULT_CONFIGS.items()
        }
        evaluated: dict[int, EvaluatedQuery] = {}
        measured: dict[str, Any] | None = None
        if args.evaluation_run is not None:
            stored_configs, measured = evaluation_configs(args.evaluation_run)
            configs |= stored_configs
            evaluated = evaluation_queries(args.evaluation_run, args.scene_seeds)
            args.planner_seed = measured["planner_seed"]
        if args.frames_per_second is not None:
            playback = dataclasses.replace(
                configs["render"].playback, frames_per_second=args.frames_per_second
            )
            configs["render"] = dataclasses.replace(configs["render"], playback=playback)
        if args.class_colors:
            overlay = dataclasses.replace(configs["render"].overlay, color_path_by_class=True)
            configs["render"] = dataclasses.replace(configs["render"], overlay=overlay)
        generator = SceneGenerator(
            configs["robot"], configs["scenes"], configs["collision"], REPO_ROOT
        )
        run_dir = None
        if args.mode != "window":
            config = {
                "script": Path(__file__).name,
                "mode": args.mode,
                "scene_seeds": args.scene_seeds,
                "planner_seed": args.planner_seed,
                "raw_path": args.raw_path,
                # The searches end at the iteration limit; planner.time_limit is not applied.
                "time_limit_applied": False,
                **{option: to_data(loaded) for option, loaded in configs.items()},
            }
            if args.evaluation_run is not None:
                # Nothing is planned: the planner config plays no part.
                del config["planner"], config["time_limit_applied"]
                config["evaluation_run"] = {"run": args.evaluation_run.name, **measured}
            run_dir = create_run(
                args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT
            )
    # Config and robot model errors are ValueErrors, and so is a scene config that the
    # generator refuses.
    except (OSError, ReplayError, RunError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    return _render(args, configs, generator, run_dir, evaluated)


def _render(
    args: argparse.Namespace,
    configs: dict[str, Any],
    generator: SceneGenerator,
    run_dir: Path | None,
    evaluated: dict[int, EvaluatedQuery],
) -> int:
    """Plans, or takes from an evaluation run, and draws every scene; returns the exit code."""
    robot, render = configs["robot"], configs["render"]
    outcomes = []
    for scene_seed in args.scene_seeds:
        try:
            scene = generator.generate(scene_seed)
        except SceneGenerationError as err:
            logger.error("error: %s", err)
            return 1
        if scene_seed in evaluated:
            try:
                planned = evaluated_scene(configs, scene, evaluated[scene_seed], args.planner_seed)
            except ReplayError as err:
                logger.error("error: %s", err)
                return 1
        else:
            planned = plan_for_display(
                robot,
                scene,
                configs["collision"],
                configs["planner"],
                REPO_ROOT,
                planner_seed=args.planner_seed,
                postprocessing=configs["postprocessing"],
            )
        outcome = outcome_of(planned)
        if scene_seed in evaluated:
            outcome["evaluation_query"] = evaluation_outcome(evaluated[scene_seed].record)
        if planned.shortened is None and scene_seed in evaluated:
            logger.warning(
                "warning: scene %d: no path (%s in the evaluation run); it is drawn without "
                "a path and without a motion",
                scene_seed,
                planned.status.value,
            )
        elif planned.shortened is None:
            logger.warning(
                "warning: scene %d: no path (%s after %d samples); it is drawn without a "
                "path and without a motion",
                scene_seed,
                planned.status.value,
                planned.iterations,
            )
        else:
            logger.info(
                "scene %d: %s, passages %s",
                scene_seed,
                planned.status.value,
                [passage.value for passage in planned.shortened.passages],
            )
            if planned.trajectory is None:
                logger.warning(
                    "warning: scene %d: no timed trajectory (post-processing: %s); it is "
                    "drawn and played with the path after shortcut and prune",
                    scene_seed,
                    outcome["postprocessing"],
                )
            else:
                _warn_if_labels_differ(scene_seed, planned)
        drawing = drawing_of(planned, render, with_raw_path=args.raw_path)
        overlays = drawing.overlays
        with SceneRenderer(robot, scene, render, REPO_ROOT) as renderer:
            renderer.frame(drawing.shown, overlays)
            if run_dir is None:
                try:
                    _play_in_window(renderer, planned, render, overlays, args.loops)
                except ReplayError as err:
                    logger.error("error: %s", err)
                    return 1
            elif args.mode == "image":
                target = Path(FIGURES_DIR) / f"scene_{scene_seed:04d}.png"
                (run_dir / FIGURES_DIR).mkdir(exist_ok=True)
                _save(run_dir / target, still_image(renderer, planned, overlays))
                outcome["image"] = target.as_posix()
            else:
                target = Path(FRAMES_DIR) / f"scene_{scene_seed:04d}"
                (run_dir / target).mkdir(parents=True)
                count = 0
                for image in motion_images(renderer, planned, render, overlays):
                    _save(run_dir / target / f"frame_{count:04d}.png", image)
                    count += 1
                outcome["frames"] = {"directory": target.as_posix(), "count": count}
        outcomes.append(outcome)

    if run_dir is not None:
        write_json(run_dir / METRICS_FILE, {"scenes": outcomes})
        logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
