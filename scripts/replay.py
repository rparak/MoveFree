"""Renders scenes with a planned path, as images, frame sequences or in a window.

For every scene seed the scene is generated from the scene config, a path is
searched with RRT-Connect and shortened by shortcut and prune (both without a
time limit, so what a picture shows is a pure function of its seeds), and the scene is
drawn: the robot at the start, a see-through ghost of the robot at the goal,
the box, the floor, the tool path of the shortened path as a line in the
colour of its homotopy label, and its waypoints as markers. ``--raw-path``
adds the raw search path as a thin grey line.

Modes:

* ``image``: one still image per scene, offscreen.
* ``frames``: the motion along the path as a sequence of images, offscreen.
* ``window``: the motion played in a viewer window, in a loop. Nothing is
  stored. On macOS this mode must be started with ``mjpython`` instead of
  ``python``, because the viewer has to run on the main thread there.

Until the spline and the time parametrization exist, the motion is played at a
constant joint-space speed along the straight segments of the path
(``playback`` in the render config); it is not a timed trajectory.

The offscreen modes write a new run folder under ``runs/``: the resolved
configuration, the git commit, the environment, the images under ``figures/``
or ``frames/`` and, last, ``metrics.json`` with the outcome of every scene.

Usage:
    python scripts/replay.py --mode image --name render_train --scene-seeds 0 1 2
        --planner-seed 0
    python scripts/replay.py --mode frames --name frames_ood
        --scenes configs/scenes/ood.yaml --scene-seeds 3 --planner-seed 0 --raw-path
    mjpython scripts/replay.py --mode window --scene-seeds 0 --planner-seed 0
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import image as mpl_image

from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.config import (
    CollisionConfig,
    ConfigError,
    RenderConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    load_config,
    to_data,
)
from movefree.robots.model import RobotModelError
from movefree.scenes import SceneGenerationError, SceneGenerator
from movefree.viz import (
    PathOverlay,
    PlannedScene,
    SceneRenderer,
    plan_for_display,
    planned_path_overlay,
    playback_frames,
    raw_path_overlay,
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
    "render": (Path("viz") / "render.yaml", RenderConfig),
}
TIMING_NOTE = (
    "constant joint-space speed along the straight segments of the path; "
    "not a timed trajectory (no spline, no TOPP-RA yet)"
)

logger = logging.getLogger("replay")


class ReplayError(RuntimeError):
    """Raised when a replay cannot be started."""


def overlays_of(
    planned: PlannedScene, render: RenderConfig, with_raw_path: bool
) -> list[PathOverlay]:
    """The paths to draw for a planned scene: the shortened path and, if asked, the raw one.

    Args:
        planned: The planned scene.
        render: Render config.
        with_raw_path: Also draw the raw search path.

    Returns:
        The overlays, the raw path first so that the shortened one is drawn
        over it; empty if the search found no path.
    """
    if planned.raw is None or planned.shortened is None:
        return []
    overlays = []
    if with_raw_path:
        overlays.append(raw_path_overlay(render, planned.raw.tool_positions))
    # A scene has one box; the label against it colours the path.
    passage = planned.shortened.passages[0] if planned.shortened.passages else None
    overlays.append(
        planned_path_overlay(
            render,
            planned.shortened.tool_positions,
            planned.shortened.waypoint_positions,
            passage,
        )
    )
    return overlays


def frames_of(planned: PlannedScene, render: RenderConfig) -> np.ndarray:
    """The configurations of the frames that show a planned scene in motion.

    Args:
        planned: The planned scene.
        render: Render config; its playback sets speed, frame rate and holds.

    Returns:
        The frames of the playback along the shortened path, shape
        ``(frames, dof)`` [rad]. A scene without a path gives the start at
        rest, for the two hold times.
    """
    waypoints = np.array(planned.scene.q_start)[None, :]
    if planned.shortened is not None:
        waypoints = planned.shortened.waypoints
    return playback_frames(waypoints, render.playback)


def outcome_of(planned: PlannedScene) -> dict[str, Any]:
    """What ``metrics.json`` says about a planned scene.

    Args:
        planned: The planned scene.

    Returns:
        JSON-serializable facts: seeds, status and, for a solved scene, the
        waypoint counts, joint-space lengths [rad] and homotopy labels of the
        raw and of the shortened path.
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
    return outcome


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
        "--planner-seed", type=int, required=True, help="seed of the search and of the shortcut"
    )
    parser.add_argument(
        "--raw-path", action="store_true", help="also draw the raw RRT-Connect path"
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
    if any(seed < 0 for seed in args.scene_seeds) or args.planner_seed < 0:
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
        if args.name is None:
            raise ReplayError(f"the {args.mode} mode writes a run and needs --name")
        if args.loops is not None:
            raise ReplayError("--loops belongs to the window mode")


def _save(path: Path, image: np.ndarray) -> None:
    """Writes an image to a file that must not exist yet."""
    with path.open("xb") as file:
        mpl_image.imsave(file, image, format="png")


def _play_in_window(
    renderer: SceneRenderer, planned: PlannedScene, args: argparse.Namespace, render: RenderConfig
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
            viewer.user_scn.ngeom = 0
            renderer.decorate(viewer.user_scn, q_goal, overlays_of(planned, render, args.raw_path))
        played = 0
        while viewer.is_running() and (args.loops is None or played < args.loops):
            for q in frames:
                if not viewer.is_running():
                    break
                shown = time.perf_counter()
                with viewer.lock():
                    renderer.set_configuration(q)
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
        robot, render = configs["robot"], configs["render"]
        generator = SceneGenerator(robot, configs["scenes"], configs["collision"], REPO_ROOT)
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
            run_dir = create_run(
                args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT
            )
    except (ConfigError, ReplayError, RobotModelError, RunError) as err:
        logger.error("error: %s", err)
        return 1

    outcomes = []
    for scene_seed in args.scene_seeds:
        try:
            scene = generator.generate(scene_seed)
        except SceneGenerationError as err:
            logger.error("error: %s", err)
            return 1
        planned = plan_for_display(
            robot,
            scene,
            configs["collision"],
            configs["planner"],
            REPO_ROOT,
            planner_seed=args.planner_seed,
        )
        outcome = outcome_of(planned)
        if planned.shortened is None:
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
        overlays = overlays_of(planned, render, args.raw_path)
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        with SceneRenderer(robot, scene, render, REPO_ROOT) as renderer:
            if run_dir is None:
                try:
                    _play_in_window(renderer, planned, args, render)
                except ReplayError as err:
                    logger.error("error: %s", err)
                    return 1
            elif args.mode == "image":
                target = Path(FIGURES_DIR) / f"scene_{scene_seed:04d}.png"
                (run_dir / FIGURES_DIR).mkdir(exist_ok=True)
                _save(run_dir / target, renderer.render(q_start, q_goal, overlays))
                outcome["image"] = target.as_posix()
            else:
                target = Path(FRAMES_DIR) / f"scene_{scene_seed:04d}"
                (run_dir / target).mkdir(parents=True)
                frames = frames_of(planned, render)
                for index, q in enumerate(frames):
                    image = renderer.render(q, q_goal, overlays)
                    _save(run_dir / target / f"frame_{index:04d}.png", image)
                outcome["frames"] = {"directory": target.as_posix(), "count": len(frames)}
        outcomes.append(outcome)

    if run_dir is not None:
        metrics: dict[str, Any] = {"scenes": outcomes}
        if args.mode == "frames":
            metrics["timing"] = TIMING_NOTE
        write_json(run_dir / METRICS_FILE, metrics)
        logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
