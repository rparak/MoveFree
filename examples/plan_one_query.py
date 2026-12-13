"""Plans one query with each of the three methods and replays one result.

A scene of the final test is generated from its seed, and RRT-Connect (baseline),
MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE) plan from its start to its goal.
Every method hands its geometric path to the same post-processing: a spline, timed
with TOPP-RA within the joint velocity and acceleration limits. Planning time ends
at the geometric path. The table shows, for each method, the outcome, the planning
time, the number of waypoints and the duration of the timed trajectory. Each method
plans one query here, so each time includes the start-up of the method's libraries;
examples/benchmark.py measures planning times over many queries.

``--replay`` then plays the motion of one method in the MuJoCo viewer, in real time
and in a loop, until the window is closed. On macOS the viewer must run on the main
thread: start the example with ``mjpython`` instead of ``python``.

The learned methods need a trained model: by default the released CVAE model of
training seed 0, which ``python scripts/fetch_models.py --release
configs/release/v1.0.0.yaml`` puts under ``runs/``; ``--training-run`` names
another one, such as one of examples/dataset_and_training.py. The learned methods
are named by the kind of that model, CVAE or MSE.

Usage:
    python examples/plan_one_query.py
    python examples/plan_one_query.py --scene-seed 121580 --training-run runs/<run>
    mjpython examples/plan_one_query.py --replay il_hybrid
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movefree.config import (
    CollisionConfig,
    ILHybridPlannerConfig,
    ILPlannerConfig,
    PostProcessingConfig,
    RenderConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    display_name,
    load_config,
)
from movefree.hybrid import STAGE, load_il_hybrid_planner, load_il_planner
from movefree.learning import CheckpointError, TrainedRunError, load_trained_run
from movefree.planning import PlanResult, RRTConnectPlanner
from movefree.scenes import Scene, SceneGenerator
from movefree.viz import (
    SceneRenderer,
    ViewerWindowError,
    planned_path_overlay,
    play_in_window,
    playback_frames,
    stored_for_display,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
# A scene of the final test that the README image of "How it works" shows
# (configs/viz/how_it_works.yaml).
DEFAULT_SCENE_SEED = 121006
METHODS = ("rrt_connect", "il", "il_hybrid")
# How MoveFree-IL-Hybrid came to its path.
STAGES = {"check": "candidate passed", "repair": "repaired", "fallback": "fell back"}
RELEASE_HINT = (
    "fetch the released models with: "
    "python scripts/fetch_models.py --release configs/release/v1.0.0.yaml"
)


@dataclass(frozen=True)
class Configs:
    """The configs that planning one query needs, and the kind of the trained model."""

    robot: RobotConfig
    scenes: SceneConfig
    collision: CollisionConfig
    postprocessing: PostProcessingConfig
    rrt_connect: RRTConnectPlannerConfig
    il: ILPlannerConfig
    il_hybrid: ILHybridPlannerConfig
    model_kind: str

    def name(self, method: str) -> str:
        """The display name of a method, such as ``MoveFree-IL-Hybrid (CVAE)``."""
        return display_name(method, None if method == "rrt_connect" else self.model_kind)


def load_configs(training_run: Path | None = None) -> Configs:
    """Loads the published configs, with another trained model if one is given.

    Args:
        training_run: Training run of the model of the learned methods, absolute
            or relative to the repository; ``None`` for the released model.

    Returns:
        The configs.

    Raises:
        TrainedRunError: If the training run is not a finished run of
            ``scripts/train.py``.
    """
    il = load_config(CONFIGS_DIR / "planners" / "il.yaml", ILPlannerConfig)
    il_hybrid = load_config(CONFIGS_DIR / "planners" / "il_hybrid.yaml", ILHybridPlannerConfig)
    if training_run is not None:
        il = dataclasses.replace(il, training_run=training_run)
        il_hybrid = dataclasses.replace(il_hybrid, training_run=training_run)
    return Configs(
        robot=load_config(CONFIGS_DIR / "robots" / "ur5e.yaml", RobotConfig),
        scenes=load_config(CONFIGS_DIR / "scenes" / "train.yaml", SceneConfig),
        collision=load_config(CONFIGS_DIR / "collision" / "checker.yaml", CollisionConfig),
        postprocessing=load_config(
            CONFIGS_DIR / "planners" / "postprocessing.yaml", PostProcessingConfig
        ),
        rrt_connect=load_config(
            CONFIGS_DIR / "planners" / "rrt_connect.yaml", RRTConnectPlannerConfig
        ),
        il=il,
        il_hybrid=il_hybrid,
        model_kind=load_trained_run(REPO_ROOT / il.training_run).training.model,
    )


def plan_all(configs: Configs, scene: Scene, planner_seed: int) -> dict[str, PlanResult]:
    """Plans the query of a scene with every method.

    Args:
        configs: The configs.
        scene: The scene, with its start and goal configuration.
        planner_seed: Seed of every query.

    Returns:
        The result of every method, by its name in ``METHODS``.
    """
    common = (configs.robot, configs.collision)
    planners = {
        "rrt_connect": (
            RRTConnectPlanner(*common, configs.rrt_connect, REPO_ROOT, configs.postprocessing),
            configs.rrt_connect.time_limit,
        ),
        "il": (
            load_il_planner(*common, configs.il, REPO_ROOT, configs.postprocessing),
            configs.il.time_limit,
        ),
        "il_hybrid": (
            load_il_hybrid_planner(*common, configs.il_hybrid, REPO_ROOT, configs.postprocessing),
            configs.il_hybrid.time_limit,
        ),
    }
    q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
    return {
        method: planner.plan(q_start, q_goal, scene, time_limit, seed=planner_seed)
        for method, (planner, time_limit) in planners.items()
    }


def table(configs: Configs, results: dict[str, PlanResult]) -> str:
    """The results as a table of plain text, with the display names of the methods."""
    rows = [("Method", "Outcome", "Planning time", "Waypoints", "Duration")]
    for method, result in results.items():
        outcome = result.status.value
        if STAGE in result.details:
            outcome += f", {STAGES[result.details[STAGE]]}"
        rows.append(
            (
                configs.name(method),
                outcome,
                f"{result.planning_time * 1e3:.1f} ms",
                "-" if result.path is None else str(len(result.path)),
                "-" if result.duration is None else f"{result.duration:.2f} s",
            )
        )
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


def replay(configs: Configs, scene: Scene, result: PlanResult, planner_seed: int) -> None:
    """Plays the motion of a result in the MuJoCo viewer until the window is closed.

    Args:
        configs: The configs.
        scene: The scene of the query.
        result: The result to play; it must have a path.
        planner_seed: Seed of the query.

    Raises:
        ViewerWindowError: If no viewer window can be opened.
    """
    render = load_config(CONFIGS_DIR / "viz" / "render.yaml", RenderConfig)
    planned = stored_for_display(
        configs.robot,
        scene,
        configs.collision,
        REPO_ROOT,
        path=result.path,
        trajectory=result.trajectory,
        status=result.status,
        postprocessing=None if result.postprocessing is None else result.postprocessing.status,
        planner_seed=planner_seed,
    )
    shown = planned.shortened
    line = shown.tool_positions if planned.spline_positions is None else planned.spline_positions
    overlays = [planned_path_overlay(render, line, shown.waypoint_positions, None)]
    frames = playback_frames(shown.waypoints, render.playback, planned.trajectory)
    q_goal = np.array(scene.q_goal)
    with SceneRenderer(configs.robot, scene, render, REPO_ROOT) as renderer:
        renderer.frame([np.array(scene.q_start), q_goal, *frames], overlays)
        play_in_window(renderer, frames, q_goal, overlays, render.playback.frames_per_second)


def main(argv: list[str] | None = None) -> int:
    """Plans one query with every method, prints the table and, if asked, replays one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scene-seed",
        type=int,
        default=DEFAULT_SCENE_SEED,
        help=f"seed of the scene (default: {DEFAULT_SCENE_SEED}, a scene of the final test)",
    )
    parser.add_argument("--planner-seed", type=int, default=0, help="seed of every query")
    parser.add_argument(
        "--training-run",
        type=Path,
        help="training run of the learned methods (default: the released CVAE model)",
    )
    parser.add_argument(
        "--replay", choices=METHODS, help="play the motion of this method in the viewer"
    )
    args = parser.parse_args(argv)

    training_run = None if args.training_run is None else args.training_run.resolve()
    try:
        configs = load_configs(training_run)
    except (TrainedRunError, CheckpointError) as err:
        print(f"error: {err}", file=sys.stderr)
        if training_run is None:
            print(RELEASE_HINT, file=sys.stderr)
        return 1
    scene = SceneGenerator(configs.robot, configs.scenes, configs.collision, REPO_ROOT).generate(
        args.scene_seed
    )
    results = plan_all(configs, scene, args.planner_seed)
    print(f"Scene {args.scene_seed}, planner seed {args.planner_seed}\n")
    print(table(configs, results))
    if args.replay is not None:
        result = results[args.replay]
        if result.path is None:
            print(
                f"\n{configs.name(args.replay)} found no path: nothing to replay", file=sys.stderr
            )
            return 1
        try:
            replay(configs, scene, result, args.planner_seed)
        except ViewerWindowError as err:
            print(f"error: {err}; on macOS, start the example with mjpython", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
