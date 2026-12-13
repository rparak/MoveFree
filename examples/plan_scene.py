"""Plans a motion of the UR5e from A to B around a box, and shows it: a tutorial.

Read it top to bottom. MoveFree-IL and MoveFree-IL-Hybrid need a trained model, by
default the released one: python scripts/fetch_models.py --release configs/release/v1.0.0.yaml
A scene of your own may lie outside the scenes the model was trained on; there
MoveFree-IL can fail, and MoveFree-IL-Hybrid recovers by repair or by fallback.
Each method plans one query here, so its planning time includes its start-up;
examples/benchmark.py measures planning times over many queries.

    python examples/plan_scene.py --seed 121006         # a random scene
    python examples/plan_scene.py --own-scene           # the scene defined below
    mjpython examples/plan_scene.py --method il-hybrid --replay   # mjpython on macOS
    python examples/plan_scene.py --image /tmp/scene.png          # without a display
"""

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import TypeVar

import numpy as np
from PIL import Image

from movefree.config import (
    CollisionConfig,
    ILHybridPlannerConfig,
    ILPlannerConfig,
    PostProcessingConfig,
    ReleaseConfig,
    RenderConfig,
    RobotConfig,
    RRTConnectPlannerConfig,
    SceneConfig,
    display_name,
    load_config,
)
from movefree.hybrid import STAGE, load_il_hybrid_planner, load_il_planner
from movefree.learning import CheckpointError, TrainedRunError, load_trained_run
from movefree.planning import RRTConnectPlanner, build_planning_scene
from movefree.scenes import Obstacle, Scene, SceneGenerationError, SceneGenerator
from movefree.viz import SceneRenderer, ViewerWindowError, play_in_window, result_motion

ROOT = Path(__file__).resolve().parents[1]
Config = TypeVar("Config")
METHODS = ("rrt-connect", "il", "il-hybrid")
# The seed of every query: the same seed gives the same path.
PLANNER_SEED = 0
# A scene of the final test, the one of the README image of "How it works".
DEFAULT_SCENE_SEED = 121006
STAGES = {"check": "candidate passed", "repair": "repaired", "fallback": "fell back"}
FETCH = "python scripts/fetch_models.py --release configs/release/v1.0.0.yaml"

# Your own scene: A and B as joint angles [rad], and one box: its center [m], its
# full size along its own axes (thickness, width, height) [m] and its yaw [rad].
# Here the tool points down at A and B, and the box stands on the floor between them.
OWN_SCENE = Scene(
    q_start=(-0.5, -1.0, 1.9, -2.47, -1.57, 0.0),
    q_goal=(1.0, -1.0, 1.9, -2.47, -1.57, 0.0),
    obstacles=(Obstacle(position=(-0.38, -0.2, 0.175), size=(0.06, 0.3, 0.35), yaw=-1.09),),
)


def load(name: str, schema: type[Config]) -> Config:
    """Loads a config of configs/: every parameter of MoveFree lives there."""
    return load_config(ROOT / "configs" / name, schema)


def plan_and_show(args: argparse.Namespace) -> int:
    """Plans the query of a scene with the chosen methods and shows the last result."""
    # 1. The robot, the shared collision checker and the post-processing of every method.
    robot = load("robots/ur5e.yaml", RobotConfig)
    collision = load("collision/checker.yaml", CollisionConfig)
    post = load("planners/postprocessing.yaml", PostProcessingConfig)

    # 2. The scene: a random one (A, B and a box on the direct motion), or your own.
    generator = SceneGenerator(robot, load("scenes/train.yaml", SceneConfig), collision, ROOT)
    scene = OWN_SCENE if args.own_scene else generator.generate(args.seed)
    checked = build_planning_scene(robot, collision, scene.obstacles, ROOT)
    for label, q in (("start", scene.q_start), ("goal", scene.q_goal)):
        if not checked.robot.within_limits(np.array(q)):
            sys.exit(f"error: the {label} is outside the joint limits")
        if not checked.checker.is_free(np.array(q)):
            sys.exit(f"error: the {label} is in collision (or closer than the safety margin)")
    if args.own_scene:
        print("Your own scene may lie outside the training scenes: there MoveFree-IL can fail,")
        print("and MoveFree-IL-Hybrid recovers by repairing the path or by falling back.\n")

    # 3. The planners, each with its config. The learned ones load the trained model.
    configs = {
        "rrt-connect": load("planners/rrt_connect.yaml", RRTConnectPlannerConfig),
        "il": load("planners/il.yaml", ILPlannerConfig),
        "il-hybrid": load("planners/il_hybrid.yaml", ILHybridPlannerConfig),
    }
    if args.training_run is not None:
        for method in ("il", "il-hybrid"):
            configs[method] = dataclasses.replace(configs[method], training_run=args.training_run)
    builders = {
        "rrt-connect": RRTConnectPlanner,
        "il": load_il_planner,
        "il-hybrid": load_il_hybrid_planner,
    }

    # 4. Plan. The learned methods are named by the kind of their model, CVAE or MSE.
    q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
    for method in METHODS if args.method == "all" else (args.method,):
        config = configs[method]
        planner = builders[method](robot, collision, config, ROOT, post)
        result = planner.plan(q_start, q_goal, scene, config.time_limit, seed=PLANNER_SEED)
        kind = None
        if method != "rrt-connect":
            kind = load_trained_run(ROOT / config.training_run).training.model
        name = display_name(method.replace("-", "_"), kind)
        status = result.status.value
        if STAGE in result.details:
            status += f", {STAGES[result.details[STAGE]]}"
        duration = "-" if result.duration is None else f"{result.duration:.2f} s"
        planning = f"{result.planning_time * 1e3:.1f} ms"
        print(f"{name:26} {status:28} planning {planning:>9}   motion {duration}")

    # 5. Show the last result: played in the viewer, or saved as an image.
    if not (args.replay or args.image):
        return 0
    if result.path is None:
        sys.exit(f"error: {name} found no path to show")
    render = load("viz/render.yaml", RenderConfig)
    motion = result_motion(robot, scene, collision, render, result, ROOT)
    with SceneRenderer(robot, scene, render, ROOT) as renderer:
        renderer.frame(motion.shown, motion.overlays)
        if args.image:
            image = renderer.render(motion.frames[0], motion.goal, motion.overlays)
            Image.fromarray(image).save(args.image)
            print(f"\nWrote {args.image}")
        else:
            fps = render.playback.frames_per_second
            play_in_window(renderer, motion.frames, motion.goal, motion.overlays, fps)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Reads the command line, plans and shows; ends with a one-line error if it cannot."""
    released = load("release/v1.0.0.yaml", ReleaseConfig).models
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="released models (--training-run runs/<name>; the first is the default):\n  "
        + "\n  ".join(released),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    scene_choice = parser.add_mutually_exclusive_group()
    scene_choice.add_argument("--seed", type=int, default=DEFAULT_SCENE_SEED, help="random scene")
    scene_choice.add_argument("--own-scene", action="store_true", help="plan in OWN_SCENE")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--training-run", type=Path, help="model of MoveFree-IL and -Hybrid")
    parser.add_argument("--replay", action="store_true", help="play the motion in the viewer")
    parser.add_argument("--image", type=Path, help="save an image (.png or .jpg) to this file")
    args = parser.parse_args(argv)
    if args.image and not args.image.resolve().parent.is_dir():
        parser.error(f"--image: the folder {args.image.parent} does not exist")
    if args.image and args.image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        parser.error("--image: the file must end in .png or .jpg")
    if args.training_run is not None:
        args.training_run = args.training_run.resolve()
    try:
        return plan_and_show(args)
    except (TrainedRunError, CheckpointError) as err:
        hint = f"; fetch the released models with: {FETCH}" if args.training_run is None else ""
        sys.exit(f"error: {err}{hint}")
    # The viewer, the robot model (fetch_models.py) or a seed without a valid scene.
    except (SceneGenerationError, ValueError, ViewerWindowError) as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    sys.exit(main())
