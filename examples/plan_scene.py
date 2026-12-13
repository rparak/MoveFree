"""Plans a motion of the UR5e from A to B around a box, and shows it: a tutorial.

Read it top to bottom: the tutorial is the first function, ``plan_and_show``; the
command line follows below it. MoveFree-IL and MoveFree-IL-Hybrid need a trained
model, by default the released one:
python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models
A scene of your own may lie outside the scenes the model was trained on; there
MoveFree-IL can fail, and MoveFree-IL-Hybrid recovers by repair or by fallback.
Each method plans one query here, so its planning time includes its start-up;
examples/benchmark.py measures planning times over many queries.

    python examples/plan_scene.py --seed 121006         # a scene of the generator, by its seed
    python examples/plan_scene.py --own-scene           # the scene defined below
    mjpython examples/plan_scene.py --method il-hybrid --replay   # mjpython on macOS
    python examples/plan_scene.py --image /tmp/scene.png          # without a display
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from movefree.config import ReleaseConfig, RenderConfig, display_name, load_config
from movefree.hybrid import STAGE
from movefree.learning import CheckpointError, TrainedRunError, load_trained_run
from movefree.planning import build_planning_scene
from movefree.scenes import Obstacle, Scene, SceneGenerationError
from movefree.setup import REPOSITORY_CONFIGS, load_setup
from movefree.viz import SceneRenderer, ViewerWindowError, play_in_window, result_motion

# The seed of every query: the same seed gives the same path.
PLANNER_SEED = 0
# A scene of the final test, the one of the README image of "How it works".
DEFAULT_SCENE_SEED = 121006

# Your own scene: A and B as joint angles [rad], and one box: its center [m], its
# full size along its own axes (thickness, width, height) [m] and its yaw [rad].
# Here the tool points down at A and B, and the box stands on the floor between them.
OWN_SCENE = Scene(
    q_start=(-0.5, -1.0, 1.9, -2.47, -1.57, 0.0),
    q_goal=(1.0, -1.0, 1.9, -2.47, -1.57, 0.0),
    obstacles=(Obstacle(position=(-0.38, -0.2, 0.175), size=(0.06, 0.3, 0.35), yaw=-1.09),),
)


def plan_and_show(args: argparse.Namespace) -> int:
    """Plans the query of a scene with the chosen methods and shows the last result."""
    # 1. The configs of this repository: the robot, the shared collision checker, the
    #    scene generator and the post-processing that every method shares.
    setup = load_setup()

    # 2. The scene: a random one (A, B and a box on the direct motion), or your own.
    #    A start or goal outside the joint limits or in collision is refused.
    scene = OWN_SCENE if args.own_scene else setup.random_scene(args.seed)
    checked = build_planning_scene(setup.robot, setup.collision, scene.obstacles, setup.root)
    for label, q in (("start", scene.q_start), ("goal", scene.q_goal)):
        if not checked.robot.within_limits(np.array(q)):
            sys.exit(f"error: the {label} is outside the joint limits")
        if not checked.checker.is_free(np.array(q)):
            sys.exit(f"error: the {label} is in collision (or closer than the safety margin)")
    if args.own_scene:
        print("Your own scene may lie outside the training scenes: there MoveFree-IL can fail,")
        print("and MoveFree-IL-Hybrid recovers by repairing the path or by falling back.\n")

    # 3. Plan with each method. A learned one loads its model when it is built, and is
    #    named by the kind of that model, CVAE or MSE.
    for method in METHODS if args.method == "all" else (args.method,):
        name = method.replace("-", "_")
        trained = None if name == "rrt_connect" else args.training_run
        planner = setup.planner(name, training_run=trained)
        limit = setup.time_limit(name)
        result = planner.plan(scene.q_start, scene.q_goal, scene, limit, seed=PLANNER_SEED)
        kind = None
        if name != "rrt_connect":
            run = setup.planner_config(name, training_run=trained).training_run
            kind = load_trained_run(setup.root / run).training.model
        label = display_name(name, kind)

        # 4. The result: its status (with the stage of MoveFree-IL-Hybrid), the time to
        #    the geometric path, and the duration of the timed motion.
        status = result.status.value
        if STAGE in result.details:
            status += f", {STAGES[result.details[STAGE]]}"
        duration = "-" if result.duration is None else f"{result.duration:.2f} s"
        planning = f"{result.planning_time * 1e3:.1f} ms"
        print(f"{label:26} {status:28} planning {planning:>9}   motion {duration}")

    # 5. Show the last result: played in the viewer, or saved as an image.
    if not (args.replay or args.image):
        return 0
    if result.path is None:
        sys.exit(f"error: {label} found no path to show")
    render = load_config(setup.configs_dir / "viz/render.yaml", RenderConfig)
    motion = result_motion(setup.robot, scene, setup.collision, render, result, setup.root)
    with SceneRenderer(setup.robot, scene, render, setup.root) as renderer:
        renderer.frame(motion.shown, motion.overlays)
        if args.image:
            image = renderer.render(motion.frames[0], motion.goal, motion.overlays)
            Image.fromarray(image).save(args.image)
            print(f"\nWrote {args.image}")
        else:
            fps = render.playback.frames_per_second
            play_in_window(renderer, motion.frames, motion.goal, motion.overlays, fps)
    return 0


# The command line, below the tutorial.

METHODS = ("rrt-connect", "il", "il-hybrid")
STAGES = {"check": "candidate passed", "repair": "repaired", "fallback": "fell back"}
FETCH = "python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models"
RELEASE_CONFIG = REPOSITORY_CONFIGS / "release/v1.0.0.yaml"


def main(argv: list[str] | None = None) -> int:
    """Reads the command line, plans and shows; ends with a one-line error if it cannot."""
    released = load_config(RELEASE_CONFIG, ReleaseConfig).models
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="released models (--training-run runs/<name>; the first is the default):\n  "
        + "\n  ".join(released),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    scene_choice = parser.add_mutually_exclusive_group()
    scene_choice.add_argument(
        "--seed", type=int, default=DEFAULT_SCENE_SEED, help="seed of a scene of the generator"
    )
    scene_choice.add_argument("--own-scene", action="store_true", help="plan in OWN_SCENE")
    parser.add_argument(
        "--method", choices=(*METHODS, "all"), default="all", help="the method, or all three"
    )
    parser.add_argument(
        "--training-run",
        type=Path,
        help="model of MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE): a run folder, "
        "absolute or relative to the repository root",
    )
    parser.add_argument("--replay", action="store_true", help="play the motion in the viewer")
    parser.add_argument("--image", type=Path, help="save an image (.png or .jpg) to this file")
    args = parser.parse_args(argv)
    if args.image and not args.image.resolve().parent.is_dir():
        parser.error(f"--image: the folder {args.image.parent} does not exist")
    if args.image and args.image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        parser.error("--image: the file must end in .png or .jpg")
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
