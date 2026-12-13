"""Plans a motion of the UR5e from A to B around a box, and shows it: a tutorial.

Read it top to bottom: the tutorial is the first function, ``plan_and_show``; the
command line follows below it. MoveFree-IL and MoveFree-IL-Hybrid need a trained
model, by default the released one:
python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models
A scene of your own may lie outside the scenes the model was trained on; there
MoveFree-IL can fail, and MoveFree-IL-Hybrid recovers by repair or by fallback.
Each method plans one query here, so its planning time includes its start-up;
examples/benchmark.py measures planning times over many queries.

    python examples/plan_scene.py                       # a new random scene each run
    python examples/plan_scene.py --seed 900417         # that scene again, by its seed
    python examples/plan_scene.py --own-scene           # the scene defined below
    mjpython examples/plan_scene.py --seed 900417 --replay        # mjpython on macOS
    python examples/plan_scene.py --seed 900417 --image scene.png # without a display
"""

import argparse
import secrets
import shlex
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from movefree.config import ReleaseConfig, RenderConfig, display_name, load_config
from movefree.hybrid import STAGE
from movefree.learning import CheckpointError, TrainedRunError, load_trained_run
from movefree.planning import build_planning_scene
from movefree.scenes import Obstacle, Scene, SceneGenerationError
from movefree.setup import REPOSITORY_CONFIGS, Setup, load_setup
from movefree.viz import (
    SceneRenderer,
    ViewerWindowError,
    WindowClip,
    play_clips_in_window,
    result_motion,
)

# The seed of every query: the same seed gives the same path.
PLANNER_SEED = 0

# Your own scene: A and B as joint angles [rad], and one box: its center [m], its
# full size along its own axes (thickness, width, height) [m] and its yaw [rad].
# Here the tool points down at A and B, and the box stands on the floor between them.
OWN_SCENE = Scene(
    q_start=(-0.5, -1.0, 1.9, -2.47, -1.57, 0.0),
    q_goal=(1.0, -1.0, 1.9, -2.47, -1.57, 0.0),
    obstacles=(Obstacle(position=(-0.38, -0.2, 0.175), size=(0.06, 0.3, 0.35), yaw=-1.09),),
)


def plan_and_show(args: argparse.Namespace) -> int:
    """Plans the query of a scene with the chosen methods and shows their results."""
    # 1. The configs of this repository: the robot, the shared collision checker, the
    #    scene generator and the post-processing that every method shares.
    setup = load_setup()

    # 2. The scene: one of the scene generator (A, B and a box on their direct motion),
    #    by its seed, or your own. Without --seed a new seed is drawn for every run and
    #    printed, so that the scene can be planned again.
    #    A start or goal outside the joint limits or in collision is refused.
    seed = None
    if args.own_scene:
        scene = OWN_SCENE
    else:
        seed, scene = scene_of_seed(setup, args.seed)
        print(f"scene seed {seed}, rerun with --seed {seed}\n")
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
    planned = []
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
        planned.append((name, label, result))

        # 4. The result: its status (with the stage of MoveFree-IL-Hybrid), the time to
        #    the geometric path, and the duration of the timed motion.
        status = result.status.value
        if STAGE in result.details:
            status += f", {STAGES[result.details[STAGE]]}"
        duration = "-" if result.duration is None else f"{result.duration:.2f} s"
        planning = f"{result.planning_time * 1e3:.1f} ms"
        print(f"{label:26} {status:28} planning {planning:>9}   motion {duration}")

    # 5. Show each result that has a path, in the colour of its method, from one
    #    camera: played one after another in the viewer, each with its name, or saved
    #    as one image each.
    if not (args.replay or args.image):
        print(closing_lines(args, seed))
        return 0
    shown = [(name, label, result) for name, label, result in planned if result.path is not None]
    if not shown:
        found = f"{planned[0][1]} found no path" if len(planned) == 1 else "no method found a path"
        sys.exit(f"error: {found} to show")
    for _, label, result in planned:
        if result.path is None:
            print(f"\n{label} found no path; it is not shown")
    render = load_config(setup.configs_dir / "viz/render.yaml", RenderConfig)
    motions = [
        (
            name,
            label,
            result_motion(setup.robot, scene, setup.collision, render, result, name, setup.root),
        )
        for name, label, result in shown
    ]
    with SceneRenderer(setup.robot, scene, render, setup.root) as renderer:
        renderer.frame(
            [q for *_, motion in motions for q in motion.shown],
            [overlay for *_, motion in motions for overlay in motion.overlays],
        )
        if args.image:
            for name, label, motion in motions:
                target = image_file(args.image, name, len(planned))
                image = renderer.render(motion.frames[0], motion.goal, motion.overlays)
                Image.fromarray(image).save(target)
                print(f"\nWrote {target} ({label})")
        else:
            clips = [
                WindowClip(motion.frames, motion.goal, motion.overlays, label)
                for _, label, motion in motions
            ]
            play_clips_in_window(renderer, clips, render.playback.frames_per_second)
    return 0


# The command line, below the tutorial.

METHODS = ("rrt-connect", "il", "il-hybrid")
STAGES = {"check": "candidate passed", "repair": "repaired", "fallback": "fell back"}
FETCH = "python scripts/fetch_models.py --release configs/release/v1.0.0.yaml --assets models"
RELEASE_CONFIG = REPOSITORY_CONFIGS / "release/v1.0.0.yaml"
# A random scene comes from the seeds of the examples, above every published set
# (configs/README.md). The seed that is drawn is printed, so the scene can be planned again.
RANDOM_SEEDS = range(900_000, 1_000_000)
# Seeds tried before giving up, in the rare case that a seed has no valid scene.
RANDOM_ATTEMPTS = 20


def scene_of_seed(setup: Setup, seed: int | None) -> tuple[int, Scene]:
    """The scene of a seed, or of a new random seed if none is given; with its seed."""
    if seed is not None:
        return seed, setup.random_scene(seed)
    for _ in range(RANDOM_ATTEMPTS):
        drawn = RANDOM_SEEDS[secrets.randbelow(len(RANDOM_SEEDS))]
        try:
            return drawn, setup.random_scene(drawn)
        except SceneGenerationError:
            continue
    raise ValueError(f"no valid scene in {RANDOM_ATTEMPTS} random seeds; give one with --seed")


def image_file(image: Path, method: str, count: int) -> Path:
    """The file of the image of a method: the given file for one method, else one per method."""
    if count == 1:
        return image
    return image.with_name(f"{image.stem}_{method}{image.suffix}")


def closing_lines(args: argparse.Namespace, seed: int | None) -> str:
    """How to watch the results in the viewer or save them, with the options of this run."""
    options = ["--own-scene" if seed is None else f"--seed {seed}"]
    if args.method != "all":
        options.append(f"--method {args.method}")
    if args.training_run is not None:
        options.append(f"--training-run {shlex.quote(str(args.training_run))}")
    again = " ".join(["examples/plan_scene.py", *options])
    watch, save = ("them", "images") if args.method == "all" else ("it", "an image")
    return (
        f"\nWatch {watch} in the viewer: mjpython {again} --replay   (python on Linux)"
        f"\nSave {watch} as {save}: python {again} --image scene.png"
    )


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
        "--seed",
        type=int,
        help="plan the scene of this seed of the scene generator; without --seed or "
        "--own-scene a new random scene is drawn for every run, and its seed is printed",
    )
    scene_choice.add_argument(
        "--own-scene",
        action="store_true",
        help="plan in OWN_SCENE, defined at the top of this file: A and B as joint angles "
        "and one box; edit it to plan a scene of your own",
    )
    parser.add_argument(
        "--method",
        choices=(*METHODS, "all"),
        default="all",
        help="rrt-connect (the baseline), il (MoveFree-IL), il-hybrid (MoveFree-IL-Hybrid), "
        "or all three (the default)",
    )
    parser.add_argument(
        "--training-run",
        type=Path,
        help="model of MoveFree-IL (CVAE) and MoveFree-IL-Hybrid (CVAE): a run folder, "
        "absolute or relative to the repository root",
    )
    show = parser.add_mutually_exclusive_group()
    show.add_argument(
        "--replay",
        action="store_true",
        help="play the motion in the MuJoCo viewer (on macOS start with mjpython instead "
        "of python); with --method all the methods play one after another, each named in "
        "the corner of the window and drawn in its own colour",
    )
    show.add_argument(
        "--image",
        type=Path,
        help="save a picture to this file (.png or .jpg) instead, without a display: the "
        "robot at the start, a ghost at the goal and the path; with --method all one file "
        "per method, <name>_<method>.png",
    )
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
    # The viewer, the robot model (fetch_models.py) or a scene that cannot be made.
    except (SceneGenerationError, ValueError, ViewerWindowError) as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    sys.exit(main())
