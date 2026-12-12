"""Renders the frames of the hero animation from the stored runs of MoveFree-IL-Hybrid.

Every panel plays the stored timed trajectory of one query of MoveFree-IL-Hybrid
(CVAE) in real time, into a see-through ghost of the robot at the goal, which
fades out as the robot arrives; nothing is planned. The panels carry
no text: the README names the scenes in one sentence, and SPEC.md lists the
set, the stage and the planning time of each, which ``metrics.json`` holds.

The scene of a panel is chosen by the stated rule of its config: the lowest
scene seed of its set, after the warm-up queries, whose query succeeded with a
valid trajectory and ended at the stage of the panel and, if the panel names
one, whose executed path has its homotopy label. The script refuses a config
whose scene seeds the rule does not find.

The camera of every panel frames its scene from the view, out of the list of
the config, that hides the least of the path (``movefree.viz.hero``).

The run holds the frames of the whole grid in ``frames/``, the last frame, with
every robot at its goal, as ``last_frame.png``, and, in ``metrics.json``, the
scene, the outcome and the chosen view of every panel and the scores of all
views. The frames are media: ``scripts/make_readme_assets.py`` encodes them.

Usage:
    python scripts/render_hero.py --config configs/viz/hero.yaml --name hero
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from movefree.bench.homotopy import homotopy_class, tool_path
from movefree.bench.quality import executed_samples
from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, create_run, write_json
from movefree.bench.stored import PATHS_FILE, StoredPathsError, StoredQuery, read_paths
from movefree.config import (
    CollisionConfig,
    HeroConfig,
    HeroPanel,
    RenderConfig,
    RobotConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.robots import RobotModel
from movefree.scenes import SceneGenerator, build_scene_model
from movefree.viz.hero import (
    HeroScene,
    choose_view,
    compose_grid,
    frame_configurations,
    frame_count,
    ghost_opacities,
    open_renderers,
    panel_overlays,
)
from movefree.viz.how_it_works import side_azimuth

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
RENDER_CONFIG = REPO_ROOT / "configs" / "viz" / "render.yaml"
QUERIES_FILE = "queries.jsonl"
EVALUATE_SCRIPT = "evaluate.py"
HYBRID = "il_hybrid"
FRAMES_DIR = "frames"
LAST_FRAME = "last_frame.png"
logger = logging.getLogger("render_hero")


class HeroError(ValueError):
    """Raised when the runs do not fit, or the rule finds no scene or another one."""


@dataclass(frozen=True)
class HybridRun:
    """A run of MoveFree-IL-Hybrid on one scene set, as the animation reads it.

    Attributes:
        name: Its folder.
        config: Its stored config.
        records: Its timed queries by scene seed, without the warm-up.
        stored: Its stored paths and trajectories by scene seed.
    """

    name: str
    config: dict[str, Any]
    records: dict[int, dict[str, Any]]
    stored: dict[int, StoredQuery]


def read_hybrid_run(runs_dir: Path, name: str) -> HybridRun:
    """Reads a finished run of ``evaluate.py`` of MoveFree-IL-Hybrid.

    Raises:
        HeroError: If the run is of another script or method.
    """
    run_dir = runs_dir / name
    config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("script") != EVALUATE_SCRIPT:
        raise HeroError(f"{name} is not a run of {EVALUATE_SCRIPT}")
    if config.get("method") != HYBRID:
        raise HeroError(f"{name} is a run of {config.get('method')}, not of {HYBRID}")
    records = {}
    for line in (run_dir / QUERIES_FILE).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if not record.get("warmup"):
            records[int(record["scene_seed"])] = record
    return HybridRun(name, config, records, read_paths(run_dir / PATHS_FILE))


def check_runs(runs: list[HybridRun]) -> None:
    """The runs share the robot, the collision checker, the model and the planner seed.

    Raises:
        HeroError: If they do not.
    """
    first = runs[0].config
    for run in runs[1:]:
        for key in ("robot", "collision"):
            if run.config[key] != first[key]:
                raise HeroError(f"{run.name} differs from {runs[0].name} in its {key}")
        if run.config["planner"]["training_run"] != first["planner"]["training_run"]:
            raise HeroError(f"{run.name} uses another model than {runs[0].name}")
        if run.config["evaluation"]["planner_seed"] != first["evaluation"]["planner_seed"]:
            raise HeroError(f"{run.name} has another planner seed than {runs[0].name}")


class SetScenes:
    """The scenes of one set and the executed tool paths of its stored queries."""

    def __init__(self, run: HybridRun, root: Path) -> None:
        robot = from_dict(RobotConfig, run.config["robot"])
        collision = from_dict(CollisionConfig, run.config["collision"])
        self.run = run
        self.generator = SceneGenerator(
            robot, from_dict(SceneConfig, run.config["scenes"]), collision, root
        )
        model = build_scene_model(robot, [], root)
        binding = RobotModel.from_model(model, robot)
        self._tool_of = lambda samples: tool_path(model, binding, samples)
        self._max_joint_step = collision.max_joint_step

    def tool(self, seed: int) -> np.ndarray:
        """The tool center point along the executed motion of a solved query [m]."""
        return self._tool_of(executed_samples(self.run.stored[seed], self._max_joint_step))

    def passage(self, seed: int) -> str:
        """The homotopy label of the executed path of a solved query."""
        scene = self.generator.generate(seed)
        return homotopy_class(self.tool(seed), scene.obstacles)[0].value


def choose_scene(panel: HeroPanel, scenes: SetScenes) -> int:
    """The lowest scene seed of the set that meets the rule of a panel.

    Raises:
        HeroError: If no scene meets it.
    """
    for seed in sorted(scenes.run.records):
        record = scenes.run.records[seed]
        solved = record.get("success") and record.get("trajectory_valid") is True
        if not solved or record.get("stage") != panel.stage:
            continue
        if panel.passage is None or scenes.passage(seed) == panel.passage:
            return seed
    raise HeroError(f"no scene of {panel.set} ended at {panel.stage} with {panel.passage}")


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="config of the animation")
    parser.add_argument("--name", required=True, help="name of the run, e.g. hero")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - one linear pipeline
    """Renders the frames into a new run.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config, HeroConfig)
        render = load_config(RENDER_CONFIG, RenderConfig)
        runs = {entry.key: read_hybrid_run(args.runs_dir, entry.run) for entry in config.sets}
        check_runs(list(runs.values()))
        sets = {key: SetScenes(run, REPO_ROOT) for key, run in runs.items()}
        robot = from_dict(RobotConfig, next(iter(runs.values())).config["robot"])
        heroes, shown = [], []
        for panel in config.panels:
            scenes = sets[panel.set]
            seed = choose_scene(panel, scenes)
            if seed != panel.scene_seed:
                raise HeroError(
                    f"{panel.set}, {panel.stage}, {panel.passage}: the rule finds scene {seed}, "
                    f"the config names {panel.scene_seed}"
                )
            scene = scenes.generator.generate(seed)
            trajectory = scenes.run.stored[seed].trajectory
            if trajectory is None:
                raise HeroError(f"{panel.set}: scene {seed} has no stored trajectory")
            knots = trajectory.spline.knots
            # The robot ends at the last knot, the ghost stands at the goal: one place.
            if not (
                np.array_equal(knots[0], scene.q_start) and np.array_equal(knots[-1], scene.q_goal)
            ):
                raise HeroError(
                    f"{panel.set}: the trajectory of {seed} does not run from the start to "
                    "the goal of its scene"
                )
            record = scenes.run.records[seed]
            heroes.append(
                HeroScene(
                    scene=scene,
                    trajectory=trajectory,
                    tool_positions=scenes.tool(seed),
                )
            )
            shown.append(
                {
                    "set": panel.set,
                    "scene_seed": seed,
                    "stage": panel.stage,
                    "passage": scenes.passage(seed),
                    "planning_time": record["planning_time"],
                    "duration": trajectory.duration,
                }
            )
        stored = {"script": Path(__file__).name, "hero": to_data(config), "render": to_data(render)}
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), stored, REPO_ROOT)
    # Config, run and rule errors are ValueErrors; a run that lacks a key is refused too.
    except (OSError, RunError, StoredPathsError, ValueError, KeyError, TypeError) as err:
        logger.error("error: %s", err)
        return 1

    look, timing = config.look, config.timing
    count = frame_count([hero.trajectory.duration for hero in heroes], timing)
    frames_dir = run_dir / FRAMES_DIR
    frames_dir.mkdir()
    with contextlib.ExitStack() as stack:
        renderers = [
            stack.enter_context(renderer)
            for renderer in open_renderers(robot, heroes, render, look, REPO_ROOT)
        ]
        for hero, renderer, entry in zip(heroes, renderers, shown, strict=True):
            tool = hero.tool_positions
            side = side_azimuth(tool[0], tool[-1], hero.scene.obstacles[0])
            chosen, scores = choose_view(renderer, hero, side, config.views, look)
            entry.update(
                {
                    "azimuth": chosen.azimuth,
                    "elevation": chosen.elevation,
                    "hidden": chosen.hidden,
                    "over_box": chosen.over_box,
                    "robot_hidden": chosen.robot_hidden,
                    "views": [
                        [
                            score.azimuth,
                            score.elevation,
                            score.hidden,
                            score.over_box,
                            score.robot_hidden,
                        ]
                        for score in scores
                    ],
                }
            )
            logger.info(
                "%s %d: path hidden %.3f, over the box %.3f, robot behind the box %.3f",
                entry["set"],
                entry["scene_seed"],
                chosen.hidden,
                chosen.over_box,
                chosen.robot_hidden,
            )
        overlays = [panel_overlays(hero, look) for hero in heroes]
        goals = [np.asarray(hero.scene.q_goal) for hero in heroes]
        motions = [frame_configurations(hero.trajectory, count, timing) for hero in heroes]
        opacity = render.palette.ghost_opacity
        fades = [
            ghost_opacities(hero.trajectory.duration, count, timing, opacity) for hero in heroes
        ]
        last: list[tuple[np.ndarray, float, np.ndarray] | None] = [None] * len(heroes)
        for index in range(count):
            panels = []
            for slot, renderer in enumerate(renderers):
                q, alpha = motions[slot][index], float(fades[slot][index])
                cached = last[slot]
                if cached is None or not (np.array_equal(cached[0], q) and cached[1] == alpha):
                    # The ghost fades out as the robot arrives.
                    renderer.ghost_opacity = alpha
                    ghost = goals[slot] if alpha > 0.0 else None
                    picture = renderer.render(q, ghost=ghost, overlays=overlays[slot])
                    last[slot] = cached = (q, alpha, picture)
                panels.append(cached[2])
            frame = compose_grid(panels, look)
            Image.fromarray(frame).save(frames_dir / f"frame_{index:04d}.png", optimize=True)
        Image.fromarray(frame).save(run_dir / LAST_FRAME, optimize=True)
    metrics = {
        "frames": count,
        "frames_per_second": timing.frames_per_second,
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "panels": shown,
    }
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
