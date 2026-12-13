"""Renders the frames of the animation of the three methods from their stored runs.

Each clip shows one example scene: RRT-Connect, MoveFree-IL and
MoveFree-IL-Hybrid side by side, every panel playing the stored timed trajectory
of its method in real time into a see-through ghost of the robot at the goal,
which fades out as the robot arrives; nothing is planned. A method that found no
path stays at its start with the ghost at the goal. The clips play one after the
other, in the order of the config.

The scenes are those of the rule of the example scenes of the path-quality
analysis (``movefree.config.ExampleScenesConfig``), which this script applies
again to the stored runs: for every homotopy class the lowest scene seed of the
final test that the methods of the first fitting level pass in that class, and
the lowest seed of the out-of-distribution set that RRT-Connect solved,
MoveFree-IL did not and MoveFree-IL-Hybrid solved at the stage of the rule. The
script refuses a config whose scene seeds the rule does not find. Added scenes
(``movefree.config.AddedScene``) are not chosen by the rule: the config names each
with its origin, and the script checks that every method has a stored query of it
and that RRT-Connect solved it.

Every clip is seen from the fixed view of its config, chosen from contact
sheets; the run records how much of the paths and of the robot each view hides
(``movefree.viz.hero.score_view``).

The run holds the frames in ``frames/``, the still image (every clip at its end,
as its last frame shows it) as ``still.png`` or ``still.jpg``, and, in
``metrics.json``, the scene, the outcome of every method and the score of the
view of every clip. The frames are media: ``scripts/make_readme_assets.py``
encodes them.

Usage:
    python scripts/render_methods.py --config configs/viz/methods_animation.yaml \
        --name methods_animation
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml
from PIL import Image

from movefree.bench.homotopy import homotopy_class, tool_path
from movefree.bench.quality import executed_samples, scene_of_class
from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, create_run, write_json
from movefree.bench.stored import PATHS_FILE, StoredPathsError, StoredQuery, read_paths
from movefree.config import (
    CollisionConfig,
    MethodsClip,
    MethodsLook,
    MethodsRenderConfig,
    RenderConfig,
    RobotConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.optim import Trajectory
from movefree.robots import RobotModel
from movefree.scenes import Scene, SceneGenerator, build_scene_model
from movefree.viz.camera import CameraPose
from movefree.viz.hero import (
    HeroRenderer,
    ViewScore,
    frame_configurations,
    frame_count,
    ghost_opacities,
    score_view,
)
from movefree.viz.how_it_works import side_azimuth
from movefree.viz.methods_animation import (
    compose_frame,
    compose_still,
    encode_still,
    panel_label,
    panel_lefts,
    panel_render_config,
    panels_width,
    path_overlays,
    text_row,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
RENDER_CONFIG = REPO_ROOT / "configs" / "viz" / "render.yaml"
QUERIES_FILE = "queries.jsonl"
EVALUATE_SCRIPT = "evaluate.py"
RRT, IL, HYBRID = "rrt_connect", "il", "il_hybrid"
METHODS = (RRT, IL, HYBRID)
FRAMES_DIR = "frames"
STILL = "still"
logger = logging.getLogger("render_methods")


class MethodsError(ValueError):
    """Raised when the runs do not fit, or the rule finds no scene or another one."""


@dataclass(frozen=True)
class MethodRun:
    """A run of ``evaluate.py`` of one method on one scene set, as the animation reads it.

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

    def solved(self, seed: int) -> bool:
        """Whether the run solved the query of a scene."""
        return bool(self.records.get(seed, {}).get("success"))


def read_method_run(runs_dir: Path, name: str, method: str) -> MethodRun:
    """Reads a finished run of ``evaluate.py`` of a method.

    Raises:
        MethodsError: If the run is of another script or method, or a solved
            query has no stored path.
    """
    run_dir = runs_dir / name
    config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("script") != EVALUATE_SCRIPT:
        raise MethodsError(f"{name} is not a run of {EVALUATE_SCRIPT}")
    if config.get("method") != method:
        raise MethodsError(f"{name} is a run of {config.get('method')}, not of {method}")
    records = {}
    for line in (run_dir / QUERIES_FILE).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if not record.get("warmup"):
            records[int(record["scene_seed"])] = record
    stored = read_paths(run_dir / PATHS_FILE)
    missing = [
        seed for seed, record in records.items() if record.get("success") and seed not in stored
    ]
    if missing:
        raise MethodsError(f"{name}: the solved scenes {missing[:3]} have no stored path")
    return MethodRun(name, config, records, stored)


def check_runs(sets: dict[str, dict[str, MethodRun]], planner_seed: int, model: str) -> None:
    """The runs share the robot and the collision checker; the learned ones share a model.

    Every run of RRT-Connect has the planner seed of the rule, and in every set
    MoveFree-IL and MoveFree-IL-Hybrid use the model of the rule, by its name and
    its training run, the same in every set.

    Raises:
        MethodsError: If they do not.
    """
    runs = [run for by_method in sets.values() for run in by_method.values()]
    first = runs[0]
    for run in runs[1:]:
        for key in ("robot", "collision"):
            if run.config[key] != first.config[key]:
                raise MethodsError(f"{run.name} differs from {first.name} in its {key}")
    models = set()
    for by_method in sets.values():
        seed = by_method[RRT].config["evaluation"]["planner_seed"]
        if seed != planner_seed:
            raise MethodsError(
                f"{by_method[RRT].name} has the planner seed {seed}, the rule {planner_seed}"
            )
        for method in (IL, HYBRID):
            run = by_method[method]
            if run.config.get("model") != model:
                raise MethodsError(
                    f"{run.name} uses the model {run.config.get('model')}, the rule {model}"
                )
            models.add(run.config["planner"]["training_run"])
    if len(models) != 1:
        raise MethodsError(f"the learned runs use more than one model: {sorted(models)}")


class SetScenes:
    """The scenes of one set and the executed tool paths of its stored queries."""

    def __init__(self, runs: dict[str, MethodRun], root: Path) -> None:
        config = runs[RRT].config
        robot = from_dict(RobotConfig, config["robot"])
        collision = from_dict(CollisionConfig, config["collision"])
        self.runs = runs
        self.generator = SceneGenerator(
            robot, from_dict(SceneConfig, config["scenes"]), collision, root
        )
        model = build_scene_model(robot, [], root)
        binding = RobotModel.from_model(model, robot)
        self._tool_of = lambda samples: tool_path(model, binding, samples)
        self._max_joint_step = collision.max_joint_step
        self._scenes: dict[int, Scene] = {}

    def scene(self, seed: int) -> Scene:
        """The scene of a seed, generated once.

        Raises:
            MethodsError: If the scene does not have exactly one obstacle.
        """
        if seed not in self._scenes:
            scene = self.generator.generate(seed)
            # The homotopy labels and the views refer to the one box of a scene.
            if len(scene.obstacles) != 1:
                raise MethodsError(f"scene {seed} has {len(scene.obstacles)} obstacles, not one")
            self._scenes[seed] = scene
        return self._scenes[seed]

    def tool(self, method: str, seed: int) -> np.ndarray:
        """The tool center point along the executed motion of a solved query [m]."""
        stored = self.runs[method].stored[seed]
        return self._tool_of(executed_samples(stored, self._max_joint_step))

    def passages(self, seed: int) -> dict[str, str]:
        """The homotopy label of the executed path of every method that solved a scene."""
        scene = self.scene(seed)
        return {
            method: homotopy_class(self.tool(method, seed), scene.obstacles)[0].value
            for method, run in self.runs.items()
            if run.solved(seed)
        }


def choose_scenes(
    config: MethodsRenderConfig, sets: dict[str, SetScenes]
) -> list[tuple[int, int | None]]:
    """The scene of every example of the rule, with the level of the rule for a class.

    Raises:
        MethodsError: If an example has no scene.
    """
    rule = config.examples
    scenes = sets[rule.table]
    runs = scenes.runs
    solved = sorted(
        seed for seed in runs[RRT].records if all(run.solved(seed) for run in runs.values())
    )
    known: dict[int, dict[str, str]] = {}

    def passages(seed: int) -> dict[str, str]:
        if seed not in known:
            known[seed] = scenes.passages(seed)
        return known[seed]

    chosen: list[tuple[int, int | None]] = []
    for passage in rule.passages:
        found = scene_of_class(solved, passages, passage, rule.levels)
        if found is None:
            raise MethodsError(f"no scene of {rule.table} passes the box {passage} at any level")
        chosen.append(found)
    ood = sets[rule.ood_table].runs
    fitting = [
        seed
        for seed in sorted(ood[HYBRID].records)
        if ood[HYBRID].solved(seed)
        and ood[RRT].solved(seed)
        and not ood[IL].solved(seed)
        and ood[HYBRID].records[seed].get("stage") == rule.ood_stage
    ]
    if not fitting:
        raise MethodsError(f"no scene of {rule.ood_table} fits the rule of the OOD scene")
    chosen.append((fitting[0], None))
    return chosen


@dataclass(frozen=True)
class Panel:
    """What one panel of a clip plays.

    Attributes:
        method: Its method.
        record: The stored record of its query.
        trajectory: Its timed trajectory, ``None`` without a path.
        tool_positions: The tool center point along it [m], ``None`` without a path.
        label: Its label above the panel.
    """

    method: str
    record: dict[str, Any]
    trajectory: Trajectory | None
    tool_positions: np.ndarray | None
    label: str


def clip_panels(scenes: SetScenes, seed: int, scene: Scene, look: MethodsLook) -> list[Panel]:
    """The panels of a clip, one per method, with their labels.

    Raises:
        MethodsError: If a solved query has no trajectory, or its trajectory
            does not run from the start to the goal of its scene.
        ValueError: If the label of a query cannot be made (``panel_label``).
    """
    panels = []
    for method in METHODS:
        run = scenes.runs[method]
        record = run.records[seed]
        label = panel_label(method, record, look)
        if not run.solved(seed):
            panels.append(Panel(method, record, None, None, label))
            continue
        trajectory = run.stored[seed].trajectory
        if trajectory is None:
            raise MethodsError(f"{run.name}: scene {seed} has no stored trajectory")
        knots = trajectory.spline.knots
        # The robot ends at the last knot, the ghost stands at the goal: one place.
        if not (
            np.array_equal(knots[0], scene.q_start) and np.array_equal(knots[-1], scene.q_goal)
        ):
            raise MethodsError(
                f"{run.name}: the trajectory of {seed} does not run from the start to the goal "
                "of its scene"
            )
        panels.append(Panel(method, record, trajectory, scenes.tool(method, seed), label))
    return panels


@dataclass(frozen=True)
class Clip:
    """A clip as the script renders it: its config, its scene and its panels."""

    config: MethodsClip
    table: str
    level: int | None
    scene: Scene
    panels: list[Panel]


def gather_clips(
    config: MethodsRenderConfig, runs_dir: Path, root: Path
) -> tuple[list[Clip], RobotConfig]:
    """Reads the runs, applies the rule and gathers what every clip plays.

    Returns:
        The clips and the robot that every run planned for.

    Raises:
        MethodsError: If the runs do not fit or the rule finds other scenes.
    """
    runs = {
        entry.table: {
            method: read_method_run(runs_dir, getattr(entry.runs, method), method)
            for method in METHODS
        }
        for entry in config.sets
    }
    check_runs(runs, config.examples.planner_seed, config.examples.model)
    sets = {table: SetScenes(by_method, root) for table, by_method in runs.items()}
    tables = [*([config.examples.table] * len(config.examples.passages)), config.examples.ood_table]
    chosen = iter(zip(tables, choose_scenes(config, sets), strict=True))
    # The config holds one clip per scene of the rule, so every scene is taken once.
    added = {scene.name: scene for scene in config.added_scenes}
    clips = []
    for clip in config.clips:
        if clip.example in added:
            table, seed, level = added[clip.example].table, clip.scene_seed, None
            check_added_scene(runs[table], clip.example, seed)
        else:
            table, (seed, level) = next(chosen)
            if seed != clip.scene_seed:
                raise MethodsError(
                    f"{clip.example}: the rule finds scene {seed}, "
                    f"the config names {clip.scene_seed}"
                )
        scene = sets[table].scene(seed)
        panels = clip_panels(sets[table], seed, scene, config.look)
        clips.append(Clip(clip, table, level, scene, panels))
    if next(chosen, None) is not None:
        raise MethodsError("the rule finds more scenes than the config has clips for")
    shown = [(clip.table, clip.config.scene_seed) for clip in clips]
    if len(set(shown)) != len(shown):
        raise MethodsError(f"a scene would play twice: {shown}")
    robot = from_dict(RobotConfig, next(iter(runs.values()))[RRT].config["robot"])
    return clips, robot


def check_added_scene(runs: dict[str, MethodRun], name: str, seed: int) -> None:
    """Checks that every method has a stored query of an added scene and RRT-Connect solved it.

    Raises:
        MethodsError: If a run has no query of the scene, or RRT-Connect, which
            places the view, did not solve it.
    """
    for method in METHODS:
        if seed not in runs[method].records:
            raise MethodsError(f"{name}: {runs[method].name} has no query of scene {seed}")
    if not runs[RRT].solved(seed):
        raise MethodsError(f"{name}: RRT-Connect did not solve scene {seed}")


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="config of the animation")
    parser.add_argument("--name", required=True, help="name of the run, e.g. methods_animation")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def score_clip(  # noqa: PLR0913 - what one view is scored on
    renderer: HeroRenderer,
    scene: Scene,
    tools: list[np.ndarray],
    pose: CameraPose,
    view: tuple[float, float],
    config: MethodsRenderConfig,
) -> ViewScore:
    """How much of the paths and of the robot the view of a clip hides.

    Args:
        renderer: The renderer of the clip, its camera placed for the view.
        scene: The scene of the clip.
        tools: The tool positions along the path of every method that has one [m].
        pose: Where the camera looks from and at.
        view: Its azimuth and elevation [rad].
        config: The config of the animation: the size of a panel and the scoring.

    Returns:
        The score of the view.
    """
    look, scoring = config.look, config.scoring
    with mujoco.Renderer(renderer.model, look.panel_height, look.panel_width) as scorer:
        return score_view(
            renderer,
            scorer,
            scene,
            tools,
            pose,
            view,
            (scoring.end_distance, scoring.depth_tolerance),
            (look.panel_width, look.panel_height),
        )


def render_clip(  # noqa: PLR0913 - the parts of one clip
    clip: Clip,
    renderer: HeroRenderer,
    config: MethodsRenderConfig,
    opacity: float,
    frames_dir: Path,
    first: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Renders the frames of one clip and the row of the still image.

    Args:
        clip: The clip.
        renderer: The renderer of its scene, at the size of a panel.
        config: The config of the animation.
        opacity: The opacity of the ghost before it fades.
        frames_dir: Where the frames go.
        first: The number of its first frame.

    Returns:
        Its entry of ``metrics.json`` and its row of the still image.
    """
    look, timing = config.look, config.timing
    added_origin = {scene.name: scene.origin for scene in config.added_scenes}.get(
        clip.config.example
    )
    scene = clip.scene
    q_start, q_goal = np.asarray(scene.q_start), np.asarray(scene.q_goal)
    reference = next(panel for panel in clip.panels if panel.method == RRT).tool_positions
    if reference is None:
        raise MethodsError(f"{clip.config.example}: RRT-Connect has no path to place the view")
    side = side_azimuth(reference[0], reference[-1], scene.obstacles[0])
    azimuth = math.remainder(side + clip.config.azimuth_offset, 2.0 * math.pi)
    overlays = {
        panel.method: path_overlays(panel.tool_positions, getattr(look.colors, panel.method), look)
        for panel in clip.panels
    }
    every = [overlay for method in METHODS for overlay in overlays[method]]
    tools = [panel.tool_positions for panel in clip.panels if panel.tool_positions is not None]
    renderer.look_from(azimuth, clip.config.elevation)
    pose = renderer.frame([q_start, q_goal], every)
    score = score_clip(renderer, scene, tools, pose, (azimuth, clip.config.elevation), config)
    durations = [panel.trajectory.duration for panel in clip.panels if panel.trajectory is not None]
    count = frame_count(durations, timing)
    motions, fades = [], []
    for panel in clip.panels:
        if panel.trajectory is None:
            motions.append(np.repeat(q_start[None], count, axis=0))
            fades.append(np.full(count, opacity))
        else:
            motions.append(frame_configurations(panel.trajectory, count, timing))
            fades.append(ghost_opacities(panel.trajectory.duration, count, timing, opacity))
    width = panels_width(len(METHODS), look)
    labels = [panel.label for panel in clip.panels]
    caption_row = text_row(width, [(0, clip.config.caption)], look)
    label_row = text_row(
        width, list(zip(panel_lefts(len(METHODS), look), labels, strict=True)), look
    )
    last: list[tuple[np.ndarray, float, np.ndarray] | None] = [None] * len(METHODS)
    for index in range(count):
        pictures = []
        for slot, panel in enumerate(clip.panels):
            q, alpha = motions[slot][index], float(fades[slot][index])
            cached = last[slot]
            if cached is None or not (np.array_equal(cached[0], q) and cached[1] == alpha):
                # The ghost fades out as the robot arrives.
                renderer.ghost_opacity = alpha
                ghost = q_goal if alpha > 0.0 else None
                picture = renderer.render(q, ghost=ghost, overlays=overlays[panel.method])
                last[slot] = cached = (q, alpha, picture)
            pictures.append(cached[2])
        frame = compose_frame(caption_row, label_row, pictures, look)
        Image.fromarray(frame).save(frames_dir / f"frame_{first + index:04d}.png", optimize=True)
    # The still image: the last frame of the clip, every method at its end. There are
    # always frames (frame_count gives at least the start and the end hold), so frame
    # is bound.
    still_row = frame
    entry = {
        "example": clip.config.example,
        "origin": added_origin,
        "table": clip.table,
        "scene_seed": clip.config.scene_seed,
        "level": clip.level,
        "caption": clip.config.caption,
        "first_frame": first,
        "frames": count,
        "azimuth": azimuth,
        "elevation": clip.config.elevation,
        "hidden": score.hidden,
        "over_box": score.over_box,
        "robot_hidden": score.robot_hidden,
        "methods": {
            panel.method: {
                "success": bool(panel.record.get("success")),
                "status": panel.record.get("status"),
                "stage": panel.record.get("stage"),
                "planning_time": panel.record.get("planning_time"),
                "duration": None if panel.trajectory is None else panel.trajectory.duration,
                "label": label,
            }
            for panel, label in zip(clip.panels, labels, strict=True)
        },
    }
    logger.info(
        "%s %d: path hidden %.3f, over the box %.3f, robot behind the box %.3f",
        clip.config.example,
        clip.config.scene_seed,
        score.hidden,
        score.over_box,
        score.robot_hidden,
    )
    return entry, still_row


def main(argv: list[str] | None = None) -> int:
    """Renders the frames and the still image into a new run.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config, MethodsRenderConfig)
        render = load_config(RENDER_CONFIG, RenderConfig)
        clips, robot = gather_clips(config, args.runs_dir, REPO_ROOT)
        stored = {
            "script": Path(__file__).name,
            "methods_animation": to_data(config),
            "render": to_data(render),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), stored, REPO_ROOT)
    # Config, run and rule errors are ValueErrors; a run that lacks a key is refused too.
    except (OSError, RunError, StoredPathsError, ValueError, KeyError, TypeError) as err:
        logger.error("error: %s", err)
        return 1

    look = config.look
    panel_config = panel_render_config(render, look)
    frames_dir = run_dir / FRAMES_DIR
    frames_dir.mkdir()
    entries, rows, first = [], [], 0
    for clip in clips:
        with HeroRenderer(robot, clip.scene, panel_config, REPO_ROOT) as renderer:
            entry, row = render_clip(
                clip, renderer, config, render.palette.ghost_opacity, frames_dir, first
            )
        entries.append(entry)
        rows.append(row)
        first += entry["frames"]
    still = compose_still(rows, look, config.static)
    try:
        kind, data = encode_still(still, config.static)
    except ValueError as err:
        # The run stays without its metrics, which marks it as unfinished.
        logger.error("error: %s", err)
        return 1
    still_file = f"{STILL}.{kind}"
    (run_dir / still_file).write_bytes(data)
    metrics = {
        "frames": first,
        "frames_per_second": config.timing.frames_per_second,
        "width": panels_width(len(METHODS), look),
        "height": 2 * look.row_height + look.panel_height,
        "clips": entries,
        "still": {
            "file": still_file,
            "width": still.width,
            "height": still.height,
            "bytes": len(data),
        },
    }
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
