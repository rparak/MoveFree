"""Renders the four-panel images of "How it works" from the stored final test.

Each image shows one scene of the final test, chosen by the stated rule of its
config: the lowest scene seed that meets the strictest level of the rule that
any scene meets. Its four panels are the task, the path of MoveFree-IL (MSE)
through the box, the 16 candidates of the CVAE, and the shortest
collision-free candidate, which MoveFree-IL and MoveFree-IL-Hybrid both use.

Nothing is planned. The stored runs of the final test give the outcome of every
query; the MSE path and the candidates, which the runs do not store, are drawn
again from the models of the runs with the seed of the query. Before an image is
made, the MSE path must collide, and the chosen candidate must equal the stored
path of MoveFree-IL and of MoveFree-IL-Hybrid bit for bit.

The run holds the images and, in ``metrics.json``, the scene of every image, the
level of the rule that found it and what the rule saw at every level. The images
are media: ``scripts/make_readme_assets.py`` copies them into the README assets.

Usage:
    python scripts/render_how_it_works.py --config configs/viz/how_it_works.yaml
        --name how_it_works
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from movefree.bench.homotopy import homotopy_class, tool_path
from movefree.bench.runs import CONFIG_FILE, METRICS_FILE, RunError, create_run, write_json
from movefree.bench.stored import PATHS_FILE, StoredPathsError, read_paths
from movefree.config import (
    CollisionConfig,
    FourPanelImage,
    HowItWorksConfig,
    ILPlannerConfig,
    RenderConfig,
    RobotConfig,
    SceneConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.hybrid.learned import CHECK_STEP, ILPlanner, candidate_is_free, load_model
from movefree.planning import PlanStatus
from movefree.robots import RobotModel
from movefree.scenes import Scene, SceneGenerator, build_scene_model
from movefree.viz.how_it_works import (
    KILO,
    FourPanelPaths,
    compose,
    encode_image,
    inside_box,
    meets_level,
    render_panels,
    side_azimuth,
    start_facts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
RENDER_CONFIG = REPO_ROOT / "configs" / "viz" / "render.yaml"
QUERIES_FILE = "queries.jsonl"
EVALUATE_SCRIPT = "evaluate.py"
# The status of a query of MoveFree-IL whose candidates all collide.
NO_FREE_CANDIDATE = PlanStatus.NO_FREE_CANDIDATE.value
# The stage of MoveFree-IL-Hybrid that ends a query with a candidate that passed.
CHECK = CHECK_STEP
# The keys of the planner section of a stored run that pure IL reads.
IL_KEYS = ("time_limit", "training_run", "checkpoint", "candidates", "torch_threads")
logger = logging.getLogger("render_how_it_works")


class HowItWorksError(ValueError):
    """Raised when the runs do not fit, or the rule finds no scene or another one."""


@dataclass(frozen=True)
class StoredRun:
    """A run of the final test, as the images read it.

    Attributes:
        name: Its folder.
        config: Its stored config.
        records: Its timed queries by scene seed, without the warm-up.
    """

    name: str
    config: dict[str, Any]
    records: dict[int, dict[str, Any]]


def read_stored_run(runs_dir: Path, name: str, method: str) -> StoredRun:
    """Reads a finished run of ``evaluate.py`` of one method.

    Raises:
        HowItWorksError: If the run is of another script or method.
    """
    run_dir = runs_dir / name
    config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if config.get("script") != EVALUATE_SCRIPT or config.get("method") != method:
        raise HowItWorksError(f"{name} is not a run of {EVALUATE_SCRIPT} of {method}")
    records = {}
    for line in (run_dir / QUERIES_FILE).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if not record.get("warmup"):
            records[record["scene_seed"]] = record
    return StoredRun(name, config, records)


def check_runs(mse: StoredRun, il: StoredRun, hybrid: StoredRun) -> None:
    """The three runs measure the same scenes with the same seed; IL and the hybrid share a model.

    The MSE run draws one path, and the MSE and the CVAE model run on as many
    threads as in their runs: the paths are drawn again in one process, which
    has one thread count for both.

    Raises:
        HowItWorksError: If they do not.
    """
    for key in ("robot", "scenes", "collision"):
        if not mse.config[key] == il.config[key] == hybrid.config[key]:
            raise HowItWorksError(f"the runs differ in their {key}")
    seeds = {run.config["evaluation"]["planner_seed"] for run in (mse, il, hybrid)}
    if len(seeds) != 1:
        raise HowItWorksError(f"the runs have the planner seeds {sorted(seeds)}, not one")
    if il.config["planner"]["training_run"] != hybrid.config["planner"]["training_run"]:
        raise HowItWorksError("MoveFree-IL and MoveFree-IL-Hybrid use different models")
    if mse.config["planner"]["candidates"] != 1:
        raise HowItWorksError(
            f"the MSE run draws {mse.config['planner']['candidates']} paths, not one"
        )
    threads = {run.config["planner"]["torch_threads"] for run in (mse, il)}
    if len(threads) != 1:
        raise HowItWorksError(f"the MSE and the CVAE run use the thread counts {sorted(threads)}")
    if set(mse.records) != set(il.records) or set(il.records) != set(hybrid.records):
        raise HowItWorksError("the runs did not measure the same scenes")


def stored_outcome(mse: StoredRun, il: StoredRun, hybrid: StoredRun, seed: int) -> bool:
    """Whether the stored outcome of a scene fits the images.

    MoveFree-IL (MSE) found no free candidate; MoveFree-IL succeeded, and
    MoveFree-IL-Hybrid succeeded with a candidate that passed directly.
    """
    hybrid_record = hybrid.records[seed]
    return (
        mse.records[seed]["status"] == NO_FREE_CANDIDATE
        and bool(il.records[seed]["success"])
        and bool(hybrid_record["success"])
        and hybrid_record.get("stage") == CHECK
    )


class ScenePaths:
    """The MSE path and the candidates of a scene, drawn again from the stored models."""

    def __init__(
        self,
        mse: StoredRun,
        il: StoredRun,
        hybrid: StoredRun,
        robot: RobotConfig,
        collision: CollisionConfig,
        runs_dir: Path,
    ) -> None:
        """Loads the models of the runs and their stored paths."""
        self._planners = {
            "mse": self._planner(mse, robot, collision),
            "cvae": self._planner(il, robot, collision),
        }
        self._stored = {
            "il": read_paths(runs_dir / il.name / PATHS_FILE),
            "il_hybrid": read_paths(runs_dir / hybrid.name / PATHS_FILE),
        }
        self._seed = il.config["evaluation"]["planner_seed"]
        self._model = build_scene_model(robot, [], REPO_ROOT)
        self._robot = RobotModel.from_model(self._model, robot)
        self._known: dict[int, dict[str, Any]] = {}

    @staticmethod
    def _planner(run: StoredRun, robot: RobotConfig, collision: CollisionConfig) -> ILPlanner:
        planner = run.config["planner"]
        config = from_dict(ILPlannerConfig, {key: planner[key] for key in IL_KEYS})
        model = load_model(
            robot, Path(config.training_run), config.checkpoint, config.torch_threads, REPO_ROOT
        )
        return ILPlanner(robot, collision, config, REPO_ROOT, model)

    def _tool(self, planner: ILPlanner, scene: Scene, path: np.ndarray) -> np.ndarray:
        """The tool along a path, at the configurations at which the checker samples it."""
        checker = planner.prepare(scene).checker
        return tool_path(self._model, self._robot, np.asarray(checker.path_configurations(path)))

    def of(self, seed: int, scene: Scene) -> dict[str, Any]:
        """The paths of a scene and what the rule asks of them, computed once per scene.

        Raises:
            HowItWorksError: If the MSE path is free, or the chosen candidate is
                not the stored path of MoveFree-IL and of MoveFree-IL-Hybrid.
        """
        if seed in self._known:
            return self._known[seed]
        q_start, q_goal = np.asarray(scene.q_start), np.asarray(scene.q_goal)
        mse_planner, cvae_planner = self._planners["mse"], self._planners["cvae"]
        # The candidates as the planner draws them for the query; the stored paths below
        # confirm that they are the same.
        (mse_path,) = mse_planner._sampled(q_start, q_goal, scene, self._seed)  # noqa: SLF001
        if candidate_is_free(mse_path, mse_planner.prepare(scene).checker):
            raise HowItWorksError(f"scene {seed}: the MSE path drawn again is free")
        candidates = cvae_planner._sampled(q_start, q_goal, scene, self._seed)  # noqa: SLF001
        checker = cvae_planner.prepare(scene).checker
        free = [candidate_is_free(candidate, checker) for candidate in candidates]
        if True not in free:
            raise HowItWorksError(f"scene {seed}: no candidate drawn again is free")
        chosen = free.index(True)
        for method, stored in self._stored.items():
            path = stored[seed].path
            if path.dtype != candidates[chosen].dtype or not np.array_equal(
                candidates[chosen], path
            ):
                raise HowItWorksError(
                    f"scene {seed}: the chosen candidate is not the stored path of {method}"
                )
        mse_tool = self._tool(mse_planner, scene, mse_path)
        tools = tuple(self._tool(cvae_planner, scene, candidate) for candidate in candidates)
        box = scene.obstacles[0]
        # A class means something only for a tool that passes the box, not through it.
        classes = {
            index: homotopy_class(tool, scene.obstacles)[0].value
            for index, tool in enumerate(tools)
            if not inside_box(tool, box).any()
        }
        inside = inside_box(mse_tool, box)
        self._known[seed] = {
            "paths": FourPanelPaths(mse_tool, inside, tools, chosen),
            "mse_through_box": bool(inside.any()),
            "classes": sorted(set(classes.values())),
            "chosen_passage": classes.get(chosen),
            "free_candidates": int(sum(free)),
        }
        return self._known[seed]


def choose_scene(
    image: FourPanelImage,
    seeds: list[int],
    scenes: Mapping[int, Scene],
    facts: Mapping[int, Any],
    outcome: Mapping[int, bool],
    paths: ScenePaths,
) -> tuple[int, int, list[dict[str, int]]]:
    """The scene of an image: the lowest seed at the strictest level that finds one.

    Returns:
        The scene seed, the index of the level and, per level up to it, how
        many scenes met its conditions step by step.

    Raises:
        HowItWorksError: If no level finds a scene.
    """
    counts = []
    for index, level in enumerate(image.levels):
        start = [seed for seed in seeds if meets_level(facts[seed], level)]
        stored = [seed for seed in start if outcome[seed]]
        through = [seed for seed in stored if paths.of(seed, scenes[seed])["mse_through_box"]]
        classes = [seed for seed in through if len(paths.of(seed, scenes[seed])["classes"]) >= 2]  # noqa: PLR2004
        passage = [
            seed
            for seed in classes
            if level.chosen_passage in (None, paths.of(seed, scenes[seed])["chosen_passage"])
        ]
        counts.append(
            {
                "start_and_box": len(start),
                "stored_outcome": len(stored),
                "mse_through_box": len(through),
                "two_classes": len(classes),
                "chosen_passage": len(passage),
            }
        )
        if passage:
            return passage[0], index, counts
    raise HowItWorksError(f"{image.name}: no scene meets any level of the rule")


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="config of the images")
    parser.add_argument("--name", required=True, help="name of the run, e.g. how_it_works")
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Renders the images into a new run.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_config(args.config, HowItWorksConfig)
        render = load_config(RENDER_CONFIG, RenderConfig)
        mse = read_stored_run(args.runs_dir, config.mse_run, "il")
        il = read_stored_run(args.runs_dir, config.il_run, "il")
        hybrid = read_stored_run(args.runs_dir, config.hybrid_run, "il_hybrid")
        check_runs(mse, il, hybrid)
        robot = from_dict(RobotConfig, il.config["robot"])
        collision = from_dict(CollisionConfig, il.config["collision"])
        generator = SceneGenerator(
            robot, from_dict(SceneConfig, il.config["scenes"]), collision, REPO_ROOT
        )
        paths = ScenePaths(mse, il, hybrid, robot, collision, args.runs_dir)
        model = build_scene_model(robot, [], REPO_ROOT)
        binding = RobotModel.from_model(model, robot)
        seeds = sorted(il.records)
        logger.info("generating the %d scenes of the final test", len(seeds))
        scenes = {seed: generator.generate(seed) for seed in seeds}
        facts = {seed: start_facts(model, binding, scenes[seed]) for seed in seeds}
        outcome = {seed: stored_outcome(mse, il, hybrid, seed) for seed in seeds}
        images, shown = {}, {}
        for image in config.images:
            seed, level, counts = choose_scene(image, seeds, scenes, facts, outcome, paths)
            if seed != image.scene_seed:
                raise HowItWorksError(
                    f"{image.name}: the rule finds scene {seed}, the config names "
                    f"{image.scene_seed}"
                )
            scene, found = scenes[seed], paths.of(seed, scenes[seed])
            drawn: FourPanelPaths = found["paths"]
            azimuth = math.remainder(
                side_azimuth(drawn.mse[0], drawn.mse[-1], scene.obstacles[0])
                + image.azimuth_offset,
                2.0 * math.pi,
            )
            panels = render_panels(
                robot, scene, drawn, render, config.look, image, azimuth, REPO_ROOT
            )
            suffix, data = encode_image(compose(panels, config.look), config.look, image.name)
            images[f"{image.name}.{suffix}"] = data
            fact = facts[seed]
            shown[image.name] = {
                "file": f"{image.name}.{suffix}",
                "kilobytes": round(len(data) / KILO, 1),
                "scene_seed": seed,
                "level": level,
                "levels": counts,
                "start_height": fact.height,
                "start_tool_angle": fact.tool_angle,
                "opposite_sides": fact.opposite_sides,
                "box_bottom": fact.box_bottom,
                "classes": found["classes"],
                "chosen_passage": found["chosen_passage"],
                "free_candidates": found["free_candidates"],
                "azimuth": azimuth,
            }
            logger.info("%s: scene %d at level %d", image.name, seed, level)
        metrics = {"images": shown}
        json.dumps(metrics, allow_nan=False)
        stored = {
            "script": Path(__file__).name,
            "how_it_works": to_data(config),
            "render": to_data(render),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), stored, REPO_ROOT)
    # Config, run and rule errors are ValueErrors; a run that lacks a key is refused too.
    except (OSError, RunError, StoredPathsError, ValueError, KeyError, TypeError) as err:
        logger.error("error: %s", err)
        return 1
    for name, data in images.items():
        (run_dir / name).write_bytes(data)
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
