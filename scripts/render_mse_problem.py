"""Makes the picture of the MSE problem: an averaged path through the box, next to the expert.

Reads a finished run of ``scripts/train.py`` of the MSE baseline, loads its
selected model and validates it again with the configuration that is stored in
the run. It then writes, in a run folder of its own:

* ``figures/scene_<seed>.png``: one validation scene with the path of the
  model and the paths of the expert, in the look of every rendered scene
  (``configs/viz/render.yaml``). The scene is chosen by a rule, not by eye
  (``configs/viz/mse_problem.yaml``): the expert found every class that the
  config names there, ``left`` and ``right``, among all its stored paths, and
  the path of the model has a link whose axis passes through the box; of the
  scenes that qualify, the one with the lowest scene seed. Drawn are one
  expert path per named class, the one with the lowest planner seed, as a line
  in the colour of its class; the path of the model in the path colour, with
  its waypoints and the marks of its direction; the robot at the start, a
  see-through robot at the goal, and a see-through robot in the path colour at
  a configuration of the model's path at which a link passes through the box.
  The box is see-through, so that the link inside it is seen; what lies behind
  the box takes on some of its colour. Every line is the
  tool path of K waypoints joined by straight joint-space segments, which is
  what a model predicts and what the judge checks;
* ``figures/deviation.pdf`` and ``.png``: for every validation scene, how far
  the path of the model leaves the straight joint-space motion from start to
  goal, against the mean of the stored expert paths of that scene, in one
  panel for the scenes in which the expert found one homotopy class and one
  for those in which it found several. A path that gives way less than the
  expert is no sign of averaging two classes by itself; the two panels show
  whether it is.

``metrics.json`` records the rule, every scene that qualifies, the chosen
scene with what is drawn in it, and the numbers of the plot. The script ends
with an error if the stored model does not give the validation rates that its
run recorded, or if no scene qualifies.

The picture needs a graphics context for offscreen rendering.

Usage:
    python scripts/render_mse_problem.py --run runs/<training run> --name mse_problem_development
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.image as mpl_image
import mujoco
import numpy as np
import torch

from movefree.bench.homotopy import Passage, tool_path
from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.config import MseProblemFigureConfig, RenderConfig, load_config, to_data
from movefree.learning import (
    EMPTY_SLOT,
    PASSAGE_NAMES,
    AnalysisError,
    BlockedPath,
    DatasetSplit,
    SampleDeviation,
    Validator,
    load_expert_paths,
    load_split,
    load_trained_run,
    paths_through_the_obstacle,
    sample_deviations,
    selection_and_held_out,
    split_of_scenes,
    summarize_deviations,
)
from movefree.viz import (
    GhostOverlay,
    PathOverlay,
    SceneRenderer,
    class_path_overlay,
    planned_path_overlay,
    plot_deviations,
    plot_style,
    save_figure,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
FIGURE_CONFIG = CONFIGS_DIR / "viz" / "mse_problem.yaml"
FIGURES_DIR = "figures"
DEVIATION_FIGURE = "deviation"
MODEL_KIND = "mse"
MODEL_NAME = "MSE baseline"
# The groups of the plot: the scenes by the number of classes that the expert found.
ONE_CLASS = "one_expert_class"
SEVERAL_CLASSES = "two_or_more_expert_classes"
GROUP_TITLES = {
    ONE_CLASS: "Expert found one class",
    SEVERAL_CLASSES: "Expert found two or more classes",
}

logger = logging.getLogger("render_mse_problem")


def expert_paths_of(
    paths: DatasetSplit, scene_seed: int, classes: tuple[str, ...]
) -> list[tuple[str, int, np.ndarray]]:
    """The expert paths of a scene that are drawn: one per named class.

    Args:
        paths: The paths of the split with one path per homotopy class and
            scene, the one with the lowest planner seed.
        scene_seed: Seed of the scene.
        classes: Names of the classes, in the order in which they are drawn.

    Returns:
        For every class its name, the planner seed of its path and the path as
        waypoints, shape ``(K, dof)`` [rad].

    Raises:
        AnalysisError: If the scene has no path of one of the classes, or
            more than one obstacle, so that a class is not one label.
    """
    drawn = []
    for name in classes:
        rows = [
            row
            for row in np.flatnonzero(paths.scene_seeds == scene_seed)
            if [PASSAGE_NAMES[code] for code in paths.passages[row] if code != EMPTY_SLOT] == [name]
        ]
        if len(rows) != 1:
            raise AnalysisError(
                f"scene seed {scene_seed}: expected one selected expert path of the class "
                f"{name!r} against the one obstacle of the scene, found {len(rows)}"
            )
        drawn.append((name, int(paths.planner_seeds[rows[0]]), paths.targets[rows[0]]))
    return drawn


def collision_configuration(blocked: BlockedPath) -> np.ndarray:
    """The configuration at which the robot is drawn with a link through the box.

    Args:
        blocked: The path of the model.

    Returns:
        The middle one of the dense samples of the path at which the axis of
        a link passes through the box, the earlier of two [rad].
    """
    return blocked.through[(len(blocked.through) - 1) // 2]


def scene_overlays(
    blocked: BlockedPath, expert: list[tuple[str, int, np.ndarray]], render: RenderConfig
) -> list[PathOverlay]:
    """The lines of the picture: the paths of the expert, then the path of the model over them.

    Args:
        blocked: The path of the model in its scene.
        expert: The expert paths that are drawn (``expert_paths_of``).
        render: Render config.

    Returns:
        The overlays, in the order in which they are drawn. Every line is
        the tool path of its waypoints joined by straight joint-space
        segments, sampled as the collision checker samples them.
    """
    scene = blocked.scene

    def tool_positions(configurations: np.ndarray) -> np.ndarray:
        return tool_path(scene.model, scene.robot, configurations)

    overlays = [
        class_path_overlay(
            render, tool_positions(scene.checker.path_configurations(path)), Passage(name)
        )
        for name, _, path in expert
    ]
    overlays.append(
        planned_path_overlay(
            render,
            tool_positions(scene.checker.path_configurations(blocked.path)),
            tool_positions(blocked.path),
            None,
        )
    )
    return overlays


def legend_of(expert: list[tuple[str, int, np.ndarray]], render: RenderConfig) -> dict[str, str]:
    """What the colours of the picture stand for; the image itself has no legend.

    Args:
        expert: The expert paths that are drawn (``expert_paths_of``).
        render: Render config of the picture.

    Returns:
        For every thing that is drawn in a colour of its own, that colour as
        ``#rrggbb``. The box is see-through, so what lies behind it takes on
        some of its colour.
    """
    palette = render.palette
    legend = {
        f"path of the expert, {name}": getattr(palette.passages, name) for name, _, _ in expert
    }
    return {
        **legend,
        "path of the model": palette.path,
        "waypoints of the model and the marks of its direction": palette.waypoint,
        "robot at a configuration of the model's path with a link through the box": palette.path,
        "robot at the goal": palette.ghost,
        "box": palette.obstacle,
    }


def below_the_expert(deviations: Sequence[SampleDeviation]) -> int:
    """Counts the paths that leave the straight motion less than the expert does on average.

    Args:
        deviations: The deviation of some paths of the model.

    Returns:
        The number of them below the mean of the expert paths of their scene:
        the points below the diagonal of the plot.
    """
    return sum(sample.deviation < sample.expert_mean for sample in deviations)


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="finished run of scripts/train.py")
    parser.add_argument("--name", required=True, help="name of the run, e.g. mse_problem")
    parser.add_argument(
        "--config", type=Path, default=FIGURE_CONFIG, help="figure config (default: shipped)"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Makes the picture of the MSE problem from a training run.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.use_deterministic_algorithms(True)
    try:
        figure_config = load_config(args.config, MseProblemFigureConfig)
        render = load_config(CONFIGS_DIR / figure_config.render, RenderConfig)
        trained = load_trained_run(args.run, "selected", REPO_ROOT)
        training, robot, collision = trained.training, trained.robot, trained.collision
        checkpoint, model = trained.checkpoint, trained.checkpoint.model
        if training.model != MODEL_KIND:
            raise AnalysisError(
                f"{args.run} is a run of the model {training.model!r}; the picture is that of "
                f"the MSE baseline, the model {MODEL_KIND!r}"
            )
        dataset_dir = args.data_dir / training.data.dataset
        expert = load_expert_paths(dataset_dir, training.data.validation_split)
        if expert.dataset_version != checkpoint.dataset_version:
            raise AnalysisError(
                f"{dataset_dir} has the content hash {expert.dataset_version}, the model was "
                f"trained on {checkpoint.dataset_version}"
            )
        waypoints = training.data.waypoints
        split = training.data.validation_split
        all_paths = load_split(dataset_dir, split, waypoints=waypoints, selection="all")
        one_per_class = load_split(
            dataset_dir, split, waypoints=waypoints, selection="one_per_class"
        )
        if training.validation.scenes is not None:
            # The scenes of the validation passes of the run, whose rates it recorded; the
            # expert paths that the deviations are compared with are those of these scenes.
            expert, _ = selection_and_held_out(expert, training.validation.scenes)
            all_paths = split_of_scenes(all_paths, np.unique(expert.scene_seeds))
        validator = Validator(
            expert, robot, collision, REPO_ROOT, training.validation.samples, training.seed
        )
        report = validator(model)
        recorded = (dict(trained.recorded), dict(checkpoint.validation))
        if report.rates() != recorded[0] or report.rates() != recorded[1]:
            raise AnalysisError(
                f"the stored model gives the validation rates {report.rates()}; its run "
                f"recorded {recorded[0]} and its checkpoint {recorded[1]}"
            )
        qualifying = paths_through_the_obstacle(
            validator, model, report, figure_config.expert_classes
        )
        if not qualifying:
            raise AnalysisError(
                "no validation scene qualifies: none in which the expert found the classes "
                f"{', '.join(figure_config.expert_classes)} and the path of the model has a "
                "link through the box"
            )
        # The rule: of the scenes that qualify, the one with the lowest seed.
        chosen = min(qualifying, key=lambda blocked: blocked.scene_seed)
        drawn = expert_paths_of(one_per_class, chosen.scene_seed, figure_config.expert_classes)
        deviations, not_finite = sample_deviations(
            validator, model, report, all_paths.scene_seeds, all_paths.targets
        )
        if not deviations:
            raise AnalysisError("no path of the model has finite values: there is nothing to plot")
        summary = summarize_deviations(
            validator, model, report, all_paths.scene_seeds, all_paths.targets
        )
        groups = {
            ONE_CLASS: [sample for sample in deviations if sample.expert_classes == 1],
            SEVERAL_CLASSES: [sample for sample in deviations if sample.expert_classes > 1],
        }
        scene = chosen.scene.scene
        at_collision = collision_configuration(chosen)
        # The box see-through: a link of the robot is inside it.
        look = dataclasses.replace(
            render,
            palette=dataclasses.replace(
                render.palette, obstacle_opacity=figure_config.obstacle_opacity
            ),
        )
        overlays = scene_overlays(chosen, drawn, look)
        ghost = GhostOverlay(
            configuration=at_collision,
            color=look.palette.path,
            opacity=figure_config.collision_ghost_opacity,
        )
        q_start, q_goal = np.array(scene.q_start), np.array(scene.q_goal)
        # Drawn before the run folder is made: a machine without a graphics context, or a
        # plot that fails, leaves no run behind.
        with SceneRenderer(robot, scene, look, REPO_ROOT) as renderer:
            renderer.frame([q_start, q_goal, at_collision], overlays)
            image = renderer.render(q_start, ghost=q_goal, overlays=overlays, more_ghosts=[ghost])
        config: dict[str, Any] = {
            "script": Path(__file__).name,
            "figure": to_data(figure_config),
            "render": to_data(render),
            "rule": {
                "scenes": f"the split {split!r} of the dataset; a class is the one label of a "
                "scene with one obstacle",
                "expert_classes": list(figure_config.expert_classes),
                "path_of_the_model": "a link whose axis passes through the box",
                "of_several": "the lowest scene seed",
            },
            "training_run": args.run.name,
            "training_run_commit": trained.commit,
            **trained.stored,
            "dataset": {"name": training.data.dataset, "content_hash": checkpoint.dataset_version},
            "model": {
                "checkpoint": trained.checkpoint_file,
                "epoch": checkpoint.epoch,
                "validation": dict(checkpoint.validation),
                "git_commit": checkpoint.git_commit,
                "work_tree_modified": checkpoint.work_tree_modified,
            },
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, checkpoint, training run, robot model and dataset errors are ValueErrors;
    # MuJoCo raises a FatalError if it cannot draw.
    except (OSError, RunError, AnalysisError, ValueError, mujoco.FatalError) as err:
        logger.error("error: %s", err)
        return 1

    try:
        figures = run_dir / FIGURES_DIR
        figures.mkdir()
        image_file = Path(FIGURES_DIR) / f"scene_{chosen.scene_seed:04d}.png"
        with (run_dir / image_file).open("xb") as file:
            mpl_image.imsave(file, image, format="png")

        with plot_style():
            plot = plot_deviations(
                [
                    (
                        GROUP_TITLES[name],
                        [sample.expert_mean for sample in group],
                        [sample.deviation for sample in group],
                        [sample.success for sample in group],
                    )
                    for name, group in groups.items()
                    if group
                ],
                render.plots,
                model_name=MODEL_NAME,
                scenes=f"{len(report.scenes)} validation scenes",
            )
            plot_files = save_figure(plot, figures / DEVIATION_FIGURE)
    except (OSError, ValueError) as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s; %s stays unfinished", err, run_dir)
        return 1

    of_chosen = next(sample for sample in deviations if sample.scene_seed == chosen.scene_seed)
    metrics = {
        "qualifying_scene_seeds": [blocked.scene_seed for blocked in qualifying],
        "validation_scenes": len(report.scenes),
        "scene": {
            "scene_seed": chosen.scene_seed,
            "image": image_file.as_posix(),
            "legend": legend_of(drawn, look),
            "expert_classes_in_the_scene": list(chosen.expert_classes),
            "expert_paths_drawn": [
                {"class": name, "planner_seed": planner_seed} for name, planner_seed, _ in drawn
            ],
            "path_of_the_model": {
                "class": chosen.path_class,
                "reasons": list(chosen.diagnosis.reasons),
                "link_through_obstacle": chosen.diagnosis.link_through_obstacle,
                "share_of_path_closer_than_the_margin": chosen.diagnosis.blocked_share,
                "dense_samples_with_a_link_through_the_box": len(chosen.through),
                "configuration_of_the_robot_drawn_in_the_box_rad": at_collision.tolist(),
                "waypoints_rad": chosen.path.tolist(),
            },
            "deviation_from_the_straight_motion_rad": {
                "model": of_chosen.deviation,
                "expert_mean": of_chosen.expert_mean,
                "expert_smallest": of_chosen.expert_smallest,
                "expert_largest": of_chosen.expert_largest,
            },
        },
        "deviation_plot": {
            "files": [(Path(FIGURES_DIR) / file.name).as_posix() for file in plot_files],
            "paths": len(deviations),
            "paths_left_out_as_not_finite": not_finite,
            "below_the_mean_of_the_expert": below_the_expert(deviations),
            # A path below the expert is no sign of averaging two classes by itself:
            # compare the scenes in which the expert found one class with the others.
            "by_expert_classes": {
                name: {"paths": len(group), "below_the_mean_of_the_expert": below_the_expert(group)}
                for name, group in groups.items()
            },
            "points": [dataclasses.asdict(sample) for sample in deviations],
        },
        "deviation_from_the_straight_motion": summary,
    }
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info(
        "scenes that qualify: %s; chosen: %d",
        metrics["qualifying_scene_seeds"],
        chosen.scene_seed,
    )
    logger.info(
        "scene: %s", {k: v for k, v in metrics["scene"].items() if k != "path_of_the_model"}
    )
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
