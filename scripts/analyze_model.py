"""Analyzes the paths of the model of a training run: rates with intervals, failure reasons.

Reads a finished run of ``scripts/train.py``, loads its stored model (the
selected one, or with ``--checkpoint last`` the one after the last epoch) and
validates it again with the configuration that is stored in the run, on the
validation scenes and on the scenes it was trained on. If the training set
some validation scenes apart for its passes (``validation.scenes``), the model
is first checked on those, where it must give the rates that its run recorded,
and everything below is then measured on the other validation scenes, which
the selection of the model never saw (``held_out`` in the metrics). The rates
on training scenes are measured on at most ``training_scenes`` of them
(``configs/analysis/model.yaml``), those with the lowest seeds. With the first k
planner seeds of the training config (``data.planner_seeds``) the divergence of
the posterior and the decoder at its mean use the paths of those seeds, as the
training did; what the paths of a model are compared with, the classes that
the expert found, its deviation from the straight motion and the spread of its
paths, stays every stored path of a scene. The verdict on a path
is that of the validation (``movefree.learning.metrics``), the judge of the
benchmark. The analysis adds, in a run folder of its own:

* every rate with a Wilson interval (``configs/analysis/model.yaml``): the
  any-of-N and the per-sample success rate, the class coverage, and per
  homotopy class the coverage and the success of the samples of that class;
* the success rate by the number of classes that the expert found in a scene,
  one against two or more: a model that averages the paths of several classes
  should do worse where the expert found several;
* why the paths of the validation scenes fail: a waypoint outside the joint
  position limits, or a collision with the box, with the floor or of the robot
  with itself (a path can have several reasons); and for the paths that fail
  at the box the smallest signed distance to it, whether a link passes through
  it and the share of the path that is closer than the safety margin, so that
  a near miss can be told from a path through the middle of the box;
* how far the paths leave the straight joint-space motion from start to goal,
  against the stored paths of the expert in the same scene: a model that
  averages several ways around the box gives way less than any of them;
* what the network is given of a scene (the stored encoding, up to float32)
  and by how much its path moves when it is given the box of another scene:
  a model that does not use the obstacle returns the same path;
* the validation again with the box of another validation scene shown to the
  model and the paths judged against the true box, next to the validation
  with the true box, sample by sample: a model whose paths succeed as often
  with the wrong box hardly reads the box;
* the time of one validation pass by step: rebuilding the scenes, sampling,
  the check of the judge, the labelling; and the time of one check for a path
  that succeeds and for one that fails, since the judge stops at the first
  configuration that is not free;
* for a CVAE, the check for posterior collapse (``latent``): the KL divergence
  from the posterior to the prior by latent dimension, on the training paths
  and on the validation paths; how far the samples of one scene are apart,
  next to the stored paths of the expert in that scene; and how many
  different homotopy classes the samples of a scene have. The class coverage
  is among the rates. Also the success of the decoder at the mean of the
  posterior of the expert paths, on the training and on the validation scenes:
  what it reaches when it is told which path is meant, against its samples
  from the prior; and the any-of-N success rate on the validation scenes for
  several numbers N of candidates, with the time of their check.

A link whose axis passes through the box is the deepest kind of collision; the
checker gives no depth for it, so these paths are counted apart from those
whose smallest distance to the box is measured.

The analysis ends with an error if the stored model does not give the
validation rates that its run recorded for it, or if a failure has no reason.

The model is run on the CPU. The times are those of one pass on the machine of
the analysis and are no benchmark timings.

Usage:
    python scripts/analyze_model.py --run runs/<training run> --name analysis_mse_development
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.config import ModelAnalysisConfig, load_config, to_data
from movefree.learning import (
    CHECKPOINTS,
    PASS_STEPS,
    AnalysisError,
    CvaeModel,
    PosteriorMeans,
    ValidationReport,
    Validator,
    check_inputs,
    diagnose_pass,
    first_scenes,
    load_expert_paths,
    load_split,
    load_trained_run,
    paths_of_scenes,
    selection_and_held_out,
    split_of_scenes,
    summarize_candidates,
    summarize_deviations,
    summarize_failures,
    summarize_kl,
    summarize_obstacle_exchange,
    summarize_rates,
    summarize_sample_spread,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
ANALYSIS_CONFIG = CONFIGS_DIR / "analysis" / "model.yaml"
logger = logging.getLogger("analyze_model")


def reconstruction_rates(report: ValidationReport, confidence_level: float) -> dict[str, Any]:
    """The rates of a pass of the decoder at the mean of the posterior of the expert paths.

    Args:
        report: A validation pass of ``movefree.learning.PosteriorMeans``: for
            every scene the reconstructions of its expert paths.
        confidence_level: Level of the intervals.

    Returns:
        The rates of ``movefree.learning.summarize_rates``, in which
        ``per_sample_success`` is the mean over the scenes of the share of
        valid reconstructions of a scene, ``any_of_n_success`` the share of
        scenes with a valid one and ``returned_samples`` the mean number of
        reconstructions per scene; and ``paths``, the valid reconstructions
        of all of them, in which a scene with several paths counts with each.

    Raises:
        AnalysisError: If a scene has no reconstruction: none of the expert
            paths was matched to it, and it would count as a failure.
    """
    without = [scene.scene_seed for scene in report.scenes if not scene.sample_success]
    if without:
        raise AnalysisError(
            f"{len(without)} scene(s) have no expert path to decode from the mean of its "
            f"posterior, the first with the seed {without[0]}"
        )
    valid = sum(sum(scene.sample_success) for scene in report.scenes)
    total = sum(len(scene.sample_success) for scene in report.scenes)
    return summarize_rates(report, confidence_level) | {
        "paths": {"count": valid, "total": total, "rate": valid / total}
    }


def check_times(validator: Validator) -> dict[str, Any]:
    """The time of one check of the judge in the last pass of a validator, by its verdict.

    The judge checks the waypoints first and stops at the first configuration
    that is not free, so a path that fails costs less than one that is checked
    from start to goal, and least when one of its waypoints is not free.

    Args:
        validator: The validator, after a pass.

    Returns:
        For the successful and for the failed paths: their number and the
        mean time of one check [s], ``None`` without such a path.
    """
    times: dict[bool, list[float]] = {True: [], False: []}
    for success, seconds in validator.last_pass_checks:
        times[success].append(seconds)
    return {
        name: {
            "paths": len(times[success]),
            "mean_check_s": float(np.mean(times[success])) if times[success] else None,
        }
        for name, success in (("successful_paths", True), ("failed_paths", False))
    }


def pass_times(validator: Validator, report: ValidationReport) -> dict[str, Any]:
    """The time of the last pass of a validator by step, with what it covered.

    Args:
        validator: The validator, after a pass.
        report: That pass.

    Returns:
        The number of scenes and of paths, each of which the judge checks
        once; the time to rebuild the scenes with their checkers; the time of
        every step of the pass; and each of them per scene or per path [s].
    """
    scenes = len(report.scenes)
    paths = sum(len(scene.sample_success) for scene in report.scenes)
    times = validator.last_pass_times
    return {
        "scenes": scenes,
        "paths": paths,
        "rebuilding_the_scenes_s": validator.build_time,
        "rebuilding_per_scene_s": validator.build_time / scenes,
        **{f"{step}_s": times[step] for step in PASS_STEPS},
        "sampling_per_scene_s": times["sampling"] / scenes,
        **{
            f"{step}_per_path_s": times[step] / paths if paths else None
            for step in ("check", "labelling")
        },
        "pass_s": sum(times.values()),
    }


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="finished run of scripts/train.py")
    parser.add_argument(
        "--name", required=True, help="name of the run, e.g. analysis_mse_development"
    )
    parser.add_argument(
        "--checkpoint",
        choices=tuple(CHECKPOINTS),
        default="selected",
        help="which stored model: the selected one (default) or the one after the last epoch",
    )
    parser.add_argument(
        "--config", type=Path, default=ANALYSIS_CONFIG, help="analysis config (default: shipped)"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Analyzes the model of a training run.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.use_deterministic_algorithms(True)
    try:
        analysis = load_config(args.config, ModelAnalysisConfig)
        trained = load_trained_run(args.run, args.checkpoint, REPO_ROOT)
        training, robot, collision = trained.training, trained.robot, trained.collision
        checkpoint, recorded = trained.checkpoint, dict(trained.recorded)
        dataset_dir = args.data_dir / training.data.dataset
        validation_expert = load_expert_paths(dataset_dir, training.data.validation_split)
        # The same paths as waypoints, for how far they leave the straight motion.
        validation_paths = load_split(
            dataset_dir,
            training.data.validation_split,
            waypoints=training.data.waypoints,
            selection="all",
        )
        if validation_expert.dataset_version != checkpoint.dataset_version:
            raise AnalysisError(
                f"{dataset_dir} has the content hash {validation_expert.dataset_version}, the "
                f"model was trained on {checkpoint.dataset_version}"
            )
        # The validation paths that are selected like the training paths.
        validation_selected = load_split(
            dataset_dir,
            training.data.validation_split,
            waypoints=training.data.waypoints,
            selection=training.data.selection,
            planner_seeds=training.data.planner_seeds,
        )
        # The scenes of the validation passes of the training, whose rates the run
        # recorded, and the scenes that are reported on: the held-out ones if the
        # training set some apart for the selection, otherwise the same.
        held_out = training.validation.scenes is not None
        selection_expert = validation_expert
        if held_out:
            selection_expert, validation_expert = selection_and_held_out(
                validation_expert, training.validation.scenes
            )
            reported = np.unique(validation_expert.scene_seeds)
            validation_paths = split_of_scenes(validation_paths, reported)
            validation_selected = split_of_scenes(validation_selected, reported)
        # The scenes that the model was trained on: the share of the training split.
        trained_on = first_scenes(
            load_split(
                dataset_dir,
                training.data.train_split,
                waypoints=training.data.waypoints,
                selection=training.data.selection,
                planner_seeds=training.data.planner_seeds,
            ),
            training.data.train_scene_fraction,
        )
        # The rates on training scenes are measured on those with the lowest seeds.
        rated = np.unique(trained_on.scene_seeds)[: analysis.training_scenes]
        trained_and_rated = split_of_scenes(trained_on, rated)
        training_expert = paths_of_scenes(
            load_expert_paths(dataset_dir, training.data.train_split), rated
        )
        samples, seed = training.validation.samples, training.seed
        selection_validator = Validator(
            selection_expert, robot, collision, REPO_ROOT, samples, seed
        )
        validator = selection_validator
        if held_out:
            validator = Validator(validation_expert, robot, collision, REPO_ROOT, samples, seed)
        training_validator = Validator(training_expert, robot, collision, REPO_ROOT, samples, seed)
        config = {
            "script": Path(__file__).name,
            "analysis": to_data(analysis),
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
                "torch_version": checkpoint.torch_version,
            },
            "torch_threads": torch.get_num_threads(),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, checkpoint, training run, robot model and dataset errors are ValueErrors.
    except (OSError, RunError, AnalysisError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    model = checkpoint.model
    try:
        selection_report = selection_validator(model)
        rates = selection_report.rates()
        if rates != recorded or rates != dict(checkpoint.validation):
            raise AnalysisError(
                f"the stored model gives the validation rates {rates}; its run "
                f"recorded {recorded} and its checkpoint {dict(checkpoint.validation)}"
            )
        # What is reported: the scenes that the selection did not see, if there are any.
        report = validator(model) if held_out else selection_report
        times = pass_times(validator, report) | check_times(validator)
        failures = summarize_failures(
            diagnose_pass(validator, model, report),
            analysis.clearance_edges,
            collision.safety_margin,
        )
        deviations = summarize_deviations(
            validator, model, report, validation_paths.scene_seeds, validation_paths.targets
        )
        # One encoding per validation scene, in the order of the scene seeds.
        _, first_rows = np.unique(validation_expert.scene_seeds, return_index=True)
        inputs = check_inputs(
            model.normalization, model, validation_expert.inputs[first_rows], seed
        )
        # The same samples with the box of another scene, judged against the true box:
        # a model that reads the box should then do clearly worse.
        exchange = summarize_obstacle_exchange(
            validator,
            model,
            report,
            validation_expert.inputs[first_rows],
            len(robot.joints),
            analysis.confidence_level,
        )
        training_report = training_validator(model)
        latent = candidates = None
        if isinstance(model, CvaeModel):
            # The check for posterior collapse: does the model use its latent variable?
            latent = {
                "kl_from_the_posterior_to_the_prior": {
                    "training_paths": summarize_kl(model, trained_on),
                    "validation_paths": summarize_kl(model, validation_selected),
                },
                "samples_of_a_scene": summarize_sample_spread(
                    validator, model, report, validation_paths
                ),
                # What the decoder reaches when it is told which path is meant: the
                # expert paths decoded from the mean of their posterior. The gap to
                # the samples from the prior is what the prior costs.
                "decoder_at_the_posterior_mean": {
                    "training_scenes": reconstruction_rates(
                        training_validator(PosteriorMeans(model, trained_and_rated)),
                        analysis.confidence_level,
                    ),
                    "validation_scenes": reconstruction_rates(
                        validator(PosteriorMeans(model, validation_selected)),
                        analysis.confidence_level,
                    ),
                },
            }
            # One pass with the largest number of candidates; the first N are those for N.
            many = Validator(
                validation_expert,
                robot,
                collision,
                REPO_ROOT,
                max(analysis.candidate_counts),
                seed,
            )
            candidates = summarize_candidates(
                many(model),
                many.last_pass_checks,
                analysis.candidate_counts,
                analysis.confidence_level,
            )
    except AnalysisError as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s", err)
        return 1
    metrics = {
        "confidence_level": analysis.confidence_level,
        "validation_scenes": {
            # Whether these are scenes that the selection of the model did not see.
            "held_out": held_out,
            **summarize_rates(report, analysis.confidence_level),
            "failures": failures,
            "deviation_from_the_straight_motion": deviations,
            "inputs": inputs,
            "obstacle_of_another_scene": exchange,
        },
        "training_scenes": summarize_rates(training_report, analysis.confidence_level),
        "validation_pass_time": times,
    }
    if held_out:
        # The scenes of the validation passes of the training, on which the model was
        # selected: its rates there are the best of the passes it could be selected from.
        metrics["selection_scenes"] = summarize_rates(selection_report, analysis.confidence_level)
    if latent is not None:
        metrics["latent"] = latent
        metrics["validation_scenes"]["candidates"] = candidates
    write_json(run_dir / METRICS_FILE, metrics)

    for name in ("validation_scenes", "training_scenes"):
        rates = metrics[name]
        logger.info(
            "%s: any-of-%d success %s, by expert classes %s",
            name,
            samples,
            rates["any_of_n_success"],
            rates["by_expert_classes"],
        )
    logger.info("failures on the validation scenes: %s", failures)
    logger.info("deviation from the straight motion: %s", deviations)
    logger.info("inputs: %s", inputs)
    logger.info("with the obstacle of another scene: %s", exchange)
    logger.info("one validation pass: %s", times)
    if latent is not None:
        logger.info("latent variable: %s", latent)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
