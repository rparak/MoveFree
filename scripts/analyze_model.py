"""Analyzes the paths of the model of a training run: rates with intervals, failure reasons.

Reads a finished run of ``scripts/train.py``, loads its stored model (the
selected one, or with ``--checkpoint last`` the one after the last epoch) and
validates it again with the configuration that is stored in the run, on the
validation scenes and on the scenes it was trained on. The verdict on a path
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
* the time of one validation pass by step: rebuilding the scenes, sampling,
  the check of the judge, the labelling; and the time of one check for a path
  that succeeds and for one that fails, since the judge stops at the first
  configuration that is not free.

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
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from movefree.bench.runs import (
    CONFIG_FILE,
    METRICS_FILE,
    RunError,
    create_run,
    stored_git_state,
    write_json,
)
from movefree.config import (
    CollisionConfig,
    ModelAnalysisConfig,
    RobotConfig,
    TrainingConfig,
    from_dict,
    load_config,
    to_data,
)
from movefree.learning import (
    PASS_STEPS,
    RATE_NAMES,
    AnalysisError,
    ValidationReport,
    Validator,
    check_inputs,
    diagnose_pass,
    first_scenes,
    load_checkpoint,
    load_expert_paths,
    load_split,
    paths_of_scenes,
    summarize_deviations,
    summarize_failures,
    summarize_rates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
ANALYSIS_CONFIG = CONFIGS_DIR / "analysis" / "model.yaml"
# The stored models of a training run, and where its metrics record their validation.
CHECKPOINTS = {
    "selected": ("checkpoint.pt", "selected"),
    "last": ("checkpoint_last.pt", "last_epoch"),
}

logger = logging.getLogger("analyze_model")


def recorded_rates(metrics_of_run: dict[str, Any], record: str, epoch: int) -> dict[str, float]:
    """Reads the validation rates that a training run recorded for one of its stored models.

    Args:
        metrics_of_run: The ``metrics.json`` of the training run.
        record: Where it records the model: ``selected`` or ``last_epoch``.
        epoch: The epoch that the checkpoint of the model names.

    Returns:
        The three rates of the validation pass of that model.

    Raises:
        AnalysisError: If the record is of another epoch than the checkpoint:
            the file is not the model that the record describes.
    """
    recorded = metrics_of_run[record]
    if recorded["epoch"] != epoch:
        raise AnalysisError(
            f"the checkpoint holds the model of epoch {epoch}, the record {record!r} of its "
            f"run is that of epoch {recorded['epoch']}"
        )
    # The record of the selected epoch holds its full validation, that of the last epoch
    # its rates; both name the three rates.
    return {name: recorded["validation"][name] for name in RATE_NAMES}


def check_times(validator: Validator) -> dict[str, Any]:
    """The time of one check of the judge in the last pass of a validator, by its verdict.

    The judge stops at the first configuration that is not free, so a path
    that fails costs less than one that is checked from start to goal.

    Args:
        validator: The validator, after a pass.

    Returns:
        For the successful and for the failed paths that the judge was given:
        their number and the mean time of one check [s], ``None`` without
        such a path.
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
        The number of scenes and of paths; the number of paths that were
        given to the judge (a path with a waypoint that is not finite or
        outside the joint limits fails without it); the time to rebuild the
        scenes with their checkers; the time of every step of the pass; and
        each of them per scene or per judged path [s].
    """
    scenes = len(report.scenes)
    paths = len(validator.last_pass_checks)
    times = validator.last_pass_times
    return {
        "scenes": scenes,
        "paths": sum(len(scene.sample_success) for scene in report.scenes),
        "judged_paths": paths,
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
        checkpoint_file, recorded_under = CHECKPOINTS[args.checkpoint]
        if not (args.run / METRICS_FILE).is_file():
            raise AnalysisError(f"{args.run} is not a finished run: {METRICS_FILE} is missing")
        stored = yaml.safe_load((args.run / CONFIG_FILE).read_text(encoding="utf-8"))
        metrics_of_run = json.loads((args.run / METRICS_FILE).read_text(encoding="utf-8"))
        needed = ("training", "robot", "collision")
        if (
            not isinstance(stored, dict)
            or stored.get("script") != "train.py"
            or any(key not in stored for key in needed)
            or recorded_under not in metrics_of_run
        ):
            raise AnalysisError(f"{args.run} is not a run of scripts/train.py")
        training = from_dict(TrainingConfig, stored["training"], source=str(args.run))
        robot = from_dict(RobotConfig, stored["robot"], source=str(args.run))
        collision = from_dict(CollisionConfig, stored["collision"], source=str(args.run))
        checkpoint = load_checkpoint(args.run / checkpoint_file, torch.device("cpu"))
        recorded = recorded_rates(metrics_of_run, recorded_under, checkpoint.epoch)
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
        # The scenes that the model was trained on: the share of the training split.
        trained_on = first_scenes(
            load_split(
                dataset_dir,
                training.data.train_split,
                waypoints=training.data.waypoints,
                selection=training.data.selection,
            ),
            training.data.train_scene_fraction,
        )
        training_expert = paths_of_scenes(
            load_expert_paths(dataset_dir, training.data.train_split),
            np.unique(trained_on.scene_seeds),
        )
        samples, seed = training.validation.samples, training.seed
        validator = Validator(validation_expert, robot, collision, REPO_ROOT, samples, seed)
        training_validator = Validator(training_expert, robot, collision, REPO_ROOT, samples, seed)
        config = {
            "script": Path(__file__).name,
            "analysis": to_data(analysis),
            "training_run": args.run.name,
            "training_run_commit": stored_git_state(args.run).commit,
            "training": stored["training"],
            "robot": stored["robot"],
            "collision": stored["collision"],
            "dataset": {"name": training.data.dataset, "content_hash": checkpoint.dataset_version},
            "model": {
                "checkpoint": checkpoint_file,
                "epoch": checkpoint.epoch,
                "validation": dict(checkpoint.validation),
                "git_commit": checkpoint.git_commit,
                "work_tree_modified": checkpoint.work_tree_modified,
                "torch_version": checkpoint.torch_version,
            },
            "torch_threads": torch.get_num_threads(),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, checkpoint, robot model and dataset errors are ValueErrors.
    except (OSError, RunError, AnalysisError, yaml.YAMLError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    model = checkpoint.model
    try:
        report = validator(model)
        if report.rates() != recorded or report.rates() != dict(checkpoint.validation):
            raise AnalysisError(
                f"the stored model gives the validation rates {report.rates()}; its run "
                f"recorded {recorded} and its checkpoint {dict(checkpoint.validation)}"
            )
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
        training_report = training_validator(model)
    except AnalysisError as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s", err)
        return 1
    metrics = {
        "confidence_level": analysis.confidence_level,
        "validation_scenes": {
            **summarize_rates(report, analysis.confidence_level),
            "failures": failures,
            "deviation_from_the_straight_motion": deviations,
            "inputs": inputs,
        },
        "training_scenes": summarize_rates(training_report, analysis.confidence_level),
        "validation_pass_time": times,
    }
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
    logger.info("one validation pass: %s", times)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
