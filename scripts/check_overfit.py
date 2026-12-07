"""Checks the way from the dataset to the judge: a model must learn a few scenes by heart.

Trains the model of a training config on a few training scenes in which the
expert found one homotopy class (``configs/analysis/overfit.yaml``), on one path
per scene, without choosing a model by validation and for a fixed number of
epochs, and validates the model after the last epoch on the same scenes, with
the validation that judges every model (``movefree.learning.metrics``). A
model that has learned its training paths by heart returns them, and the paths
of the expert pass the judge. A success rate clearly below 1 therefore does not
point at the model but at a fault on the way.

What the check proves is the output side: that the targets, the normalization
of the joint angles there and back, the order of the waypoints, the assembly
of a path and the scene of the validator fit together. It does not prove that
the model is given the obstacle: a few scenes are told apart by their start
alone, so they are learned by heart with the obstacle slots emptied as well.
What the network is given, and whether its path depends on the box, is checked
on a stored model by ``scripts/analyze_model.py``. Nor does it say anything
about the validation split or about generalization.

Whatever path selection the training config names, the check trains on one
path per homotopy class (``one_per_class``), so on one path per scene: with
several paths of one class in a scene, a model that predicts one path per scene
learns their mean, which the judge need not pass, and a low rate would no
longer point at the way from the dataset to the judge.

The number of epochs is fixed in the config and nothing waits for the loss to
settle: the metrics hold the loss of the last epoch, which is the one that is
judged, next to the lowest loss of the run, since the loss of Adam can spike.

The run folder under ``runs/`` holds the resolved configuration, the git
commit, the environment, ``dataset_version.txt`` and, last, ``metrics.json``:
the rates on the learned scenes with their Wilson intervals, the reasons of
the failures if there are any, the training loss and the rates of every
validation pass, and the first pass at which every path passed.

Usage:
    python scripts/check_overfit.py --name overfit_mse_development
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.config import (
    CollisionConfig,
    ModelAnalysisConfig,
    OverfitCheckConfig,
    RobotConfig,
    TrainingConfig,
    ValidationConfig,
    load_config,
    to_data,
)
from movefree.learning import (
    TARGET_CHECKS_DIR,
    AnalysisError,
    DeviceError,
    EpochRecord,
    TrainingError,
    TrainingResult,
    Validator,
    build_model,
    diagnose_pass,
    load_memorization_data,
    select_device,
    summarize_failures,
    summarize_rates,
    train,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
OVERFIT_CONFIG = CONFIGS_DIR / "analysis" / "overfit.yaml"
DATASET_VERSION_FILE = "dataset_version.txt"
# The path selection of the check: in a scene of one class, one path.
ONE_PATH_PER_SCENE = "one_per_class"

logger = logging.getLogger("check_overfit")


def summarize_check(
    result: TrainingResult, failures: dict[str, Any], confidence_level: float, training_time: float
) -> dict[str, Any]:
    """Condenses a memorization training into the metrics of its run.

    Args:
        result: The outcome of the training; its last epoch is what is judged.
        failures: Why the paths of the last epoch fail
            (``movefree.learning.summarize_failures``).
        confidence_level: Level of the Wilson intervals.
        training_time: Wall-clock time of the training with its passes [s].

    Returns:
        JSON-serializable metrics: ``learned_scenes``, the rates of the model
        after the last epoch on the scenes it was trained on, with intervals;
        ``failures``; the training loss of the first and of the last epoch
        and its lowest value; ``passes``, the epoch, the training loss and
        the rates of every validation pass; ``first_pass_with_every_path``,
        the first epoch with a pass in which every sample succeeded, or
        ``None``; and the training time.
    """
    history = result.history
    passes = [record for record in history if record.validation is not None]
    complete = [record.epoch for record in passes if record.validation["per_sample_success"] == 1.0]
    return {
        "epochs": len(history),
        "learned_scenes": summarize_rates(result.last_report, confidence_level),
        "failures": failures,
        "train_loss": {
            "first_epoch": history[0].train_loss,
            "last_epoch": history[-1].train_loss,
            "lowest": min(record.train_loss for record in history),
        },
        "passes": [
            {"epoch": record.epoch, "train_loss": record.train_loss, **record.validation}
            for record in passes
        ],
        "first_pass_with_every_path": complete[0] if complete else None,
        "training_time_s": training_time,
    }


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, e.g. overfit_mse")
    parser.add_argument(
        "--config", type=Path, default=OVERFIT_CONFIG, help="overfit config (default: shipped)"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the overfit check.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 if the check ran, whatever its rate; 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.use_deterministic_algorithms(True)
    try:
        check = load_config(args.config, OverfitCheckConfig)
        training = load_config(CONFIGS_DIR / check.training, TrainingConfig)
        # One path per scene, whatever the training config selects.
        training = dataclasses.replace(
            training, data=dataclasses.replace(training.data, selection=ONE_PATH_PER_SCENE)
        )
        analysis = load_config(CONFIGS_DIR / check.analysis, ModelAnalysisConfig)
        robot = load_config(CONFIGS_DIR / training.robot, RobotConfig)
        collision = load_config(CONFIGS_DIR / training.collision, CollisionConfig)
        device = select_device(training.device)
        data = load_memorization_data(
            training.data,
            args.data_dir,
            robot,
            collision,
            REPO_ROOT,
            device,
            scenes=check.scenes,
            expert_classes=check.expert_classes,
            cache_dir=args.data_dir / TARGET_CHECKS_DIR,
        )
        validator = Validator(
            data.validation_expert,
            robot,
            collision,
            REPO_ROOT,
            training.validation.samples,
            training.seed,
        )
        scene_seeds = [int(seed) for seed in np.unique(data.train.paths.scene_seeds)]
        config = {
            "script": Path(__file__).name,
            "check": to_data(check),
            "training": to_data(training),
            "analysis": to_data(analysis),
            "robot": to_data(robot),
            "collision": to_data(collision),
            "dataset": {"name": training.data.dataset, "content_hash": data.dataset_version},
            "scene_seeds": scene_seeds,
            "paths": len(data.train.paths.targets),
            "torch_threads": torch.get_num_threads(),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, robot model and dataset errors are ValueErrors.
    except (OSError, RunError, DeviceError, ValueError) as err:
        logger.error("error: %s", err)
        return 1
    with (run_dir / DATASET_VERSION_FILE).open("x", encoding="utf-8") as file:
        file.write(f"{data.dataset_version}\n{training.data.dataset}\n")
    logger.info("learning %d paths of the scenes %s", config["paths"], scene_seeds)

    def log_pass(record: EpochRecord) -> None:
        if record.validation is not None:
            logger.info(
                "epoch %d: train loss %.3e, per-sample success %.3f",
                record.epoch,
                record.train_loss,
                record.validation["per_sample_success"],
            )

    model = build_model(training, data.normalization, device)
    started = time.perf_counter()
    try:
        result = train(
            model,
            data,
            dataclasses.replace(training.optimization, epochs=check.epochs),
            ValidationConfig(training.validation.samples, check.validation_every_epochs),
            validator,
            training.seed,
            log_pass,
            cvae=training.cvae,
        )
        # No selection: the model after the last epoch is the one that is judged.
        model.load_state_dict(result.last_state)
        diagnoses = diagnose_pass(validator, model, result.last_report)
    except (TrainingError, AnalysisError) as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s", err)
        return 1
    failures = summarize_failures(diagnoses, analysis.clearance_edges, collision.safety_margin)
    metrics = summarize_check(
        result, failures, analysis.confidence_level, time.perf_counter() - started
    )
    # Whether the targets were checked in this run or a record of the same check was found.
    metrics["target_checks"] = {
        name: {"key": check.key, "reused": check.reused}
        for name, check in data.target_checks.items()
    }
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("learned scenes: %s", metrics["learned_scenes"]["per_sample_success"])
    logger.info("failures: %s", failures["by_reasons"])
    logger.info("train loss: %s", metrics["train_loss"])
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
