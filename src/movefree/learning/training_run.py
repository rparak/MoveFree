"""A training run: a model trained from a training config and stored in a run folder.

The work of ``scripts/train.py`` as a function, ``run_training``, so that a
model can be trained from code as well (``examples/train_model.py``). It loads
the training and the validation split of the dataset, checks every target with
the collision checker of the evaluation (``movefree.learning.load_training_data``),
trains the model and stores it.

A model is selected by its paths, not by its loss. Every few epochs, and after
the last one, the model is asked for N candidate paths in every validation
scene, and every path is judged as the benchmark judges the path of a planner
(``movefree.learning.metrics``). The stored model is that of the epoch with
the highest any-of-N success rate among the passes from which a model can be
selected (``validation.selection_start``: from the first pass, or for the CVAE
only after the warm-up of its KL weight), the share of validation scenes with at
least one successful path; a tie is broken by the per-sample success rate,
then by the earlier epoch. With ``validation.scenes`` in the config the passes
run on that many validation scenes, those with the lowest seeds, and the other
validation scenes are held out from the selection.

The run folder holds the resolved configuration, the git commit, the
environment, ``dataset_version.txt`` (the content hash and the folder name of
the dataset), ``checkpoint.pt`` (the selected model with its normalization and
where it came from), ``checkpoint_last.pt`` (the model after the last epoch, in
the same format, for a look at the model without the selection) and, last,
``metrics.json``: the losses of every epoch, the rates of every validation
pass, the full validation of the selected model with the outcome of every
scene, and the times. An existing run is never overwritten. The data is loaded
and checked before the folder is made, so a dataset that fails its check
leaves no run behind. A check that passes leaves a record in
``<data directory>/target_checks/``, named by a hash of everything its result
depends on (the paths, the configs, the robot model, the code), and a later run
with the same key does not check again; ``metrics.json`` says for each split
whether its check was reused.

A run on the CPU is deterministic: the initial weights, the order of the
batches, the noise of the latent variable of a CVAE and the samples of the
validation come from streams of the seed of the config, and PyTorch is asked
for deterministic algorithms. Two runs of one config on one machine, with the
same number of threads, give the same model; the number of threads is stored
with the run. On ``cuda``, which is untested, PyTorch documents that
deterministic algorithms need the environment variable ``CUBLAS_WORKSPACE_CONFIG``.

The losses are in normalized units and are reported for information: the mean
squared error, and for the CVAE also the KL divergence from the posterior of
its latent variable to the prior, with the weight it had in every epoch.
"""

from __future__ import annotations

import dataclasses
import datetime
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from movefree.bench.runs import (
    DATASET_VERSION_FILE,
    METRICS_FILE,
    create_run,
    git_state,
    write_json,
)
from movefree.config import CollisionConfig, RobotConfig, TrainingConfig, load_config, to_data
from movefree.learning.checkpoint import save_checkpoint
from movefree.learning.data import TARGET_CHECKS_DIR, load_training_data
from movefree.learning.dataset import selection_and_held_out
from movefree.learning.features import summarize_frame_sources
from movefree.learning.metrics import ValidationReport, Validator
from movefree.learning.models import PathModel
from movefree.learning.runtime import select_device
from movefree.learning.trained import CHECKPOINTS, TRAINING_SCRIPT
from movefree.learning.training import EpochRecord, TrainingResult, build_model, train

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingRun:
    """A finished training run.

    Attributes:
        run_dir: The run folder.
        metrics: The content of its ``metrics.json`` (``summarize_training``,
            with the target checks).
    """

    run_dir: Path
    metrics: dict[str, Any]


def summarize_training(
    result: TrainingResult,
    *,
    parameters: int,
    loading_time: float,
    training_time: float,
    validation_times: Sequence[float],
) -> dict:
    """Condenses a training into the metrics of its run.

    Args:
        result: The outcome of the training.
        parameters: Number of weights of the model.
        loading_time: Wall-clock time to load and check the data [s].
        training_time: Wall-clock time of the training loop, with its
            validation passes [s].
        validation_times: Wall-clock time of every validation pass [s].

    Returns:
        JSON-serializable metrics: the number of epochs and of weights;
        ``selected``, the record of the selected epoch, whose model is
        stored, with the full validation of that model
        (``ValidationReport.summary``) and the outcome of every validation
        scene; ``last_epoch``, the record of the last epoch, for information;
        ``validation_passes`` with their number and their times; the loading
        and training times; and the record of every epoch. Losses are in
        normalized units.
    """
    history = result.history
    return {
        "epochs": len(history),
        "parameters": parameters,
        "selected": {
            **dataclasses.asdict(history[result.selected_epoch - 1]),
            "validation": result.selected_report.summary(),
            "scenes": result.selected_report.scene_records(),
        },
        "last_epoch": dataclasses.asdict(history[-1]),
        "validation_passes": {
            "count": len(validation_times),
            "total_time_s": float(sum(validation_times)),
            "mean_time_s": float(sum(validation_times) / len(validation_times)),
        },
        "loading_time_s": loading_time,
        "training_time_s": training_time,
        "history": [dataclasses.asdict(record) for record in history],
    }


def with_dataset(training: TrainingConfig, dataset: str | None) -> TrainingConfig:
    """The training config with another dataset folder, or as it is.

    The folder of a generated dataset carries the minute of its generation, so a
    config written for one copy of a dataset names another folder than a copy
    generated again from the same dataset config.

    Args:
        training: The training config.
        dataset: Folder of the dataset in the data directory, or None to keep
            the one of the config.

    Returns:
        The config, with ``data.dataset`` replaced if a folder is given.
    """
    if dataset is None:
        return training
    return dataclasses.replace(training, data=dataclasses.replace(training.data, dataset=dataset))


def run_training(
    training: TrainingConfig,
    name: str,
    *,
    runs_dir: Path,
    data_dir: Path,
    root: Path,
    configs_dir: Path | None = None,
) -> TrainingRun:
    """Trains the model of a training config and stores it in a new run folder.

    Asks PyTorch for deterministic algorithms first, for the whole process.
    Progress is logged to the logger of this module.

    Args:
        training: The training config; ``data.dataset`` names the dataset
            folder in ``data_dir``.
        name: Name of the run; the folder is ``<YYYY-MM-DD_HHMM>_<name>``.
        runs_dir: Directory of all runs.
        data_dir: Directory of all datasets; the records of passed target
            checks are kept in it as well.
        root: Repository root: the git state and the robot model are read from it.
        configs_dir: Directory that the robot and collision paths of the
            training config are relative to; defaults to ``root / "configs"``.

    Returns:
        The finished run.

    Raises:
        ConfigError, DatasetError, RobotModelError: As ``ValueError``s, if a
            config, the dataset or the robot model is unusable; no folder is
            made then.
        DeviceError: If the device of the config is not available.
        RunError: If the name is invalid or the folder exists.
        TrainingError: If the training fails; the folder stays without
            ``metrics.json``, an unfinished run.
        OSError: If a file cannot be read or written.
    """
    torch.use_deterministic_algorithms(True)
    configs_dir = root / "configs" if configs_dir is None else configs_dir
    robot = load_config(configs_dir / training.robot, RobotConfig)
    collision = load_config(configs_dir / training.collision, CollisionConfig)
    device = select_device(training.device)
    started = time.perf_counter()
    data = load_training_data(
        training.data,
        data_dir,
        robot,
        collision,
        root,
        device,
        cache_dir=data_dir / TARGET_CHECKS_DIR,
    )
    loading_time = time.perf_counter() - started
    paths = {
        split_name: {
            "paths": len(split.paths.targets),
            "scenes": len(np.unique(split.paths.scene_seeds)),
            # The planner seeds that the paths come from, after data.planner_seeds.
            "planner_seeds": sorted(int(seed) for seed in np.unique(split.paths.planner_seeds)),
        }
        for split_name, split in (("train", data.train), ("validation", data.validation))
    }
    config = {
        "script": TRAINING_SCRIPT,
        "training": to_data(training),
        "robot": to_data(robot),
        "collision": to_data(collision),
        "dataset": {"name": training.data.dataset, "content_hash": data.dataset_version},
        "paths": paths,
        "torch_threads": torch.get_num_threads(),
    }
    # Before the run folder is made: the inputs of all stored validation paths are
    # read here, and a dataset that fails leaves no run behind.
    # The validation scenes of the passes: all of them, or the ones the config sets
    # apart for the selection, with the rest held out from it.
    selection_expert = data.validation_expert
    if training.validation.scenes is not None:
        selection_expert, _ = selection_and_held_out(
            data.validation_expert, training.validation.scenes
        )
    config["paths"]["validation_passes"] = {
        "scenes": len(np.unique(selection_expert.scene_seeds)),
        "held_out": training.validation.scenes is not None,
    }
    validator = Validator(
        selection_expert,
        robot,
        collision,
        root,
        training.validation.samples,
        training.seed,
    )
    code = git_state(root)
    run_dir = create_run(runs_dir, name, datetime.datetime.now(), config, root)
    with (run_dir / DATASET_VERSION_FILE).open("x", encoding="utf-8") as file:
        file.write(f"{data.dataset_version}\n{training.data.dataset}\n")
    checks = {
        split_name: {"key": check.key, "reused": check.reused}
        for split_name, check in data.target_checks.items()
    }
    logger.info("data: %s, loaded and checked in %.1f s", paths, loading_time)
    logger.info("target checks: %s", checks)

    model = build_model(training, data.normalization, device)
    validation_times: list[float] = []

    def validate(candidate: PathModel) -> ValidationReport:
        started = time.perf_counter()
        report = validator(candidate)
        validation_times.append(time.perf_counter() - started)
        return report

    def log_epoch(record: EpochRecord) -> None:
        rates = ""
        if record.validation is not None:
            rates = (
                f", any-of-{training.validation.samples} success "
                f"{record.validation['any_of_n_success']:.3f}, per-sample success "
                f"{record.validation['per_sample_success']:.3f}, class coverage "
                f"{record.validation['class_coverage']:.3f}"
            )
        latent = ""
        if training.cvae is not None:
            latent = (
                f" (reconstruction {record.train_reconstruction:.5f} / "
                f"{record.validation_reconstruction:.5f}, KL {record.train_kl:.3f} / "
                f"{record.validation_kl:.3f} nats, weight {record.kl_weight:.4f})"
            )
        logger.info(
            "epoch %d: train loss %.5f, validation loss %.5f%s%s",
            record.epoch,
            record.train_loss,
            record.validation_loss,
            latent,
            rates,
        )

    started = time.perf_counter()
    # A TrainingError leaves the folder without metrics.json: an unfinished run.
    result = train(
        model,
        data,
        training.optimization,
        training.validation,
        validate,
        training.seed,
        log_epoch,
        cvae=training.cvae,
    )
    training_time = time.perf_counter() - started
    origin = {
        "training_config": to_data(training),
        "dataset_name": training.data.dataset,
        "dataset_version": data.dataset_version,
        "git_commit": code.commit,
        "work_tree_modified": code.modified,
    }
    save_checkpoint(
        run_dir / CHECKPOINTS["selected"][0],
        model,
        epoch=result.selected_epoch,
        validation=result.selected_report.rates(),
        **origin,
    )
    # The model after the last epoch, whatever was selected.
    model.load_state_dict(result.last_state)
    save_checkpoint(
        run_dir / CHECKPOINTS["last"][0],
        model,
        epoch=len(result.history),
        validation=result.last_report.rates(),
        **origin,
    )
    metrics = summarize_training(
        result,
        parameters=sum(values.numel() for values in model.parameters()),
        loading_time=loading_time,
        training_time=training_time,
        validation_times=validation_times,
    )
    # Whether the targets were checked in this run or a record of the same check was found.
    metrics["target_checks"] = checks
    tool_frame = data.normalization.tool_frame
    if tool_frame is not None:
        # Where the frames of the tool_frame encoding took their x axis from, scene by scene.
        metrics["tool_frame_sources"] = {
            split_name: summarize_frame_sources(
                tool_frame, split.paths.inputs, split.paths.scene_seeds
            )
            for split_name, split in (("train", data.train), ("validation", data.validation))
        }
    write_json(run_dir / METRICS_FILE, metrics)
    selected = metrics["selected"]
    logger.info(
        "selected epoch %d of %d: %s",
        selected["epoch"],
        metrics["epochs"],
        {key: value for key, value in selected["validation"].items() if key != "classes"},
    )
    logger.info("classes: %s", selected["validation"]["classes"])
    logger.info("validation passes: %s", metrics["validation_passes"])
    logger.info("wrote %s", run_dir)
    return TrainingRun(run_dir, metrics)
