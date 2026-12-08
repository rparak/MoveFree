"""Judges the samples of a trained model on the scenes of one split of any dataset.

Reads a finished run of ``scripts/train.py`` with its stored model (the
selected one, or with ``--checkpoint last`` the one after the last epoch) and
one split of a finished dataset, which need not be the dataset the model was
trained on: the development sets of the OOD scenes are datasets of their own
(``configs/datasets/ood_*_development.yaml``). Every scene of the split is
rebuilt from its encoding and the model is asked for N samples, as in a
validation pass of its training (N and the seed of its training config; N may be
set by ``--samples``, as for the coverage of the N = 16 candidates of phase 5); every
sample is judged by the judge of the benchmark (``movefree.learning.Validator``)
with the collision config of the training run, whose safety margin must be the
evaluation margin that the dataset records. The stored paths of the
split are the expert's: they give the homotopy classes of a scene that the
class coverage is measured against, and nothing else. The run reports:

* the rates of the pass, each with a Wilson interval
  (``configs/analysis/model.yaml``): any of N, per sample, class coverage, and
  per homotopy class, as in the analysis of a model;
* the any-of-N rate over all scenes of the split, in which a scene where the
  expert found no path counts as a failure: such a scene cannot be rebuilt
  from a stored encoding, so the model is not asked there, and it is listed;
* why the samples fail, as in the analysis of a model
  (``scripts/analyze_model.py``).

The robot config of the dataset must be that of the model, since the
encodings of its scenes are relative to the base of that robot. The model is
run on the CPU.

Usage:
    python scripts/evaluate_model.py --run runs/<training run>
        --dataset <dataset folder> --split test --name evaluation_cvae_ood_place_<model>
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

from movefree.bench.runs import METRICS_FILE, RunError, create_run, write_json
from movefree.config import ModelAnalysisConfig, load_config, to_data
from movefree.learning import (
    CHECKPOINTS,
    MANIFEST_FILE,
    AnalysisError,
    Validator,
    diagnose_pass,
    load_expert_paths,
    load_trained_run,
    rate_with_interval,
    summarize_failures,
    summarize_rates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
ANALYSIS_CONFIG = CONFIGS_DIR / "analysis" / "model.yaml"
logger = logging.getLogger("evaluate_model")


def split_scene_seeds(manifest: dict[str, Any], split: str) -> np.ndarray:
    """The seeds of all scenes of a split, as its manifest records them.

    Args:
        manifest: The ``manifest.json`` of a finished dataset.
        split: Name of the split.

    Returns:
        The scene seeds of the split, ascending.

    Raises:
        AnalysisError: If the dataset has no such split.
    """
    if split not in manifest["splits"]:
        raise AnalysisError(f"the dataset has no split {split!r}: {sorted(manifest['splits'])}")
    seeds = manifest["splits"][split]["scene_seeds"]
    return np.arange(seeds["first"], seeds["first"] + seeds["count"])


def scenes_of_the_split(scene_seeds: np.ndarray, expert_scene_seeds: np.ndarray) -> dict[str, Any]:
    """The scenes of a split: all of them, those that are judged, those without an expert path.

    Args:
        scene_seeds: The seeds of all scenes of the split.
        expert_scene_seeds: The scene seed of every stored path of the split.

    Returns:
        ``of_the_split``, the number of scenes of the split; ``judged``, the
        number of scenes with an expert path, on which the model is asked; and
        ``without_an_expert_path``, the seeds of the others, ascending.

    Raises:
        AnalysisError: If a stored path belongs to a scene outside the split.
    """
    if np.setdiff1d(expert_scene_seeds, scene_seeds).size:
        raise AnalysisError("the dataset has paths of scenes outside the split")
    without = np.setdiff1d(scene_seeds, expert_scene_seeds)
    return {
        "of_the_split": len(scene_seeds),
        "judged": len(np.unique(expert_scene_seeds)),
        "without_an_expert_path": [int(scene_seed) for scene_seed in without],
    }


def rate_over_all_scenes(
    successful_scenes: int, all_scenes: int, confidence_level: float
) -> dict[str, Any]:
    """The any-of-N rate over every scene of a split; a scene without an expert path fails.

    Args:
        successful_scenes: Scenes with a successful sample.
        all_scenes: Scenes of the split, also those without an expert path.
        confidence_level: Level of the interval.

    Returns:
        The rate of ``movefree.learning.rate_with_interval``.
    """
    return rate_with_interval(successful_scenes, all_scenes, confidence_level)


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="finished run of scripts/train.py")
    parser.add_argument("--dataset", required=True, help="folder name of a dataset under data/")
    parser.add_argument("--split", required=True, help="the split of the dataset, e.g. test")
    parser.add_argument(
        "--name", required=True, help="name of the run, e.g. evaluation_cvae_ood_place"
    )
    parser.add_argument(
        "--checkpoint",
        choices=tuple(CHECKPOINTS),
        default="selected",
        help="which stored model: the selected one (default) or the one after the last epoch",
    )
    parser.add_argument(
        "--samples",
        type=int,
        help="N, the samples asked of the model per scene (default: that of its validation)",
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
    """Judges the model of a training run on the scenes of a dataset split.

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
        checkpoint = trained.checkpoint
        dataset_dir = args.data_dir / args.dataset
        expert = load_expert_paths(dataset_dir, args.split)
        manifest = json.loads((dataset_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        if manifest["config"]["robot"] != to_data(robot):
            raise AnalysisError(
                f"{args.dataset} was generated for another robot config than the model's"
            )
        if collision.safety_margin != manifest["evaluation_safety_margin"]:
            raise AnalysisError(
                f"the model's safety margin {collision.safety_margin} m is not the evaluation "
                f"margin {manifest['evaluation_safety_margin']} m of {args.dataset}"
            )
        scene_seeds = split_scene_seeds(manifest, args.split)
        scenes = scenes_of_the_split(scene_seeds, expert.scene_seeds)
        samples, seed = training.validation.samples, training.seed
        if args.samples is not None:
            if args.samples < 1:
                raise AnalysisError(f"--samples must be at least 1, got {args.samples}")
            samples = args.samples
        validator = Validator(expert, robot, collision, REPO_ROOT, samples, seed)
        config = {
            "script": Path(__file__).name,
            "analysis": to_data(analysis),
            "training_run": args.run.name,
            "training_run_commit": trained.commit,
            **trained.stored,
            "dataset": {
                "name": args.dataset,
                "content_hash": expert.dataset_version,
                "split": args.split,
                "first_scene_seed": int(scene_seeds[0]),
                "scene_count": len(scene_seeds),
            },
            "model": {
                "checkpoint": trained.checkpoint_file,
                "epoch": checkpoint.epoch,
                "trained_on": {
                    "dataset": training.data.dataset,
                    "content_hash": checkpoint.dataset_version,
                },
                "git_commit": checkpoint.git_commit,
                "work_tree_modified": checkpoint.work_tree_modified,
                "torch_version": checkpoint.torch_version,
            },
            "samples": samples,
            "seed": seed,
            "torch_threads": torch.get_num_threads(),
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config, checkpoint, training run, robot model and dataset errors are ValueErrors.
    except (OSError, KeyError, RunError, AnalysisError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    model = checkpoint.model
    try:
        report = validator(model)
        if len(report.scenes) != scenes["judged"]:
            raise AnalysisError(
                f"the model was judged on {len(report.scenes)} scenes, not on the "
                f"{scenes['judged']} with an expert path"
            )
        rates = summarize_rates(report, analysis.confidence_level)
        failures = summarize_failures(
            diagnose_pass(validator, model, report),
            analysis.clearance_edges,
            collision.safety_margin,
        )
    except AnalysisError as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s", err)
        return 1
    metrics = {
        "confidence_level": analysis.confidence_level,
        "samples": samples,
        "scenes": scenes,
        "any_of_n_success_of_all_scenes": rate_over_all_scenes(
            rates["any_of_n_success"]["count"], scenes["of_the_split"], analysis.confidence_level
        ),
        "judged_scenes": rates,
        "failures": failures,
    }
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info(
        "any-of-%d success of all %d scenes: %s; per sample: %s",
        samples,
        len(scene_seeds),
        metrics["any_of_n_success_of_all_scenes"],
        rates["per_sample_success"],
    )
    logger.info("failures: %s", failures)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
