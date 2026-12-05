"""Trains and analyzes one model per setting and seed of a tuning config.

A tuning config (``configs/tuning/*.yaml``) names a base training config,
values that every setting changes in it, a grid of values that are varied, and
training seeds. For every combination of the grid and every seed this script

1. writes the training config of the setting into its own run folder
   (``configs/<setting>_s<seed>.yaml``; what the two scripts print goes to
   ``logs/``),
2. trains the model with ``scripts/train.py``, as a stored training run of its
   own, named ``<name>_<setting>_s<seed>``, and
3. analyzes its selected model with ``scripts/analyze_model.py``, as a stored
   analysis run named ``analysis_<name>_<setting>_s<seed>``,

one after the other, so that the runs do not share the processor. Every model
is therefore a training run and an analysis run like any other and can be
looked at by itself. Last, the run folder of this script gets ``metrics.json``
with one row of numbers per model, read from the metrics of its two runs
(``movefree.learning.summarize_model``), and for every setting the mean and
the range of each number over the seeds.

100 validation scenes are few: two settings whose intervals overlap are not
told apart by these numbers. If the training configs hold some validation
scenes out (``validation.scenes``), settings are compared by the rates on the
scenes that the models were selected on (``selection_...`` in a row); the
other numbers of a row come from the held-out scenes, which are only reported
on, so that choosing a setting by them would make them part of the selection.
The stored model of every training is selected by its any-of-N rate on the
validation scenes, with the very samples that the analysis draws again: that
rate, and the sweep over the number of candidates up to N, are the best of the
validation passes of a run from which a model could be selected
(``validation.selection_start``) and optimistic, while the decoder at the mean of
the posterior is not selected on. The gap between the two on the validation
scenes is therefore understated; on the training scenes it is not.

If a training or an analysis fails, this script stops with its error; the runs
that are finished stay, and the folder of this script stays without
``metrics.json``.

``--dataset`` names the dataset folder of all runs in place of the one of the
base training config: a dataset folder carries the minute of its generation,
which a config that is written before the generation cannot hold. The folder
is recorded in the configuration of the tuning run and of every training run.

Usage:
    python scripts/tune.py --config configs/tuning/cvae_beta_latent.yaml --name grid_cvae
    python scripts/tune.py --config configs/tuning/<tuning config>.yaml --name <name> \
        --dataset <folder of a dataset in data/>
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import yaml

from movefree.bench.runs import METRICS_FILE, RunError, create_run, runs_named, write_json
from movefree.config import (
    ModelAnalysisConfig,
    TuningConfig,
    load_config,
    load_yaml,
    to_data,
)
from movefree.learning import Setting, aggregate, expand_settings, summarize_model

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
CONFIGS_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
DATA_DIR = REPO_ROOT / "data"
SETTING_CONFIGS_DIR = "configs"
LOGS_DIR = "logs"
DATA_SECTION = "data"
DATASET_KEY = "dataset"
TRAINING_SCRIPT = "train.py"
ANALYSIS_SCRIPT = "analyze_model.py"
ANALYSIS_PREFIX = "analysis_"
# Lines of the output of a failed script that the error shows.
ERROR_LINES = 20

logger = logging.getLogger("tune")


class TuningError(RuntimeError):
    """Raised when a training or an analysis of a tuning run fails."""


def run_script(
    script: str, arguments: list[str], runs_dir: Path, name: str, log_file: Path
) -> Path:
    """Runs a script that writes a stored run, and finds the folder of that run.

    Args:
        script: Name of the script in ``scripts/``.
        arguments: Its arguments, without the name of the run and the runs
            directory.
        runs_dir: Directory of all runs.
        name: Name of the run that the script is to write.
        log_file: New file that takes everything the script prints.

    Returns:
        The folder of the run: the one folder of the runs directory whose
        name is a time stamp and this name, and that holds ``metrics.json``.

    Raises:
        TuningError: If the script fails, or does not leave exactly one such
            folder that was not there before.
    """
    before = set(runs_named(runs_dir, name))
    command = [
        sys.executable,
        str(SCRIPTS_DIR / script),
        *arguments,
        *("--name", name, "--runs-dir", str(runs_dir)),
    ]
    with log_file.open("x", encoding="utf-8") as log:
        done = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, text=True, check=False, cwd=REPO_ROOT
        )
    if done.returncode != 0:
        printed = log_file.read_text(encoding="utf-8").splitlines()[-ERROR_LINES:]
        tail = "\n".join(printed)
        raise TuningError(f"{script} failed for the run {name!r} (see {log_file}):\n{tail}")
    new = [path for path in runs_named(runs_dir, name) if path not in before]
    if len(new) != 1 or not (new[0] / METRICS_FILE).is_file():
        raise TuningError(
            f"{script} left {len(new)} new finished run folder(s) named {name!r} in {runs_dir}"
        )
    return new[0]


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="tuning config")
    parser.add_argument("--name", required=True, help="name of the run, e.g. grid_cvae")
    parser.add_argument(
        "--dataset",
        help="folder of the dataset in the data directory, in place of that of the base config",
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=RUNS_DIR, help="directory of all runs (default: runs/)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="directory of all datasets (default: data/)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs a tuning config.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on failure.
    """
    args = _parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        tuning = load_config(args.config, TuningConfig)
        base_file = CONFIGS_DIR / tuning.base
        analysis_file = CONFIGS_DIR / tuning.analysis
        # Read here, so that a config that does not load leaves no run behind.
        load_config(analysis_file, ModelAnalysisConfig)
        base = load_yaml(base_file)
        if args.dataset is not None:
            dataset_key = f"{DATA_SECTION}.{DATASET_KEY}"
            varied = [value.key for value in tuning.fixed] + [axis.key for axis in tuning.grid]
            varied += [value.key for setting in tuning.settings for value in setting]
            if dataset_key in varied:
                raise TuningError(
                    f"--dataset and the key {dataset_key} of the tuning config both name the "
                    "dataset; give one of them"
                )
            if not isinstance(base.get(DATA_SECTION), dict):
                raise TuningError(
                    f"{base_file} has no section {DATA_SECTION!r} to name a dataset in"
                )
            # A dataset folder is named by the minute of its generation, which a config
            # that was written before it cannot hold.
            base[DATA_SECTION][DATASET_KEY] = args.dataset
        settings = expand_settings(base, tuning, str(base_file))
        config = {
            "script": Path(__file__).name,
            "tuning": to_data(tuning),
            "dataset": settings[0].training.data.dataset,
            "models": [
                {"name": setting.name, "label": setting.label, "seed": setting.seed}
                | {"values": dict(setting.values)}
                for setting in settings
            ],
        }
        run_dir = create_run(args.runs_dir, args.name, datetime.datetime.now(), config, REPO_ROOT)
    # Config errors are ValueErrors.
    except (OSError, RunError, TuningError, ValueError) as err:
        logger.error("error: %s", err)
        return 1

    (run_dir / SETTING_CONFIGS_DIR).mkdir()
    (run_dir / LOGS_DIR).mkdir()
    directories = ["--data-dir", str(args.data_dir)]
    rows: list[tuple[Setting, dict]] = []
    models = []
    started = time.perf_counter()
    try:
        for index, setting in enumerate(settings, start=1):
            config_file = run_dir / SETTING_CONFIGS_DIR / f"{setting.name}.yaml"
            with config_file.open("x", encoding="utf-8") as file:
                yaml.safe_dump(to_data(setting.training), file, sort_keys=False)
            name = f"{args.name}_{setting.name}"
            logger.info("%d of %d: %s", index, len(settings), name)
            logs = run_dir / LOGS_DIR
            training_run = run_script(
                TRAINING_SCRIPT,
                ["--config", str(config_file), *directories],
                args.runs_dir,
                name,
                logs / f"{setting.name}_{Path(TRAINING_SCRIPT).stem}.log",
            )
            analysis_run = run_script(
                ANALYSIS_SCRIPT,
                ["--run", str(training_run), "--config", str(analysis_file), *directories],
                args.runs_dir,
                f"{ANALYSIS_PREFIX}{name}",
                logs / f"{setting.name}_{Path(ANALYSIS_SCRIPT).stem}.log",
            )
            try:
                row = summarize_model(
                    json.loads((training_run / METRICS_FILE).read_text(encoding="utf-8")),
                    json.loads((analysis_run / METRICS_FILE).read_text(encoding="utf-8")),
                )
            except (KeyError, TypeError) as err:
                raise TuningError(
                    f"the metrics of {training_run.name} and {analysis_run.name} are not those "
                    f"of a training and of its analysis: {type(err).__name__}: {err}"
                ) from err
            rows.append((setting, row))
            models.append(
                {
                    "name": setting.name,
                    "label": setting.label,
                    "seed": setting.seed,
                    "values": dict(setting.values),
                    "training_run": training_run.name,
                    "analysis_run": analysis_run.name,
                    **row,
                }
            )
            logger.info(
                "   any-of-N %.3f, per sample %.3f, KL %s nats",
                row["validation_any_of_n"],
                row["validation_per_sample"],
                row.get("kl_training_nats"),
            )
    except (TuningError, OSError, ValueError) as err:
        # The folder stays without metrics.json: an unfinished run.
        logger.error("error: %s; %s stays unfinished", err, run_dir)
        return 1
    metrics = {
        "models": models,
        "settings": aggregate(rows),
        "time_s": time.perf_counter() - started,
    }
    write_json(run_dir / METRICS_FILE, metrics)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
