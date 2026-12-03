"""The settings of a tuning run and the table of their results.

A tuning run (``scripts/tune.py``) trains one model per setting and seed and
analyzes each. The settings are a base training config with some values
changed (``expand_settings``); the result of a model is read from the metrics
of its training run and of its analysis run and condensed to one row of
numbers (``summarize_model``), and the rows of the seeds of a setting are
condensed to their mean and range (``aggregate``).
"""

from __future__ import annotations

import copy
import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from movefree.config import ConfigError, TrainingConfig, TuningConfig, from_dict
from movefree.config.tuning import Value

BASE_LABEL = "base"
"""Label of the one setting of a tuning run without a grid."""

SEED_KEY = "seed"

_NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
# What a number in a label is written with instead of a point and a minus sign.
_POINT = "p"
_MINUS = "m"


@dataclass(frozen=True)
class Setting:
    """One model of a tuning run: a training config with the values of one setting and a seed.

    Attributes:
        label: Name of the setting: for every axis of the grid the last part
            of its key with its value, joined by underscores, for example
            ``beta0p1_latent_size2``; ``base`` without a grid.
        values: The values that this setting varies, of the grid or of the
            settings that the config names one by one, by their keys.
        seed: The training seed.
        training: The training config of the model.
    """

    label: str
    values: Mapping[str, Value]
    seed: int
    training: TrainingConfig

    @property
    def name(self) -> str:
        """Name of the model within the tuning run: its label and its seed."""
        return f"{self.label}_s{self.seed}"


def expand_settings(base: Mapping[str, Any], config: TuningConfig, source: str) -> list[Setting]:
    """Lists the models of a tuning run.

    Args:
        base: The base training config as plain data, as its YAML file gives it.
        config: The tuning config.
        source: Name of the base config, for error messages.

    Returns:
        One setting per combination of the values of the grid, or per
        setting that the config names one by one, and per seed: the settings
        in the order of the grid (the last axis varies fastest) or of the
        list, and the seeds of a setting together.

    Raises:
        ConfigError: If a key does not exist in the base config, a setting is
            not a valid training config, or two settings have the same label.
    """
    start = copy.deepcopy(dict(base))
    for fixed in config.fixed:
        _set(start, fixed.key, fixed.value, source)
    settings = []
    axes = [[(axis.key, value) for value in axis.values] for axis in config.grid]
    combinations = list(itertools.product(*axes))
    if config.settings:
        combinations = [
            tuple((value.key, value.value) for value in setting) for setting in config.settings
        ]
    for combination in combinations:
        label = "_".join(_part(key, value) for key, value in combination) or BASE_LABEL
        if not _NAME.fullmatch(label):
            raise ConfigError(
                f"{source}: the setting {dict(combination)} has no name of lowercase letters, "
                f"digits and underscores: {label!r}"
            )
        for seed in config.seeds:
            data = copy.deepcopy(start)
            for key, value in combination:
                _set(data, key, value, source)
            data[SEED_KEY] = seed
            training = from_dict(TrainingConfig, data, source=f"{source}, setting {label}")
            settings.append(Setting(label, dict(combination), seed, training))
    labels = [setting.label for setting in settings if setting.seed == config.seeds[0]]
    if len(set(labels)) != len(labels):
        raise ConfigError(f"{source}: two settings have the same label among {labels}")
    return settings


def summarize_model(
    training_metrics: Mapping[str, Any], analysis_metrics: Mapping[str, Any]
) -> dict[str, Any]:
    """Condenses the result of one trained model to a row of numbers.

    Args:
        training_metrics: The ``metrics.json`` of its training run.
        analysis_metrics: The ``metrics.json`` of the analysis of its
            selected model (``scripts/analyze_model.py``).

    Returns:
        JSON-serializable values by name; a rate comes with its Wilson
        interval under the same name with ``_interval``. For every model:
        the selected epoch; the any-of-N and the per-sample success rate on
        the validation scenes that the model was selected on
        (``selection_...``), which are all validation scenes if none are
        held out; the number of validation scenes that the other rates
        are measured on and whether they are scenes that the selection of
        the model did not see (``validation_held_out``), and the number of
        training scenes that are rated; the any-of-N and the per-sample
        success rate when the model is shown the box of another scene and
        judged against the true one (``box_swap_...``), with the median
        distance by which a sample then moves [rad]; on the validation and
        on the training scenes the
        any-of-N and the per-sample success rate; the class coverage and, by
        class, the number of scenes where the expert found the class
        (``expert_scenes_<class>``) and in how many of them a successful
        sample of it exists (``covered_<class>``); the median ratio of the
        deviation from the straight motion to that of the expert, ``None``
        if no sample is finite; the share of all samples with a link through
        the box; and the mean time of a validation pass in training [s]. For
        a model with a latent variable also: the KL divergence from the
        posterior to the prior on the training and on the validation paths
        in total, and on the training paths by dimension [nats]; the spread
        of the samples of a scene (the median over the scenes of the mean
        largest joint difference between two samples [rad]) and its median
        ratio to that of the expert; the number of scenes whose samples are
        one path; the mean number of classes among the samples of a scene,
        among its successful samples and among the paths of the expert; for
        the decoder at the mean of the posterior of the expert paths, on the
        training and on the validation scenes, the mean over the scenes of
        the share of valid reconstructions of a scene
        (``..._share_per_scene``, which compares with the per-sample success
        rate, a mean over the scenes too), the share of all reconstructions
        (``..._share_of_paths``), the share of scenes with a valid one
        (``..._any``) and the mean number of reconstructions per scene; and
        for every number N of candidates of the sweep the any-of-N success
        rate and the times of the check (``any_of_<N>``, ...).
    """
    on_validation = analysis_metrics["validation_scenes"]
    on_training = analysis_metrics["training_scenes"]
    failures = on_validation["failures"]
    ratio = on_validation["deviation_from_the_straight_motion"]["all"][
        "ratio_to_the_mean_of_the_expert"
    ]
    exchange = on_validation["obstacle_of_another_scene"]
    row: dict[str, Any] = {
        "selected_epoch": training_metrics["selected"]["epoch"],
        "validation_scenes": on_validation["scenes"],
        "validation_held_out": on_validation["held_out"],
        "training_scenes_rated": on_training["scenes"],
    }
    # The scenes that the model was selected on. With held-out scenes, settings are compared
    # on these: a choice made on the held-out scenes would make them part of the selection.
    on_selection = analysis_metrics.get("selection_scenes", on_validation)
    for short, rate in (("any_of_n", "any_of_n_success"), ("per_sample", "per_sample_success")):
        row[f"selection_{short}"] = on_selection[rate]["rate"]
        row[f"selection_{short}_interval"] = on_selection[rate]["interval"]
    for name, rates in (("validation", on_validation), ("training", on_training)):
        for short, rate in (("any_of_n", "any_of_n_success"), ("per_sample", "per_sample_success")):
            row[f"{name}_{short}"] = rates[rate]["rate"]
            row[f"{name}_{short}_interval"] = rates[rate]["interval"]
    row["class_coverage"] = on_validation["class_coverage"]["rate"]
    # The classes that the expert found somewhere; a class that only samples have, or no
    # label at all, has no scene to cover.
    for name, entry in on_validation["classes"].items():
        if entry["coverage"]["total"] > 0:
            row[f"covered_{name}"] = entry["coverage"]["count"]
            row[f"expert_scenes_{name}"] = entry["coverage"]["total"]
    row |= {
        "deviation_ratio_to_the_expert": _median(ratio),
        "share_of_samples_with_a_link_through_the_box": failures["obstacle"][
            "link_through_obstacle"
        ]
        / failures["paths"],
        "validation_pass_time_s": training_metrics["validation_passes"]["mean_time_s"],
        # The model shown the box of another scene, judged against the true box.
        "box_swap_any_of_n": exchange["other_obstacle"]["any_of_n_success"]["rate"],
        "box_swap_any_of_n_interval": exchange["other_obstacle"]["any_of_n_success"]["interval"],
        "box_swap_per_sample": exchange["other_obstacle"]["per_sample_success"]["rate"],
        "box_swap_per_sample_interval": exchange["other_obstacle"]["per_sample_success"][
            "interval"
        ],
        "box_swap_shift_rad": _median(exchange["largest_waypoint_shift_rad"]),
    }
    latent = analysis_metrics.get("latent")
    if latent is None:
        return row
    divergence = latent["kl_from_the_posterior_to_the_prior"]
    spread = latent["samples_of_a_scene"]
    distances = spread["mean_largest_joint_difference_rad"]
    row |= {
        "kl_training_nats": divergence["training_paths"]["total_nats"],
        "kl_validation_nats": divergence["validation_paths"]["total_nats"],
        "sample_spread_rad": _median(distances["samples"]),
        "sample_spread_ratio_to_the_expert": _median(distances["ratio_of_samples_to_expert"]),
        "scenes_with_one_path": spread["scenes_with_one_path"],
        "mean_sample_classes": spread["mean_sample_classes"],
        "mean_successful_sample_classes": spread["mean_successful_sample_classes"],
        "mean_expert_classes": spread["mean_expert_classes"],
    }
    by_dimension = divergence["training_paths"]["per_dimension_nats"]
    for index, value in enumerate(by_dimension, start=1):
        row[f"kl_training_dimension_{index}_nats"] = value
    for name, rates in latent["decoder_at_the_posterior_mean"].items():
        short = f"posterior_mean_{name.removesuffix('_scenes')}"
        row |= {
            f"{short}_share_per_scene": rates["per_sample_success"]["rate"],
            f"{short}_share_per_scene_interval": rates["per_sample_success"]["interval"],
            f"{short}_share_of_paths": rates["paths"]["rate"],
            f"{short}_any": rates["any_of_n_success"]["rate"],
            f"{short}_any_interval": rates["any_of_n_success"]["interval"],
            f"{short}_paths_per_scene": rates["returned_samples"],
        }
    for entry in on_validation["candidates"]:
        count = entry["candidates"]
        row |= {
            f"any_of_{count}": entry["any_of_n_success"]["rate"],
            f"any_of_{count}_interval": entry["any_of_n_success"]["interval"],
            f"check_time_all_{count}_s": entry["check_time_all_s"],
            f"check_time_to_first_success_{count}_s": entry["check_time_to_first_success_s"],
            f"candidates_checked_to_first_success_{count}": entry[
                "candidates_checked_to_first_success"
            ],
        }
    return row


def aggregate(rows: Sequence[tuple[Setting, Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Condenses the rows of the seeds of every setting to their mean and range.

    Args:
        rows: The row of every model (``summarize_model``) with its setting.

    Returns:
        By the label of a setting: ``values``, the values of its grid;
        ``seeds``, the seeds of its models; and for every value of a row that
        is a number in all of them its ``mean``, ``min`` and ``max`` over the
        seeds and the single ``values`` in the order of the seeds.
    """
    table: dict[str, dict[str, Any]] = {}
    for setting, _ in rows:
        table.setdefault(setting.label, {"values": dict(setting.values), "seeds": []})
    for label, entry in table.items():
        of_setting = [(setting, row) for setting, row in rows if setting.label == label]
        entry["seeds"] = [setting.seed for setting, _ in of_setting]
        for name in of_setting[0][1]:
            values = [row.get(name) for _, row in of_setting]
            if all(_is_number(value) for value in values):
                entry[name] = {
                    "mean": float(np.mean(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "values": [float(value) for value in values],
                }
    return table


def _set(data: dict[str, Any], key: str, value: Value, source: str) -> None:
    """Sets a value of nested plain data by its dotted key; the key must exist."""
    target: Any = data
    *parents, last = key.split(".")
    for part in parents:
        if not isinstance(target, dict) or not isinstance(target.get(part), dict):
            raise ConfigError(f"{source}: the base config has no section for the key {key!r}")
        target = target[part]
    if not isinstance(target, dict) or last not in target:
        raise ConfigError(f"{source}: the base config has no value for the key {key!r}")
    target[last] = value


def _part(key: str, value: Value) -> str:
    """The part of a label for one value: the last part of its key and the value."""
    text = str(value).lower().replace(".", _POINT).replace("-", _MINUS)
    return f"{key.rsplit('.', maxsplit=1)[-1]}{text}"


def _median(statistics: Mapping[str, float] | None) -> float | None:
    """The median of some summarized values; ``None`` without any."""
    return None if statistics is None else statistics["median"]


def _is_number(value: object) -> bool:
    """Whether a value is a number that a mean can be taken of."""
    return isinstance(value, int | float) and not isinstance(value, bool)
