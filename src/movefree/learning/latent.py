"""Whether a CVAE uses its latent variable: the check for posterior collapse.

A CVAE can learn to ignore its latent variable z: the encoder gives the prior
for every path, the KL term of the loss is zero, and the decoder is a
regression on the scene alone, the MSE baseline again. Three things show
whether that happened:

* **the KL divergence by latent dimension**, from the posterior of every
  stored path to the prior: a dimension near zero carries nothing;
* **the spread of the samples of one scene**: how far the paths that the
  model returns for a scene are apart, measured as the paths of the expert
  are (``movefree.learning.spread.path_distances``), and as a ratio to the
  spread of the expert in the same scene. A model that ignores z entirely
  returns bit for bit the same path every time, which is counted; one that
  nearly ignores it shows in distances and ratios near zero;
* **the homotopy classes of the samples of a scene**: how many different
  classes they have, among all labelled samples and among the successful
  ones, next to how many the expert found there. The class coverage itself
  is one of the rates of a validation pass (``movefree.learning.metrics``).

Units: angles in radians, divergences in nats.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from movefree.learning.analysis import quartiles
from movefree.learning.dataset import DatasetSplit
from movefree.learning.metrics import NOT_LABELLED, PathSampler, ValidationReport, Validator
from movefree.learning.models import CvaeModel
from movefree.learning.spread import path_distances

_DISTANCES = ("largest_joint_difference", "largest_waypoint_distance")
# A distance is measured between the two paths of a pair.
_PAIR = 2


class PosteriorMeans:
    """The expert paths of a scene as the decoder gives them back from the mean of their posterior.

    A stand-in for a model in a validation pass (``PathSampler``): for a
    scene it returns, instead of samples from the prior, the reconstruction
    of each of the given expert paths of that scene
    (``CvaeModel.reconstruct``). The success rate of these paths is what the
    decoder reaches when it is told which path is meant; the gap to the
    success rate of the samples from the prior is what the prior costs.
    """

    def __init__(self, model: CvaeModel, paths: DatasetSplit) -> None:
        """Takes the model and the expert paths that are reconstructed.

        Args:
            model: The CVAE.
            paths: Expert paths with their raw scene encodings and their
                targets of the K waypoints of the model, for example the
                paths that the model was trained on.
        """
        self._model = model
        self._paths = paths

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        """Returns the reconstructions of the expert paths of one scene.

        Args:
            x: Raw scene encoding, shape ``(encoding size,)``.
            n: Largest number of paths that are wanted; of more expert paths
                the first ``n`` are taken, in the order of the split.
            seed: Not used: nothing is drawn.

        Returns:
            Paths of shape ``(m, K, dof)`` [rad] with ``m <= n``, one per
            expert path of the scene; ``m`` is 0 for a scene without one.
        """
        del seed
        rows = np.flatnonzero((self._paths.inputs == np.asarray(x)).all(axis=1))[:n]
        return self._model.reconstruct(x, self._paths.targets[rows])


def summarize_kl(model: CvaeModel, paths: DatasetSplit) -> dict[str, Any]:
    """The KL divergence from the posterior of some expert paths to the prior, by dimension.

    Args:
        model: The CVAE.
        paths: Expert paths with their raw scene encodings and their targets
            of the K waypoints of the model.

    Returns:
        JSON-serializable statistics: ``paths``, their number;
        ``per_dimension_nats``, for every latent dimension the mean of the
        divergence over the paths; ``total_nats``, their sum, which is the KL
        term of the loss on these paths; and ``largest_share``, the share of
        the total that the dimension with the largest mean carries, ``None``
        if the total is zero.
    """
    normalization = model.normalization
    device = next(model.parameters()).device
    inputs = torch.as_tensor(normalization.normalize_inputs(paths.inputs), dtype=torch.float32)
    targets = torch.as_tensor(
        normalization.normalize_targets(paths.inputs, paths.targets), dtype=torch.float32
    )
    was_training = model.training
    model.eval()
    with torch.no_grad():
        divergence = model.kl_per_dimension(inputs.to(device), targets.to(device))
    model.train(was_training)
    per_dimension = divergence.mean(dim=0).cpu().numpy().astype(float)
    total = float(per_dimension.sum())
    return {
        "paths": len(paths.targets),
        "per_dimension_nats": per_dimension.tolist(),
        "total_nats": total,
        "largest_share": float(per_dimension.max() / total) if total > 0.0 else None,
    }


def summarize_sample_spread(
    validator: Validator,
    model: PathSampler,
    report: ValidationReport,
    expert_paths: DatasetSplit,
) -> dict[str, Any]:
    """How far the samples of a model for one scene are apart, next to the paths of the expert.

    Args:
        validator: The validator of the pass.
        model: The model of the pass; it is asked for the same samples again.
        report: The pass, for the classes of the samples.
        expert_paths: Every stored path of the expert on the scenes of the
            pass, as targets of the K waypoints of the model.

    Returns:
        JSON-serializable statistics. Over the scenes with at least two
        samples, all of finite values: ``scenes``, their number;
        ``scenes_left_out``, the number of the other scenes;
        ``scenes_with_one_path``, the number of scenes whose samples are bit
        for bit the same path; for each of the two distances between two
        paths (the largest difference of one joint angle, and the largest
        joint-space distance between two waypoints of the same number) the
        minimum, quartiles and maximum over the scenes of the mean distance
        between two samples of a scene [rad], the same for the stored paths
        of the expert in the scenes that have two or more, and of the ratio
        of the two in the scenes whose expert paths are not all the same.
        Over all scenes: ``sample_classes_per_scene``, the number of scenes
        by the number of different homotopy classes among the labelled
        samples of a scene, whether they succeed or not;
        ``successful_sample_classes_per_scene``, the same among the samples
        that succeed, which is what compares with
        ``expert_classes_per_scene``, the classes of the valid paths of the
        expert; and the mean of each. Statistics of no scene are ``None``.
    """
    of_samples: dict[str, list[float]] = {name: [] for name in _DISTANCES}
    of_expert: dict[str, list[float]] = {name: [] for name in _DISTANCES}
    ratios: dict[str, list[float]] = {name: [] for name in _DISTANCES}
    one_path = 0
    scenes = 0
    left_out = 0
    sample_classes: Counter[int] = Counter()
    successful_classes: Counter[int] = Counter()
    expert_classes: Counter[int] = Counter()
    for (scene_seed, _, paths), outcome in zip(
        validator.sampled_paths(model), report.scenes, strict=True
    ):
        labelled = [
            (name, success)
            for name, success in zip(outcome.sample_classes, outcome.sample_success, strict=True)
            if name != NOT_LABELLED
        ]
        sample_classes[len({name for name, _ in labelled})] += 1
        successful_classes[len({name for name, success in labelled if success})] += 1
        expert_classes[len(outcome.expert_classes)] += 1
        if len(paths) < _PAIR or not np.all(np.isfinite(paths)):
            left_out += 1
            continue
        scenes += 1
        between_samples = _mean_distances(paths)
        one_path += between_samples[1] == 0.0
        stored = expert_paths.targets[expert_paths.scene_seeds == scene_seed]
        between_expert = _mean_distances(stored) if len(stored) >= _PAIR else None
        for index, name in enumerate(_DISTANCES):
            of_samples[name].append(between_samples[index])
            if between_expert is not None:
                of_expert[name].append(between_expert[index])
                # Expert paths that are all the same have no spread to compare with.
                if between_expert[index] > 0.0:
                    ratios[name].append(between_samples[index] / between_expert[index])
    total = sum(sample_classes.values())
    return {
        "scenes": scenes,
        "scenes_left_out": left_out,
        "scenes_with_one_path": int(one_path),
        **{
            f"mean_{name}_rad": {
                "samples": quartiles(np.array(of_samples[name])),
                "expert": quartiles(np.array(of_expert[name])),
                "ratio_of_samples_to_expert": quartiles(np.array(ratios[name])),
            }
            for name in _DISTANCES
        },
        "sample_classes_per_scene": _sorted(sample_classes),
        "successful_sample_classes_per_scene": _sorted(successful_classes),
        "expert_classes_per_scene": _sorted(expert_classes),
        "mean_sample_classes": _mean(sample_classes, total),
        "mean_successful_sample_classes": _mean(successful_classes, total),
        "mean_expert_classes": _mean(expert_classes, total),
    }


def _mean_distances(paths: np.ndarray) -> tuple[float, float]:
    """The two distances between two paths, averaged over all pairs of some paths."""
    pairs = [path_distances(a, b) for a, b in itertools.combinations(paths, _PAIR)]
    return float(np.mean([pair[0] for pair in pairs])), float(np.mean([pair[1] for pair in pairs]))


def _sorted(counts: Mapping[int, int]) -> dict[str, int]:
    """Counts by a number, as plain data with the numbers in ascending order."""
    return {str(number): counts[number] for number in sorted(counts)}


def _mean(counts: Mapping[int, int], total: int) -> float | None:
    """The mean of the numbers that were counted; ``None`` without any."""
    if total == 0:
        return None
    return sum(number * count for number, count in counts.items()) / total
