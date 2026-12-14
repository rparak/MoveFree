"""Why the paths of a model fail, and where they succeed.

The verdict on a path is that of the validation (``movefree.learning.metrics``).
This module adds what a report needs to read a success rate: the reasons of
the failures, how far the failed paths go into the obstacle, the success rate
by the number of homotopy classes that the expert found in a scene, and a
Wilson interval for a rate.

Units: lengths in meters.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from movefree.learning.data import RebuiltScene
from movefree.learning.metrics import PathSampler, ValidationReport, Validator, wilson_interval

JOINT_LIMITS = "joint_limits"
OBSTACLE = "obstacle"
FLOOR = "floor"
ROBOT = "robot"
NOT_FINITE = "not_finite"
REASONS = (NOT_FINITE, JOINT_LIMITS, OBSTACLE, FLOOR, ROBOT)
"""Why a path fails: a value that is not finite, a waypoint outside the joint position
limits, or a configuration closer than the safety margin to an obstacle, to the floor or,
for two links, to the robot itself. A path can fail for several reasons."""


_QUARTILES = (25.0, 50.0, 75.0)


class AnalysisError(RuntimeError):
    """Raised when an analysis contradicts the validation that it explains."""


@dataclass(frozen=True)
class PathDiagnosis:
    """Why one path fails, measured along its dense samples.

    Attributes:
        reasons: The reasons of ``REASONS`` for which the path fails, in
            their order; empty for a path that is free.
        obstacle_clearance: Smallest signed distance between the robot and
            the obstacles along the path [m], negative for a penetration and
            capped at the clearance cutoff of the checker; ``None`` for a
            path that is not sampled.
        link_through_obstacle: Whether the axis of a link passes through an
            obstacle somewhere along the path.
        blocked_share: Share of the dense samples of the path that are
            closer to an obstacle than the safety margin; ``None`` for a path
            that is not sampled.

    A path with a value that is not finite or a waypoint outside the joint
    position limits is not sampled densely: it fails in any case, and the
    number of its samples has no bound.
    """

    reasons: tuple[str, ...]
    obstacle_clearance: float | None
    link_through_obstacle: bool
    blocked_share: float | None


def diagnose_path(path: np.ndarray, scene: RebuiltScene) -> PathDiagnosis:
    """Measures why a path fails in a scene, with the collision checker of the scene.

    The path is sampled as the checker samples it for its verdict, and every
    sample is measured by the kind of what it is close to
    (``CollisionChecker.clearances``). A path without a reason is one that the
    checker calls free.

    Args:
        path: Waypoints of shape ``(K, dof)`` [rad].
        scene: The scene with its checker.

    Returns:
        The reasons and the measurements of the path.
    """
    path = np.asarray(path, dtype=float)
    if not np.all(np.isfinite(path)):
        return PathDiagnosis((NOT_FINITE,), None, False, None)
    if not all(scene.robot.within_limits(q) for q in path):
        return PathDiagnosis((JOINT_LIMITS,), None, False, None)
    margin = scene.checker.config.safety_margin
    # Between two waypoints within the limits every sample is within the limits.
    measured = [scene.checker.clearances(q) for q in scene.checker.path_configurations(path)]
    obstacles = np.array([sample.obstacles for sample in measured])
    smallest = {
        OBSTACLE: float(obstacles.min()),
        FLOOR: min(sample.floor for sample in measured),
        ROBOT: min(sample.robot for sample in measured),
    }
    return PathDiagnosis(
        reasons=tuple(reason for reason in REASONS if smallest.get(reason, margin) < margin),
        obstacle_clearance=smallest[OBSTACLE],
        link_through_obstacle=any(sample.link_through_obstacle for sample in measured),
        blocked_share=float(np.mean(obstacles < margin)),
    )


def diagnose_pass(
    validator: Validator, model: PathSampler, report: ValidationReport
) -> list[PathDiagnosis]:
    """Measures why the samples of a validation pass fail, and checks it against the pass.

    Args:
        validator: The validator of the pass.
        model: The model of the pass; it is asked for the same samples again.
        report: The pass, whose verdicts the reasons are checked against.

    Returns:
        The diagnosis of every sample, in the order of the pass.

    Raises:
        AnalysisError: If a path that the validation calls successful has a
            reason to fail, or a failed one has none.
    """
    diagnoses = []
    for (scene_seed, scene, paths), outcome in zip(
        validator.sampled_paths(model), report.scenes, strict=True
    ):
        for path, success in zip(paths, outcome.sample_success, strict=True):
            diagnosis = diagnose_path(path, scene)
            if success == bool(diagnosis.reasons):
                raise AnalysisError(
                    f"scene seed {scene_seed}: the validation calls a path "
                    f"{'successful' if success else 'failed'}, the reasons found for a failure "
                    f"are {list(diagnosis.reasons)}"
                )
            diagnoses.append(diagnosis)
    return diagnoses


def summarize_failures(
    diagnoses: Sequence[PathDiagnosis], clearance_edges: Sequence[float], safety_margin: float
) -> dict[str, Any]:
    """Counts the paths of a model by why they fail and by how far they go into the obstacle.

    Args:
        diagnoses: The diagnosis of every path.
        clearance_edges: Ascending edges of the bins for the smallest signed
            distance to the obstacle of the paths that fail at it [m]; the
            last edge lies below ``safety_margin``.
        safety_margin: Safety margin of the checker [m], the upper end of the
            last bin.

    Returns:
        JSON-serializable counts: ``paths`` and ``failed``; ``by_reason``, the
        number of failed paths with each reason (a path with two reasons
        counts for both); ``by_reasons``, the number of failed paths with each
        combination of reasons, joined by ``+``; and ``obstacle``, for the
        paths that fail at an obstacle: their number; ``link_through_obstacle``,
        the number of them with a link whose axis passes through the
        obstacle, the deepest kind, whose depth is not measured (the checker
        only gives a lower bound for it, the radius of the link);
        ``without_a_link_through``, for the others, whose smallest distance is
        measured, their number, the number that do not touch the obstacle (a
        distance from 0 up to the margin), the minimum, quartiles and maximum
        of that distance and the counts per bin; and the quartiles of the
        share of a path that is closer than the margin, over all paths that
        fail at an obstacle. Statistics of no path are ``None``.

    Raises:
        ValueError: If the edges do not ascend or reach the safety margin.
    """
    edges = [float(edge) for edge in clearance_edges]
    if any(low >= high for low, high in zip(edges[:-1], edges[1:], strict=True)):
        raise ValueError(f"clearance_edges must ascend, got {edges}")
    if not edges or edges[-1] >= safety_margin:
        raise ValueError(
            f"clearance_edges must end below the safety margin of {safety_margin} m, got {edges}"
        )
    failed = [diagnosis for diagnosis in diagnoses if diagnosis.reasons]
    combinations = Counter("+".join(diagnosis.reasons) for diagnosis in failed)
    at_obstacle = [diagnosis for diagnosis in failed if OBSTACLE in diagnosis.reasons]
    # The distance of a path with a link through the obstacle is no measurement but the
    # lower bound of the checker; it is counted apart and kept out of bins and quartiles.
    measured = [diagnosis for diagnosis in at_obstacle if not diagnosis.link_through_obstacle]
    clearances = np.array([diagnosis.obstacle_clearance for diagnosis in measured])
    shares = np.array([diagnosis.blocked_share for diagnosis in at_obstacle])
    bounds = [-np.inf, *edges, safety_margin]
    bins = [
        {
            "from": None if low == -np.inf else low,
            "below": high,
            "paths": int(np.sum((clearances >= low) & (clearances < high))),
        }
        for low, high in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    return {
        "paths": len(diagnoses),
        "failed": len(failed),
        "by_reason": {
            reason: sum(reason in diagnosis.reasons for diagnosis in failed) for reason in REASONS
        },
        "by_reasons": {name: combinations[name] for name in sorted(combinations)},
        "obstacle": {
            "paths": len(at_obstacle),
            "link_through_obstacle": len(at_obstacle) - len(measured),
            "without_a_link_through": {
                "paths": len(measured),
                "not_touching": int(np.sum(clearances >= 0.0)),
                "smallest_distance_m": quartiles(clearances),
                "smallest_distance_bins": bins,
            },
            "share_of_path_closer_than_the_margin": quartiles(shares),
        },
    }


def rate_with_interval(successes: int, total: int, confidence_level: float) -> dict[str, Any]:
    """A share of cases with its Wilson interval, as plain data.

    Args:
        successes: Number of cases that count.
        total: Number of all cases.
        confidence_level: Level of the interval, for example 0.95.

    Returns:
        ``count``, ``total``, ``rate`` and ``interval`` (lower and upper
        end); rate and interval are ``None`` without a case.
    """
    if total == 0:
        return {"count": successes, "total": 0, "rate": None, "interval": None}
    rate = successes / total
    return {
        "count": successes,
        "total": total,
        "rate": rate,
        "interval": list(wilson_interval(rate, total, confidence_level)),
    }


def summarize_rates(report: ValidationReport, confidence_level: float) -> dict[str, Any]:
    """The rates of a validation pass, each with a Wilson interval.

    Args:
        report: The validation pass.
        confidence_level: Level of the intervals.

    Returns:
        JSON-serializable rates. ``any_of_n_success``: the scenes with a
        successful sample, of all scenes. ``per_sample_success`` and
        ``class_coverage``: means of a share per scene, with an interval for
        the number of scenes as the number of cases, which is the cautious
        choice when a scene has several samples or classes. ``classes``: per
        homotopy class, the scenes in which a successful sample of the class
        exists, of the scenes where the expert found it, and the successful
        samples of the class, of all its samples, with an interval for the
        number of scenes that have a sample of the class, for the same
        reason. ``by_expert_classes``: the
        scenes with a successful sample by the number of classes that the
        expert found in the scene, for ``1``, for ``2_or_more`` and for every
        number that occurs.
    """
    scenes = report.scenes
    summary = report.summary()
    by_count: dict[str, list[bool]] = {"1": [], "2_or_more": []}
    for scene in scenes:
        count = len(scene.expert_classes)
        by_count.setdefault(str(count), []).append(scene.solved)
        if count > 1:
            by_count["2_or_more"].append(scene.solved)
    return {
        "scenes": len(scenes),
        "requested_samples": report.requested_samples,
        "returned_samples": summary["returned_samples"],
        "any_of_n_success": rate_with_interval(
            sum(scene.solved for scene in scenes), len(scenes), confidence_level
        ),
        "per_sample_success": _mean_with_interval(
            report.per_sample_success, len(scenes), confidence_level
        ),
        "class_coverage": _mean_with_interval(report.class_coverage, len(scenes), confidence_level),
        "classes": {
            name: {
                "coverage": rate_with_interval(
                    entry["covered_scenes"], entry["expert_scenes"], confidence_level
                ),
                "sample_success": _sample_success(
                    entry["successful_samples"],
                    entry["samples"],
                    sum(name in scene.sample_classes for scene in scenes),
                    confidence_level,
                ),
            }
            for name, entry in summary["classes"].items()
        },
        "by_expert_classes": {
            name: rate_with_interval(sum(solved), len(solved), confidence_level)
            for name, solved in sorted(by_count.items())
        },
        "samples_of_a_class_without_an_expert_path": summary[
            "samples_of_a_class_without_an_expert_path"
        ],
        "length_ratio_same_class": summary["length_ratio_same_class"],
        "length_ratio_shortest": summary["length_ratio_shortest"],
    }


def _sample_success(
    successes: int, samples: int, scenes: int, confidence_level: float
) -> dict[str, Any]:
    """The share of successful samples with the Wilson interval for a number of scenes."""
    if samples == 0:
        return {"count": successes, "total": 0, "scenes": 0, "rate": None, "interval": None}
    rate = successes / samples
    return {
        "count": successes,
        "total": samples,
        "scenes": scenes,
        "rate": rate,
        "interval": list(wilson_interval(rate, scenes, confidence_level)),
    }


def _mean_with_interval(rate: float, cases: int, confidence_level: float) -> dict[str, Any]:
    """A mean of shares per scene with the Wilson interval for the number of scenes."""
    return {
        "rate": rate,
        "scenes": cases,
        "interval": list(wilson_interval(rate, cases, confidence_level)),
    }


def quartiles(values: np.ndarray) -> dict[str, float] | None:
    """Minimum, quartiles and maximum of some values, as plain data.

    Args:
        values: The values, shape ``(n,)``.

    Returns:
        ``min``, ``p25``, ``median``, ``p75`` and ``max``; ``None`` without a value.
    """
    if not len(values):
        return None
    first, median, third = np.percentile(values, _QUARTILES)
    return {
        "min": float(values.min()),
        "p25": float(first),
        "median": float(median),
        "p75": float(third),
        "max": float(values.max()),
    }
