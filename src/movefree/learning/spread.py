"""What the mean of two expert paths is worth: valid or not, within a class and across classes.

A regression on paths learns the mean of the paths that it is shown for
similar inputs. Across homotopy classes that mean passes through the box, which
is the problem of the MSE baseline. Within one class it is what a model that
tells the classes apart still has to average, the decoder of a CVAE among
them: the paths that the expert found on one side of the box differ too.

For every scene of a split and every pair of its stored paths, the two targets
of K waypoints are averaged waypoint by waypoint and the mean path is judged
by ``movefree.bench.evaluation.path_is_valid``, the judge of the benchmark, in
the scene rebuilt from its encoding, as the paths of a model are
(``movefree.learning.metrics``). A pair is *within a class* if both paths have
the same homotopy labels, and *across classes* otherwise.

Units: angles in radians, lengths in meters.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from movefree.bench.evaluation import path_is_valid
from movefree.config import CollisionConfig, RobotConfig
from movefree.learning.analysis import (
    AnalysisError,
    PathDiagnosis,
    diagnose_path,
    quartiles,
    summarize_failures,
)
from movefree.learning.data import base_position_of, rebuild_scene
from movefree.learning.dataset import EMPTY_SLOT, PASSAGE_NAMES, DatasetError, DatasetSplit
from movefree.learning.metrics import END_TOLERANCE, class_name, wilson_interval

PAIR_SEPARATOR = "+"
"""Joins the names of two different classes to the name of their pair, in sorted order."""

# A path is an array of waypoints, each an array of joint angles.
_PATH_NDIM = 2
# A pair has two paths.
_PAIR = 2


@dataclass(frozen=True)
class PairOutcome:
    """What the mean of two stored expert paths of one scene is worth.

    Attributes:
        scene_seed: Seed of the scene.
        planner_seeds: Planner seeds of the two paths, in the order of the split:
            the lower one first for a split as it is loaded.
        classes: Homotopy class of each of the two paths.
        valid: Whether the mean path passes the judge of the benchmark.
        diagnosis: Why the mean path fails, measured along its dense samples;
            without a reason for a valid one.
        largest_joint_difference: Largest difference of one joint angle
            between the two paths, over all waypoints and joints [rad].
        largest_waypoint_distance: Largest joint-space distance between two
            waypoints of the same number, over the waypoints [rad].
    """

    scene_seed: int
    planner_seeds: tuple[int, int]
    classes: tuple[str, str]
    valid: bool
    diagnosis: PathDiagnosis
    largest_joint_difference: float
    largest_waypoint_distance: float

    @property
    def same_class(self) -> bool:
        """Whether the two paths have the same homotopy class."""
        return self.classes[0] == self.classes[1]

    @property
    def group(self) -> str:
        """The class of a pair within a class, or the two classes of another, sorted and joined."""
        if self.same_class:
            return self.classes[0]
        return PAIR_SEPARATOR.join(sorted(self.classes))


def path_distances(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """How far two paths of the same number of waypoints are apart.

    Args:
        first: Waypoints of shape ``(K, dof)`` [rad].
        second: Waypoints of the same shape [rad].

    Returns:
        The largest difference of one joint angle over all waypoints and
        joints, and the largest joint-space distance between two waypoints of
        the same number [rad]. The first is never larger than the second.

    Raises:
        ValueError: If the paths do not have the same shape ``(K, dof)``.
    """
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.ndim != _PATH_NDIM or first.shape != second.shape:
        raise ValueError(
            f"two paths of one shape (K, dof) are needed, got {first.shape} and {second.shape}"
        )
    difference = first - second
    return float(np.abs(difference).max()), float(np.linalg.norm(difference, axis=1).max())


def average_pairs(
    split: DatasetSplit, robot: RobotConfig, collision: CollisionConfig, root: Path
) -> list[PairOutcome]:
    """Averages every pair of stored paths of every scene of a split and judges the mean path.

    Args:
        split: Every stored path of a split as a target of K waypoints
            (``load_split`` with the selection ``all``). The targets are
            taken to be valid themselves: each starts and ends at the start
            and goal of its input and passes the check of the evaluation
            (``movefree.learning.check_targets``), so that a mean that fails
            is lost by averaging.
        robot: Robot config.
        collision: Parameters of the collision checker of the evaluation.
        root: Directory that ``robot.mjcf_path`` is relative to.

    Returns:
        The outcome of every pair, ordered by scene seed and by the planner
        seeds of the pair. A scene with one path has no pair.

    Raises:
        DatasetError: If two paths of one scene have different inputs.
        AnalysisError: If the judge refuses a mean path for which no reason
            is found, or accepts one that has a reason to fail.
    """
    base_position = base_position_of(robot, root)
    dof = len(robot.joints)
    outcomes = []
    for scene_seed in np.unique(split.scene_seeds):
        rows = np.flatnonzero(split.scene_seeds == scene_seed)
        encoding = split.inputs[rows[0]]
        if not all(np.array_equal(split.inputs[row], encoding) for row in rows):
            raise DatasetError(f"the paths of scene seed {int(scene_seed)} do not have one input")
        q_start, q_goal = encoding[:dof], encoding[dof : 2 * dof]
        if len(rows) < _PAIR:
            continue
        scene = rebuild_scene(encoding, base_position, robot, collision, root)
        for first, second in itertools.combinations(rows, _PAIR):
            # The ends of both paths are the same numbers, so their mean is those numbers.
            mean = (split.targets[first] + split.targets[second]) / 2.0
            valid = path_is_valid(mean, q_start, q_goal, scene.checker, END_TOLERANCE)
            diagnosis = diagnose_path(mean, scene)
            seeds = (int(split.planner_seeds[first]), int(split.planner_seeds[second]))
            if valid == bool(diagnosis.reasons):
                raise AnalysisError(
                    f"scene seed {int(scene_seed)}, planner seeds {seeds}: the judge calls the "
                    f"mean path {'valid' if valid else 'not valid'}, the reasons found for a "
                    f"failure are {list(diagnosis.reasons)}"
                )
            joint_difference, waypoint_distance = path_distances(
                split.targets[first], split.targets[second]
            )
            outcomes.append(
                PairOutcome(
                    scene_seed=int(scene_seed),
                    planner_seeds=seeds,
                    classes=(
                        _class_of(split.passages[first]),
                        _class_of(split.passages[second]),
                    ),
                    valid=valid,
                    diagnosis=diagnosis,
                    largest_joint_difference=joint_difference,
                    largest_waypoint_distance=waypoint_distance,
                )
            )
    return outcomes


def summarize_pairs(
    outcomes: Sequence[PairOutcome],
    confidence_level: float,
    clearance_edges: Sequence[float],
    safety_margin: float,
) -> dict[str, Any]:
    """Condenses the outcomes of the pairs of a split: within a class against across classes.

    Args:
        outcomes: The outcome of every pair (``average_pairs``).
        confidence_level: Level of the Wilson intervals.
        clearance_edges: Edges of the bins of the smallest distance to the
            obstacle of the mean paths that fail at it [m]
            (``summarize_failures``).
        safety_margin: Safety margin of the checker [m].

    Returns:
        JSON-serializable statistics. ``within_class`` and ``across_classes``
        each hold ``all``, the pairs of that kind, and ``by_class``, the same
        for the pairs of every class, or of every two classes, named
        ``left`` or ``left+right``. A group of pairs is described by:
        ``pairs`` and ``scenes``, their number and the number of scenes they
        come from; ``valid``, the pairs whose mean path is valid, of all
        pairs. The pairs of one scene share its paths, and a scene with many
        paths of a class has many pairs, so the Wilson interval of this share
        is that for ``effective_scenes`` cases, rounded down: the number of
        scenes of equal weight that would carry the same information, the
        squared sum of the pairs per scene over the sum of their squares;
        ``valid_share_per_scene``, the mean over the scenes of the share of
        valid pairs of a scene, in which every scene counts once, with the
        Wilson interval for the number of scenes;
        ``failures``, the reasons of the mean paths that fail
        (``summarize_failures``); and the minimum, quartiles and maximum of
        the two distances between the paths of a pair [rad], for all pairs of
        the group and apart for those with a valid and with a failed mean.
        Statistics of no pair are ``None``.
    """

    def group(pairs: Sequence[PairOutcome]) -> dict[str, Any]:
        by_scene: dict[int, list[bool]] = {}
        for pair in pairs:
            by_scene.setdefault(pair.scene_seed, []).append(pair.valid)
        count = sum(pair.valid for pair in pairs)
        rate = count / len(pairs) if pairs else None
        sizes = np.array([len(verdicts) for verdicts in by_scene.values()], dtype=float)
        # Scenes with many pairs weigh more in the share over the pairs: as many scenes of
        # equal weight would carry the same information.
        effective = float(sizes.sum() ** 2 / (sizes**2).sum()) if pairs else None
        valid: dict[str, Any] = {
            "count": count,
            "total": len(pairs),
            "rate": rate,
            "scenes": len(by_scene),
            "effective_scenes": effective,
            "interval": list(wilson_interval(rate, max(1, int(effective)), confidence_level))
            if pairs
            else None,
        }
        per_scene: dict[str, Any] = {"rate": None, "scenes": len(by_scene), "interval": None}
        if pairs:
            share = float(np.mean([np.mean(verdicts) for verdicts in by_scene.values()]))
            per_scene["rate"] = share
            per_scene["interval"] = list(wilson_interval(share, len(by_scene), confidence_level))
        return {
            "pairs": len(pairs),
            "scenes": len(by_scene),
            "valid": valid,
            "valid_share_per_scene": per_scene,
            "failures": summarize_failures(
                [pair.diagnosis for pair in pairs], clearance_edges, safety_margin
            ),
            **{
                f"{name}_rad": {
                    "all": quartiles(np.array([getattr(pair, name) for pair in pairs])),
                    "valid_mean": quartiles(
                        np.array([getattr(pair, name) for pair in pairs if pair.valid])
                    ),
                    "failed_mean": quartiles(
                        np.array([getattr(pair, name) for pair in pairs if not pair.valid])
                    ),
                }
                for name in ("largest_joint_difference", "largest_waypoint_distance")
            },
        }

    summary = {}
    for name, same in (("within_class", True), ("across_classes", False)):
        of_kind = [pair for pair in outcomes if pair.same_class == same]
        summary[name] = {
            "all": group(of_kind),
            "by_class": {
                key: group([pair for pair in of_kind if pair.group == key])
                for key in sorted({pair.group for pair in of_kind})
            },
        }
    return summary


def _class_of(passages: np.ndarray) -> str:
    """Name of the homotopy class of a stored path, from its label codes."""
    return class_name(PASSAGE_NAMES[code] for code in passages if code != EMPTY_SLOT)
