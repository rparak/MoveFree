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

from movefree.learning.data import Normalization, RebuiltScene
from movefree.learning.metrics import PathSampler, ValidationReport, Validator, wilson_interval
from movefree.scenes import SLOT_FLAG, SLOT_GEOMETRY, SLOT_SIZE, SLOT_YAW

JOINT_LIMITS = "joint_limits"
OBSTACLE = "obstacle"
FLOOR = "floor"
ROBOT = "robot"
NOT_FINITE = "not_finite"
REASONS = (NOT_FINITE, JOINT_LIMITS, OBSTACLE, FLOOR, ROBOT)
"""Why a path fails: a value that is not finite, a waypoint outside the joint position
limits, or a configuration closer than the safety margin to an obstacle, to the floor or,
for two links, to the robot itself. A path can fail for several reasons."""

STRAIGHT_MOTION_DEVIATION = 1e-9
"""A path whose largest distance from the straight joint-space motion between its ends is
below this is on the straight motion [rad]: it has no deviation that another one could be
compared with. Rounding leaves up to about 1e-14 rad of a straight path of joint angles; the
paths of an expert that goes around an obstacle are tenths of a radian away."""

_QUARTILES = (25.0, 50.0, 75.0)
# A scene is given the obstacle of another scene: there must be another one.
_MIN_SCENES = 2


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


def straight_line_deviation(path: np.ndarray) -> float:
    """How far a path leaves the straight joint-space motion between its ends.

    Args:
        path: Waypoints of shape ``(K, dof)`` [rad], joined by straight segments.

    Returns:
        The largest distance of a point of the path from the straight segment
        between its first and its last waypoint, in joint space [rad]. The
        distance to a segment is convex along a straight piece, so the largest
        one is at a waypoint. A finite waypoint that is one of the two ends of
        the segment, as the first and the last waypoint are, has the distance
        zero by definition, so a finite path whose waypoints all lie at its
        ends has a deviation of exactly zero on every platform. For a
        waypoint elsewhere on the segment the distance need not be exactly
        zero: rounding can leave up to a few 1e-15 rad at the size of joint
        angles.
    """
    path = np.asarray(path, dtype=float)
    start = path[0]
    direction = path[-1] - start
    squared = float(direction @ direction)
    # Where on the segment a waypoint is nearest, as a fraction from 0 (start) to 1 (goal).
    fractions = np.zeros(len(path)) if squared == 0.0 else (path - start) @ direction / squared
    nearest = start + np.clip(fractions, 0.0, 1.0)[:, None] * direction
    distances = np.linalg.norm(path - nearest, axis=1)
    # A waypoint at an end of the segment is not measured. At the goal the computation
    # above can leave rounding instead of zero: the fraction is the quotient of two dot
    # products of the same numbers, which a BLAS library need not round alike (a fraction
    # one step below 1 is consistent with a failure of this on the Linux runners of CI,
    # where no value was logged), and start + (goal - start) need not be the goal.
    at_an_end = np.all(path == start, axis=1) | np.all(path == path[-1], axis=1)
    # An end that is not finite is no point to be at: its row keeps what was computed.
    distances[at_an_end & np.all(np.isfinite(path), axis=1)] = 0.0
    return float(distances.max())


@dataclass(frozen=True)
class SampleDeviation:
    """How far one path of a model leaves the straight motion, next to the expert in its scene.

    Attributes:
        scene_seed: Seed of the scene.
        success: Whether the validation calls the path successful.
        deviation: Largest distance of the path from the straight joint-space
            motion between its ends [rad] (``straight_line_deviation``).
        expert_mean: Mean of that distance over the stored paths of the
            expert in the scene [rad].
        expert_smallest: Smallest of them [rad].
        expert_largest: Largest of them [rad].
        expert_classes: Number of homotopy classes that the expert found in
            the scene, among all its stored paths.
    """

    scene_seed: int
    success: bool
    deviation: float
    expert_mean: float
    expert_smallest: float
    expert_largest: float
    expert_classes: int


def sample_deviations(
    validator: Validator,
    model: PathSampler,
    report: ValidationReport,
    expert_scene_seeds: np.ndarray,
    expert_paths: np.ndarray,
) -> tuple[list[SampleDeviation], int]:
    """Measures how far every sample of a pass leaves the straight motion from start to goal.

    Args:
        validator: The validator of the pass.
        model: The model of the pass; it is asked for the same samples again.
        report: The pass, for the verdict on every sample.
        expert_scene_seeds: Scene seed of every stored path of the expert,
            shape ``(n,)``.
        expert_paths: Those paths as waypoints, shape ``(n, K, dof)`` [rad].

    Returns:
        The deviation of every sample with finite values, in the order of the
        pass, and the number of samples that are left out because a value is
        not finite.

    Raises:
        AnalysisError: If a scene of the pass has no stored expert path, or
            one that is on the straight motion itself (its deviation is below
            ``STRAIGHT_MOTION_DEVIATION``), or one with a value that is not
            finite.
    """
    of_expert = np.array([straight_line_deviation(path) for path in expert_paths])
    deviations = []
    not_finite = 0
    for (scene_seed, _, paths), outcome in zip(
        validator.sampled_paths(model), report.scenes, strict=True
    ):
        in_scene = of_expert[np.asarray(expert_scene_seeds) == scene_seed]
        if not np.all(np.isfinite(in_scene)):
            raise AnalysisError(
                f"scene seed {scene_seed}: the deviation of a path cannot be compared with the "
                "expert, which has a stored path there with a value that is not finite"
            )
        if not len(in_scene) or in_scene.min() < STRAIGHT_MOTION_DEVIATION:
            raise AnalysisError(
                f"scene seed {scene_seed}: the deviation of a path cannot be compared with the "
                "expert, which has no stored path there or one on the straight motion itself "
                f"(a deviation below {STRAIGHT_MOTION_DEVIATION} rad)"
            )
        for path, success in zip(paths, outcome.sample_success, strict=True):
            if not np.all(np.isfinite(path)):
                not_finite += 1
                continue
            deviations.append(
                SampleDeviation(
                    scene_seed=scene_seed,
                    success=success,
                    deviation=straight_line_deviation(path),
                    expert_mean=float(in_scene.mean()),
                    expert_smallest=float(in_scene.min()),
                    expert_largest=float(in_scene.max()),
                    expert_classes=len(outcome.expert_classes),
                )
            )
    return deviations, not_finite


def summarize_deviations(
    validator: Validator,
    model: PathSampler,
    report: ValidationReport,
    expert_scene_seeds: np.ndarray,
    expert_paths: np.ndarray,
) -> dict[str, Any]:
    """Compares how far the paths of a model and of the expert leave the straight motion.

    A model that averages the paths of several ways around an obstacle gives
    way less than any of them: its paths stay closer to the straight motion
    from start to goal than the paths of the expert do.

    Args:
        validator: The validator of the pass.
        model: The model of the pass; it is asked for the same samples again.
        report: The pass, for the verdict on every sample.
        expert_scene_seeds: Scene seed of every stored path of the expert,
            shape ``(n,)``.
        expert_paths: Those paths as waypoints, shape ``(n, K, dof)`` [rad].

    Returns:
        JSON-serializable statistics for all samples with finite values
        (``sample_deviations``), for the successful and for the failed ones:
        their number; the minimum, quartiles and maximum of their deviation
        [rad], of its ratio to the mean deviation of the stored expert paths
        of the same scene, and of its ratio to the smallest deviation among
        them; and the number of samples that deviate less than every expert
        path of their scene. ``expert`` holds the same statistics of the
        deviation of all stored expert paths [rad], and
        ``samples_left_out_as_not_finite`` the number of samples that have no
        deviation. Statistics of no path are ``None``.

    Raises:
        AnalysisError: If a scene of the pass has no stored expert path, or
            one that is on the straight motion itself (its deviation is below
            ``STRAIGHT_MOTION_DEVIATION``), or one with a value that is not
            finite.
    """
    deviations, not_finite = sample_deviations(
        validator, model, report, expert_scene_seeds, expert_paths
    )
    of_expert = np.array([straight_line_deviation(path) for path in expert_paths])
    summary: dict[str, Any] = {
        "expert": {"paths": len(of_expert), "deviation_rad": quartiles(of_expert)},
        "samples_left_out_as_not_finite": not_finite,
    }
    groups = {
        "all": list(deviations),
        "successful": [sample for sample in deviations if sample.success],
        "failed": [sample for sample in deviations if not sample.success],
    }
    for name, group in groups.items():
        deviation = np.array([sample.deviation for sample in group])
        mean = np.array([sample.expert_mean for sample in group])
        smallest = np.array([sample.expert_smallest for sample in group])
        summary[name] = {
            "paths": len(group),
            "deviation_rad": quartiles(deviation),
            "ratio_to_the_mean_of_the_expert": quartiles(deviation / mean),
            "ratio_to_the_smallest_of_the_expert": quartiles(deviation / smallest),
            "below_every_expert_path": int(np.sum(deviation < smallest)),
        }
    return summary


@dataclass(frozen=True, eq=False)
class BlockedPath:
    """The one path of a model in a scene, with a link through the obstacle on its way.

    Attributes:
        scene_seed: Seed of the scene.
        scene: The scene, rebuilt from its encoding, with its checker.
        path: The path of the model, shape ``(K, dof)`` [rad].
        path_class: Homotopy class of the path, as the validation labels it.
        expert_classes: The classes that the expert found in the scene.
        diagnosis: Why the path fails.
        through: The dense samples of the path at which the axis of a link
            passes through an obstacle, in their order, shape ``(n, dof)``
            with ``n >= 1`` [rad].
    """

    scene_seed: int
    scene: RebuiltScene
    path: np.ndarray
    path_class: str
    expert_classes: tuple[str, ...]
    diagnosis: PathDiagnosis
    through: np.ndarray


def paths_through_the_obstacle(
    validator: Validator,
    model: PathSampler,
    report: ValidationReport,
    expert_classes: Sequence[str],
) -> list[BlockedPath]:
    """Finds the scenes in which a model with one path per scene sends a link through the box.

    A scene qualifies if the expert found every class of ``expert_classes``
    there, among all its stored paths, and the path of the model has a
    configuration at which the axis of a link passes through an obstacle: the
    deepest kind of collision, and what the mean of two ways around a box
    looks like. The classes are those of scenes with one obstacle, where a
    class is one label; the class of a scene with several obstacles is named
    by all its labels and matches no single one, so such a scene never
    qualifies.

    Args:
        validator: The validator of the pass.
        model: The model of the pass, which returns one path per scene; it is
            asked for the same paths again.
        report: The pass.
        expert_classes: Names of the homotopy classes that the expert must
            have found in the scene, for example ``left`` and ``right``.

    Returns:
        The scenes that qualify, ordered by scene seed.

    Raises:
        AnalysisError: If the model returns another number of paths than one
            for a scene.
    """
    wanted = set(expert_classes)
    found = []
    for (scene_seed, scene, paths), outcome in zip(
        validator.sampled_paths(model), report.scenes, strict=True
    ):
        if len(paths) != 1:
            raise AnalysisError(
                f"scene seed {scene_seed}: the model returns {len(paths)} paths; the scenes "
                "are chosen for a model with one path per scene"
            )
        if not wanted <= set(outcome.expert_classes):
            continue
        diagnosis = diagnose_path(paths[0], scene)
        if not diagnosis.link_through_obstacle:
            continue
        dense = scene.checker.path_configurations(paths[0])
        through = np.array([q for q in dense if scene.checker.clearances(q).link_through_obstacle])
        found.append(
            BlockedPath(
                scene_seed=scene_seed,
                scene=scene,
                path=paths[0],
                path_class=outcome.sample_classes[0],
                expert_classes=outcome.expert_classes,
                diagnosis=diagnosis,
                through=through,
            )
        )
    return found


def check_inputs(
    normalization: Normalization, model: PathSampler, inputs: np.ndarray, seed: int
) -> dict[str, Any]:
    """Checks what a model is given of a scene, and that its path depends on the obstacle.

    Learning a few scenes by heart shows that targets, normalization and path
    assembly fit together, but a model can do that without the obstacle in
    its input. This looks at the input itself:

    * **what the network is given**: every scene encoding is normalized,
      turned into float32 as the tensors of a model are, and turned back. The
      result must be the stored encoding up to the precision of float32, so
      the tensors carry the start, the goal and the box of the scene. A
      model that hides the obstacles (``Normalization.hide_obstacles``) is
      given none: its flags differ and its obstacle difference is the box
      itself, as intended;
    * **whether the path depends on the box**: every scene is given to the
      model once as it is and once with the obstacle slots of another scene
      (the next one, in the order of the scenes), with the same start, goal
      and seed. A model that does not use the obstacle returns the same path.

    Args:
        normalization: The normalization of the model.
        model: The model.
        inputs: Raw scene encodings, one per scene, shape ``(n, encoding size)``
            with ``n >= 2``.
        seed: Seed of the two samples of every scene.

    Returns:
        JSON-serializable results: ``scenes``; ``round_trip``, the largest
        difference between the stored encodings and those the network is
        given, for the joint angles of start and goal [rad], for the position
        and size of the obstacles [m] and for the sine and cosine of their
        yaw, and whether all presence flags are equal; and
        ``other_obstacle``, the minimum, quartiles and maximum, over the
        scenes, of the largest joint-space distance by which a waypoint of
        the path moves when the obstacle of another scene is given [rad], and
        the number of scenes whose path does not move at all.

    Raises:
        ValueError: If fewer than two scenes are given.
    """
    inputs = np.asarray(inputs, dtype=float)
    if len(inputs) < _MIN_SCENES:
        raise ValueError(f"at least {_MIN_SCENES} scenes are needed, got {len(inputs)}")
    dof = normalization.dof
    given = normalization.denormalize_inputs(
        normalization.normalize_inputs(inputs).astype(np.float32).astype(float)
    )
    difference = np.abs(given - inputs)

    def slots(encodings: np.ndarray) -> np.ndarray:
        return encodings[:, 2 * dof :].reshape(len(encodings), -1, SLOT_SIZE)

    moved = []
    for index, encoding in enumerate(inputs):
        other = encoding.copy()
        other[2 * dof :] = inputs[(index + 1) % len(inputs), 2 * dof :]
        own_path = model.sample(encoding, 1, seed)[0]
        other_path = model.sample(other, 1, seed)[0]
        moved.append(float(np.linalg.norm(other_path - own_path, axis=1).max()))
    return {
        "scenes": len(inputs),
        "round_trip": {
            "largest_joint_difference_rad": float(difference[:, : 2 * dof].max()),
            "largest_obstacle_difference_m": float(slots(difference)[..., SLOT_GEOMETRY].max()),
            "largest_yaw_difference": float(slots(difference)[..., SLOT_YAW].max()),
            "presence_flags_equal": bool(
                np.array_equal(slots(inputs)[..., SLOT_FLAG], slots(given)[..., SLOT_FLAG])
            ),
        },
        "other_obstacle": {
            "largest_waypoint_shift_rad": quartiles(np.array(moved)),
            "scenes_with_an_unchanged_path": int(np.sum(np.array(moved) == 0.0)),
        },
    }


class ObstacleOfAnotherScene:
    """A model that is shown the obstacle of another scene than the one it is asked about.

    A stand-in for a model in a validation pass (``PathSampler``): for a scene
    it asks the model with the start and the goal of that scene but with the
    obstacle slots of the next scene, in the order of the given scenes (the
    last one gets those of the first), and with the same seed. The validation
    judges the paths in the true scene. A model that reads the obstacle should
    do clearly worse this way; one whose paths succeed as often as before
    hardly uses it.
    """

    def __init__(self, model: PathSampler, inputs: np.ndarray, dof: int) -> None:
        """Takes the model and the scenes whose obstacles are exchanged.

        Args:
            model: The model.
            inputs: Raw scene encodings, one per scene, in the order of a
                validation pass, shape ``(n, encoding size)`` with ``n >= 2``.
            dof: Number of joints: the obstacle slots follow the start and
                the goal in an encoding.

        Raises:
            ValueError: If fewer than two scenes are given.
        """
        inputs = np.asarray(inputs, dtype=float)
        if len(inputs) < _MIN_SCENES:
            raise ValueError(f"at least {_MIN_SCENES} scenes are needed, got {len(inputs)}")
        self._model = model
        self._inputs = inputs
        self._slots = 2 * dof

    def shown(self, x: np.ndarray) -> np.ndarray:
        """The encoding that the model is given for a scene.

        Args:
            x: Raw encoding of one of the scenes, shape ``(encoding size,)``.

        Returns:
            Its start and goal with the obstacle slots of the next scene.

        Raises:
            ValueError: If the scene is not one of those that were given.
        """
        rows = np.flatnonzero((self._inputs == np.asarray(x, dtype=float)).all(axis=1))
        if len(rows) != 1:
            raise ValueError(f"the scene is {len(rows)} times among the scenes of the exchange")
        shown = self._inputs[rows[0]].copy()
        shown[self._slots :] = self._inputs[(rows[0] + 1) % len(self._inputs), self._slots :]
        return shown

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        """Returns the paths of the model for a scene with the obstacle of the next one.

        Args:
            x: Raw encoding of one of the scenes, shape ``(encoding size,)``.
            n: Largest number of candidates that are wanted.
            seed: Seed of the query, passed on unchanged.

        Returns:
            What the model returns for the exchanged encoding. The start and
            the goal are those of ``x``, so the paths belong to its scene.
        """
        return self._model.sample(self.shown(x), n, seed)


def summarize_obstacle_exchange(
    validator: Validator,
    model: PathSampler,
    report: ValidationReport,
    inputs: np.ndarray,
    dof: int,
    confidence_level: float,
) -> dict[str, Any]:
    """Validates a model that is shown the obstacle of another scene, against its own pass.

    Every scene of the pass is given to the model again with the obstacle of
    the next scene (``ObstacleOfAnotherScene``) and the same seeds, so a model
    with a latent variable draws the same values of it, and the paths are
    judged in the true scenes.

    Args:
        validator: The validator of the pass.
        model: The model of the pass.
        report: The pass of the model with the true obstacles.
        inputs: One raw scene encoding per scene of the pass, in its order.
        dof: Number of joints.
        confidence_level: Level of the Wilson intervals.

    Returns:
        JSON-serializable: ``true_obstacle`` and ``other_obstacle``, each
        with the any-of-N success rate and the per-sample success rate of the
        pass with their intervals (``summarize_rates``); ``samples``, the
        number of samples that succeed with both obstacles, with the true
        one only, with the other one only and with neither, sample by sample;
        and ``largest_waypoint_shift_rad``, the minimum, quartiles and
        maximum over all samples of the largest joint-space distance by which
        a waypoint of a sample moves when the other obstacle is shown [rad],
        with ``unchanged_samples``, the number that do not move at all.
        Samples with a value that is not finite are left out of the shift.

    Raises:
        AnalysisError: If the model returns another number of samples for a
            scene when it is shown the other obstacle.
    """
    exchanged = ObstacleOfAnotherScene(model, inputs, dof)
    other = validator(exchanged)
    pairs = {"both": 0, "true_obstacle_only": 0, "other_obstacle_only": 0, "neither": 0}
    shifts = []
    for own, shown, (scene_seed, _, own_paths), (_, _, other_paths) in zip(
        report.scenes,
        other.scenes,
        validator.sampled_paths(model),
        validator.sampled_paths(exchanged),
        strict=True,
    ):
        if len(own.sample_success) != len(shown.sample_success):
            raise AnalysisError(
                f"scene seed {scene_seed}: {len(own.sample_success)} samples with its own "
                f"obstacle, {len(shown.sample_success)} with that of another scene"
            )
        for with_own, with_other in zip(own.sample_success, shown.sample_success, strict=True):
            name = (
                ("both" if with_other else "true_obstacle_only")
                if with_own
                else ("other_obstacle_only" if with_other else "neither")
            )
            pairs[name] += 1
        for own_path, other_path in zip(own_paths, other_paths, strict=True):
            if np.all(np.isfinite(own_path)) and np.all(np.isfinite(other_path)):
                shifts.append(float(np.linalg.norm(other_path - own_path, axis=1).max()))

    def rates(of_pass: ValidationReport) -> dict[str, Any]:
        summary = summarize_rates(of_pass, confidence_level)
        return {name: summary[name] for name in ("any_of_n_success", "per_sample_success")}

    return {
        "true_obstacle": rates(report),
        "other_obstacle": rates(other),
        "samples": pairs,
        "largest_waypoint_shift_rad": quartiles(np.array(shifts)),
        "unchanged_samples": int(np.sum(np.array(shifts) == 0.0)),
    }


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


def summarize_candidates(
    report: ValidationReport,
    checks: Sequence[tuple[bool, float]],
    counts: Sequence[int],
    confidence_level: float,
) -> list[dict[str, Any]]:
    """The any-of-N success rate of one pass for several numbers N of candidates per scene.

    The candidates of a scene for N are the first N of its samples, in the
    order in which the model returned them. A planner that takes the first
    valid candidate stops checking there, so the time of the check is given
    twice: for all N candidates, and up to the first one that passes.

    Args:
        report: A validation pass in which the model was asked for at least
            the largest N in every scene.
        checks: The verdict and the time of every check of the judge in that
            pass, in its order (``Validator.last_pass_checks``).
        counts: The numbers N, each at least 1.
        confidence_level: Level of the Wilson intervals.

    Returns:
        For every N, in the order given, JSON-serializable: ``candidates``
        (N); ``any_of_n_success``, the scenes with a successful candidate
        among the first N, of all scenes, with its interval;
        ``check_time_all_s``, the mean over the scenes of the time to check
        all N candidates [s]; ``check_time_to_first_success_s``, the mean
        over the scenes of the time to check the candidates one after the
        other up to the first that passes, or all N if none does [s]; and
        ``candidates_checked_to_first_success``, the mean number of
        candidates that are checked that way.

    Raises:
        ValueError: If a count is below 1, a scene has fewer samples than
            the largest count, or the checks are not those of the pass.
    """
    per_scene = [len(scene.sample_success) for scene in report.scenes]
    if sum(per_scene) != len(checks):
        raise ValueError(
            f"the pass has {sum(per_scene)} samples, the checks are those of {len(checks)}"
        )
    if not counts or min(counts) < 1 or max(counts) > min(per_scene):
        raise ValueError(
            f"the numbers of candidates must lie between 1 and the {min(per_scene)} samples "
            f"that every scene has, got {list(counts)}"
        )
    times = []
    first = 0
    for scene, samples in zip(report.scenes, per_scene, strict=True):
        of_scene = checks[first : first + samples]
        if tuple(verdict for verdict, _ in of_scene) != tuple(scene.sample_success):
            raise ValueError(f"scene seed {scene.scene_seed}: the checks are not those of the pass")
        times.append([seconds for _, seconds in of_scene])
        first += samples
    summary = []
    for count in counts:
        solved = 0
        all_candidates, to_first, checked = [], [], []
        for scene, of_scene in zip(report.scenes, times, strict=True):
            verdicts = scene.sample_success[:count]
            # Checked one after the other: up to the first that passes, or all of them.
            stop = verdicts.index(True) + 1 if True in verdicts else count
            solved += True in verdicts
            all_candidates.append(sum(of_scene[:count]))
            to_first.append(sum(of_scene[:stop]))
            checked.append(stop)
        summary.append(
            {
                "candidates": count,
                "any_of_n_success": rate_with_interval(
                    solved, len(report.scenes), confidence_level
                ),
                "check_time_all_s": float(np.mean(all_candidates)),
                "check_time_to_first_success_s": float(np.mean(to_first)),
                "candidates_checked_to_first_success": float(np.mean(checked)),
            }
        )
    return summary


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
