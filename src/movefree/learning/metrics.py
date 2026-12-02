"""Validation metrics of both models, measured on the paths they generate.

A model is not judged by its loss but by its paths. For every scene of the
validation split a model is asked for N candidate paths
(``sample(x, N, seed)``, which returns ``m <= N`` of them), and every path is
judged by ``movefree.bench.evaluation.path_is_valid``, the function with which
the benchmark judges the path of a planner: a path succeeds if it starts at
the start and ends at the goal of its scene, stays within the joint position
limits and is collision-free for the collision checker of the evaluation,
which samples every straight joint-space segment between two waypoints
densely. The scene is rebuilt from its encoding, the scene the model is given.

Every validation scene counts once, however many paths the dataset holds for
it:

* **per-sample success rate**: the share of successful samples of a scene,
  averaged over the scenes;
* **any-of-N success rate**: the share of scenes with at least one successful
  sample among the N that were asked for. A model is selected by it;
* **class coverage**: for every scene and every homotopy class that the
  expert found there, in any of its stored paths, whether a successful sample
  of that class exists. Reported per class, and per scene as the share of the
  classes of the expert that are covered, averaged over the scenes. Samples
  are labelled by ``movefree.bench.homotopy``, as the paths of the expert are;
* **path length relative to the expert**, for successful samples: the length
  of a sample in joint space divided by the length of the shortest stored
  path of the expert in the same scene, once of the same homotopy class and
  once of any class. The ratios of a scene are averaged, and the scenes that
  have such samples are summarized.

The sampling seed of a scene is derived from the seed of the run and the seed
of the scene and does not change from epoch to epoch, so the validations of
one run are comparable.

Units: angles in radians.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from movefree.bench.evaluation import path_is_valid
from movefree.bench.homotopy import homotopy_class, tool_path
from movefree.config import CollisionConfig, RobotConfig
from movefree.learning.data import RebuiltScene, base_position_of, rebuild_scene
from movefree.learning.dataset import EMPTY_SLOT, PASSAGE_NAMES, DatasetError, ExpertPaths
from movefree.learning.runtime import stream_seed
from movefree.planning import path_length

VALIDATION_STREAM = "validation"
"""Name of the stream of a run that the samples of its validation are drawn from."""

NOT_LABELLED = "not_labelled"
"""Class of a sample that is not labelled: a waypoint is not finite or outside the joint limits."""

RATE_NAMES = ("any_of_n_success", "per_sample_success", "class_coverage")
"""The rates of a validation pass, as ``ValidationReport.rates`` names them."""

# The ends of a path are copied from its input: they must be the start and the goal exactly.
_END_TOLERANCE = 0.0
# Samples of one scene: an array of paths, each an array of waypoints.
_SAMPLES_NDIM = 3
# A path has a start and a goal.
_MIN_WAYPOINTS = 2
_CLASS_SEPARATOR = ","


class PathSampler(Protocol):
    """What the validation needs of a model: candidate paths for one scene."""

    def sample(self, x: np.ndarray, n: int, seed: int) -> np.ndarray:
        """Returns ``m <= n`` candidate paths of shape ``(m, K, dof)`` for the scene ``x``."""


@dataclass(frozen=True)
class SceneOutcome:
    """What the samples of a model achieved in one validation scene.

    Attributes:
        scene_seed: Seed of the scene.
        sample_success: For every sample, whether its path succeeds.
        sample_classes: Homotopy class of every sample, successful or not,
            as the names of its labels joined by commas (one label per
            obstacle); ``NOT_LABELLED`` for a sample with a waypoint that is
            not finite or outside the joint position limits, which fails
            without being sampled densely.
        expert_classes: The classes that the expert found in the scene, in
            any of its stored paths, sorted.
        covered_classes: Those of them for which a successful sample exists.
        length_ratio_same_class: Mean, over the successful samples whose
            class the expert found in the scene, of the length of the sample
            divided by the length of the shortest path of the expert of that
            class; ``None`` without such a sample.
        length_ratio_shortest: Mean, over the successful samples, of the
            length of the sample divided by the length of the shortest path
            of the expert in the scene, of any class; ``None`` without a
            successful sample.
    """

    scene_seed: int
    sample_success: tuple[bool, ...]
    sample_classes: tuple[str, ...]
    expert_classes: tuple[str, ...]
    covered_classes: tuple[str, ...]
    length_ratio_same_class: float | None
    length_ratio_shortest: float | None

    @property
    def success_share(self) -> float:
        """Share of the samples of the scene that succeed; 0 without a sample."""
        return float(np.mean(self.sample_success)) if self.sample_success else 0.0

    @property
    def solved(self) -> bool:
        """Whether at least one sample of the scene succeeds."""
        return any(self.sample_success)

    @property
    def coverage(self) -> float:
        """Share of the classes of the expert in the scene that a successful sample has."""
        return len(self.covered_classes) / len(self.expert_classes)


@dataclass(frozen=True)
class ValidationReport:
    """The outcome of one validation pass of a model.

    Attributes:
        requested_samples: The number N of samples that the model was asked
            for in every scene; it may have returned fewer.
        scenes: The outcome of every validation scene, ordered by scene seed.
    """

    requested_samples: int
    scenes: tuple[SceneOutcome, ...]

    def __post_init__(self) -> None:
        if not self.scenes:
            raise ValueError("a validation pass has at least one scene")

    @property
    def per_sample_success(self) -> float:
        """Share of successful samples of a scene, averaged over the scenes."""
        return float(np.mean([scene.success_share for scene in self.scenes]))

    @property
    def any_of_n_success(self) -> float:
        """Share of the scenes with at least one successful sample."""
        return float(np.mean([scene.solved for scene in self.scenes]))

    @property
    def class_coverage(self) -> float:
        """Share of the expert's classes of a scene that are covered, averaged over the scenes."""
        return float(np.mean([scene.coverage for scene in self.scenes]))

    def rates(self) -> dict[str, float]:
        """The three rates of the pass, as plain data."""
        values = (self.any_of_n_success, self.per_sample_success, self.class_coverage)
        return dict(zip(RATE_NAMES, values, strict=True))

    def summary(self) -> dict[str, Any]:
        """Condenses the pass into JSON-serializable statistics.

        Returns:
            ``requested_samples`` and ``scenes`` (their number); the three
            rates of ``rates``; ``returned_samples`` (the mean number of
            samples that the model returned per scene); ``classes``, per
            homotopy class the number of scenes in which the expert found
            it, in how many of them a successful sample of the class exists
            and that share (``None`` for a class that the expert found
            nowhere), and the number of samples of the class with how many of
            them succeed; ``samples_of_a_class_without_an_expert_path``, the
            successful samples of a class that the expert did not find in
            their scene; ``length_ratio_same_class`` and
            ``length_ratio_shortest``, the number of scenes with such a ratio
            and its mean and median over them, ``None`` without any.
        """
        classes = {}
        for name in sorted(
            {name for scene in self.scenes for name in scene.expert_classes + scene.sample_classes}
        ):
            found = [scene for scene in self.scenes if name in scene.expert_classes]
            covered = sum(name in scene.covered_classes for scene in found)
            of_class = [
                success
                for scene in self.scenes
                for success, sample in zip(scene.sample_success, scene.sample_classes, strict=True)
                if sample == name
            ]
            classes[name] = {
                "expert_scenes": len(found),
                "covered_scenes": covered,
                "coverage": covered / len(found) if found else None,
                "samples": len(of_class),
                "successful_samples": int(sum(of_class)),
            }
        unknown = sum(
            success and sample not in scene.expert_classes
            for scene in self.scenes
            for success, sample in zip(scene.sample_success, scene.sample_classes, strict=True)
        )
        return {
            "requested_samples": self.requested_samples,
            "scenes": len(self.scenes),
            **self.rates(),
            "returned_samples": float(
                np.mean([len(scene.sample_success) for scene in self.scenes])
            ),
            "classes": classes,
            "samples_of_a_class_without_an_expert_path": int(unknown),
            "length_ratio_same_class": _ratio_statistics(
                [scene.length_ratio_same_class for scene in self.scenes]
            ),
            "length_ratio_shortest": _ratio_statistics(
                [scene.length_ratio_shortest for scene in self.scenes]
            ),
        }

    def scene_records(self) -> list[dict[str, Any]]:
        """The outcome of every scene as plain data, for the files of a run."""
        return [
            {
                name: list(value) if isinstance(value, tuple) else value
                for name, value in dataclasses.asdict(scene).items()
            }
            for scene in self.scenes
        ]


@dataclass(frozen=True, eq=False)
class _ValidationScene:
    """A validation scene with what the expert found in it."""

    scene_seed: int
    encoding: np.ndarray
    rebuilt: RebuiltScene
    # Length of the shortest stored path of the expert, by homotopy class [rad].
    expert_lengths: dict[str, float]


class Validator:
    """Measures the validation metrics of a model on the scenes of a validation split."""

    def __init__(
        self,
        expert: ExpertPaths,
        robot: RobotConfig,
        collision: CollisionConfig,
        root: Path,
        samples: int,
        seed: int,
    ) -> None:
        """Rebuilds the validation scenes and their collision checkers, once for all passes.

        Args:
            expert: Every stored path of the validation split.
            robot: Robot config.
            collision: Parameters of the collision checker of the evaluation.
            root: Directory that ``robot.mjcf_path`` is relative to.
            samples: Number N of candidate paths that a model is asked for in
                every scene, at least 1.
            seed: Seed of the run; the samples of a scene are drawn with a
                seed from its validation stream and the seed of the scene.

        Raises:
            DatasetError: If the split has no path, or two paths of one scene
                have different inputs.
            ValueError: If ``samples`` is below 1, or the input of a scene is
                not the encoding of a scene.
        """
        if samples < 1:
            raise ValueError(f"samples must be at least 1, got {samples}")
        if not len(expert.scene_seeds):
            raise DatasetError("a validation needs at least one stored path of the expert")
        self._samples = samples
        self._dof = len(robot.joints)
        base_position = base_position_of(robot, root)
        scenes = []
        for scene_seed in np.unique(expert.scene_seeds):
            rows = np.flatnonzero(expert.scene_seeds == scene_seed)
            encoding = expert.inputs[rows[0]]
            if not all(np.array_equal(expert.inputs[row], encoding) for row in rows):
                raise DatasetError(
                    f"the stored paths of scene seed {int(scene_seed)} do not have one input"
                )
            lengths: dict[str, float] = {}
            for row in rows:
                name = _class_name(
                    PASSAGE_NAMES[code] for code in expert.passages[row] if code != EMPTY_SLOT
                )
                lengths[name] = min(float(expert.lengths[row]), lengths.get(name, np.inf))
            scenes.append(
                _ValidationScene(
                    scene_seed=int(scene_seed),
                    encoding=encoding,
                    rebuilt=rebuild_scene(encoding, base_position, robot, collision, root),
                    expert_lengths=lengths,
                )
            )
        self._scenes = tuple(scenes)
        self._sample_seeds = tuple(
            stream_seed(seed, f"{VALIDATION_STREAM}_scene_{scene.scene_seed}") for scene in scenes
        )

    @property
    def samples(self) -> int:
        """The number N of samples that a model is asked for in every scene."""
        return self._samples

    @property
    def scene_seeds(self) -> tuple[int, ...]:
        """The seeds of the validation scenes, in the order of a report."""
        return tuple(scene.scene_seed for scene in self._scenes)

    def __call__(self, model: PathSampler) -> ValidationReport:
        """Runs one validation pass.

        Args:
            model: The model; it is asked for N samples in every scene, with
                the same seed for a scene in every pass.

        Returns:
            The outcome of every scene.

        Raises:
            ValueError: If the model returns something else than at most N
                paths of the waypoints of this robot for a scene.
        """
        outcomes = []
        for scene, sample_seed in zip(self._scenes, self._sample_seeds, strict=True):
            paths = np.asarray(model.sample(scene.encoding, self._samples, sample_seed))
            if (
                paths.ndim != _SAMPLES_NDIM
                or len(paths) > self._samples
                or paths.shape[1] < _MIN_WAYPOINTS
                or paths.shape[2] != self._dof
            ):
                raise ValueError(
                    f"a model must return at most {self._samples} paths of shape (K, {self._dof}) "
                    f"with K >= {_MIN_WAYPOINTS} for a scene, got an array of shape {paths.shape}"
                )
            outcomes.append(self._judge(scene, paths))
        return ValidationReport(self._samples, tuple(outcomes))

    def _judge(self, scene: _ValidationScene, paths: np.ndarray) -> SceneOutcome:
        """Judges and labels the samples of one scene."""
        rebuilt = scene.rebuilt
        q_start = np.array(rebuilt.scene.q_start)
        q_goal = np.array(rebuilt.scene.q_goal)
        successes = []
        classes = []
        same_class = []
        shortest = []
        for path in paths:
            success = False
            name = NOT_LABELLED
            # A waypoint is one of the configurations that the judge checks, so a path with
            # a waypoint that is not finite or outside the position limits fails it in any
            # case. Such a path is neither sampled densely nor labelled: the number of its
            # samples grows with the distance of the waypoint, without a bound.
            if np.all(np.isfinite(path)) and all(rebuilt.robot.within_limits(q) for q in path):
                success = path_is_valid(path, q_start, q_goal, rebuilt.checker, _END_TOLERANCE)
                tool = tool_path(
                    rebuilt.model, rebuilt.robot, rebuilt.checker.path_configurations(path)
                )
                name = _class_name(
                    passage.value for passage in homotopy_class(tool, rebuilt.scene.obstacles)
                )
            successes.append(success)
            classes.append(name)
            if success:
                length = path_length(path)
                shortest.append(length / min(scene.expert_lengths.values()))
                if name in scene.expert_lengths:
                    same_class.append(length / scene.expert_lengths[name])
        covered = {name for name, success in zip(classes, successes, strict=True) if success}
        return SceneOutcome(
            scene_seed=scene.scene_seed,
            sample_success=tuple(successes),
            sample_classes=tuple(classes),
            expert_classes=tuple(sorted(scene.expert_lengths)),
            covered_classes=tuple(sorted(covered & set(scene.expert_lengths))),
            length_ratio_same_class=float(np.mean(same_class)) if same_class else None,
            length_ratio_shortest=float(np.mean(shortest)) if shortest else None,
        )


def selection_key(report: ValidationReport) -> tuple[Fraction, Fraction]:
    """What a model is selected by: the any-of-N rate, then the per-sample rate.

    The larger key is the better model; of two models with equal keys the one
    of the earlier epoch is kept. The rates are exact fractions here, so two
    passes with the same successes have equal keys whatever the order of their
    scenes; a mean of floating-point shares can differ in its last bit.

    Args:
        report: The validation pass of a model.

    Returns:
        The two rates, in the order in which they are compared.
    """
    scenes = len(report.scenes)
    solved = Fraction(sum(scene.solved for scene in report.scenes), scenes)
    shares = sum(
        Fraction(sum(scene.sample_success), len(scene.sample_success))
        for scene in report.scenes
        if scene.sample_success
    )
    return (solved, Fraction(shares) / scenes)


def _class_name(labels: Iterable[str]) -> str:
    """Name of a homotopy class: its labels, one per obstacle, joined by commas."""
    return _CLASS_SEPARATOR.join(labels)


def _ratio_statistics(ratios: Sequence[float | None]) -> dict[str, float | int] | None:
    """Number, mean and median of the ratios of the scenes that have one; ``None`` without any."""
    values = [ratio for ratio in ratios if ratio is not None]
    if not values:
        return None
    return {
        "scenes": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
    }
