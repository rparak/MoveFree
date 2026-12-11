"""Configuration schemas of the analyses of a model (``configs/analysis/*.yaml``).

Units: lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from movefree.config.training import NAME, Device


@dataclass(frozen=True)
class ModelAnalysisConfig:
    """How the paths of a stored model are analyzed.

    Attributes:
        confidence_level: Level of the Wilson interval that is reported with
            every rate, between 0 and 1.
        clearance_edges: Edges of the bins in which the paths that fail at an
            obstacle are counted by their smallest signed distance to it [m],
            ascending. A negative distance is a penetration. The bins are:
            below the first edge, between two neighbouring edges, and from
            the last edge up to the safety margin of the checker, which the
            last edge must stay below.
        candidate_counts: The numbers N of candidate paths per scene for
            which the any-of-N success rate of a model with several paths per
            scene is reported, with the time of their check; ascending, at
            least 1. The model is asked once for the largest number of paths.
        training_scenes: Largest number of scenes that a model was trained on
            for which its rates on training scenes are measured: those with
            the lowest seeds, which models trained on nested shares of a
            split have in common. At least 1.
    """

    confidence_level: float
    clearance_edges: tuple[float, ...]
    candidate_counts: tuple[int, ...]
    training_scenes: int

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError(f"confidence_level must lie in (0, 1), got {self.confidence_level}")
        edges = self.clearance_edges
        if not edges or not all(math.isfinite(edge) for edge in edges):
            raise ValueError(f"clearance_edges must list at least one finite edge, got {edges}")
        if any(low >= high for low, high in zip(edges[:-1], edges[1:], strict=True)):
            raise ValueError(f"clearance_edges must ascend, got {list(edges)}")
        counts = self.candidate_counts
        if (
            not counts
            or counts[0] < 1
            or any(low >= high for low, high in zip(counts[:-1], counts[1:], strict=True))
        ):
            raise ValueError(
                f"candidate_counts must list ascending numbers of at least 1, got {list(counts)}"
            )
        if self.training_scenes < 1:
            raise ValueError(f"training_scenes must be at least 1, got {self.training_scenes}")


# A target has a start and a goal.
_MIN_WAYPOINTS = 2


@dataclass(frozen=True)
class ClassSpreadConfig:
    """A measurement of what the mean of two expert paths of one scene is worth.

    Every pair of stored paths of a scene is averaged waypoint by waypoint and
    the mean path is judged, apart for the pairs within one homotopy class
    and for those across classes.

    Attributes:
        robot: Robot config, as a path relative to ``configs/``.
        collision: Collision checker config of the evaluation, relative to
            ``configs/``; the mean paths are judged with it.
        analysis: Model analysis config, relative to ``configs/``: the level
            of the intervals and the bins of the failures are taken from it.
        dataset: Name of the folder of the dataset in the data directory.
        splits: Names of the splits that are measured, each reported apart;
            at least one, and none twice.
        waypoints: Number K of waypoints of the targets that are averaged.
    """

    robot: Path
    collision: Path
    analysis: Path
    dataset: str
    splits: tuple[str, ...]
    waypoints: int

    def __post_init__(self) -> None:
        for field, value in (
            ("dataset", self.dataset),
            *(("splits", name) for name in self.splits),
        ):
            if not NAME.fullmatch(value):
                raise ValueError(
                    f"{field} must hold names of letters, digits, underscores and hyphens, "
                    f"got {value!r}"
                )
        if not self.splits or len(set(self.splits)) != len(self.splits):
            raise ValueError(
                f"splits must name at least one split and none twice, got {list(self.splits)}"
            )
        if self.waypoints < _MIN_WAYPOINTS:
            raise ValueError(f"waypoints must be at least {_MIN_WAYPOINTS}, got {self.waypoints}")


@dataclass(frozen=True)
class OverfitCheckConfig:
    """A check that the way from the dataset to the judge is sound: learn a few scenes by heart.

    A model is trained on a few training scenes without any selection and is
    then validated on the same scenes. It must pass there; if it does not, the
    fault is between the dataset and the judge, not in the model.

    Attributes:
        training: Training config of the model, as a path relative to
            ``configs/``: its dataset, number of waypoints, path selection,
            network, learning rate, batch size and seed are used.
        analysis: Model analysis config, relative to ``configs/``: the level
            of the intervals and the bins of the failures are taken from it.
        scenes: Number of training scenes that are learned, those with the
            lowest seeds among the scenes that qualify.
        expert_classes: A scene qualifies if the expert found exactly this
            many homotopy classes in it among all its stored paths.
        epochs: Number of epochs, enough for the training loss to stop falling.
        validation_every_epochs: A validation pass on the learned scenes runs
            after every this many epochs and after the last one, to show
            when the paths start to pass.
    """

    training: Path
    analysis: Path
    scenes: int
    expert_classes: int
    epochs: int
    validation_every_epochs: int

    def __post_init__(self) -> None:
        for field in ("scenes", "expert_classes", "epochs", "validation_every_epochs"):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be at least 1, got {getattr(self, field)}")


@dataclass(frozen=True)
class InferenceTimingConfig:
    """The timing of the inference of a model on the CPU and on a GPU (``docs/PROJECT.md``).

    The model is asked for its candidates of every scene of an evaluation
    config once per device; the time of each call is measured. It is the time
    of the model alone, a lower bound of the sampling step of a learned
    planner, which also encodes the scene and orders the candidates. The CPU
    times are those on the hardware of the timed runs of the planners.

    Attributes:
        devices: The devices, in the order in which they are measured, each
            at most once and the CPU first, so that the candidates of a GPU
            are compared with those of the CPU; a device that the machine
            lacks is reported as unavailable, not refused.
        cpu_threads: Number of threads of PyTorch on the CPU, as in the timed
            runs of the learned planners.
    """

    devices: tuple[Device, ...]
    cpu_threads: int

    def __post_init__(self) -> None:
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError(
                f"devices must name at least one device and none twice, got {list(self.devices)}"
            )
        if self.devices[0] != "cpu":
            raise ValueError(f"the first device must be cpu, got {list(self.devices)}")
        if self.cpu_threads < 1:
            raise ValueError(f"cpu_threads must be at least 1, got {self.cpu_threads}")
