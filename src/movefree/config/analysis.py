"""Configuration schemas of the analyses of a model (``configs/analysis/*.yaml``).

Units: lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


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
    """

    confidence_level: float
    clearance_edges: tuple[float, ...]

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError(f"confidence_level must lie in (0, 1), got {self.confidence_level}")
        edges = self.clearance_edges
        if not edges or not all(math.isfinite(edge) for edge in edges):
            raise ValueError(f"clearance_edges must list at least one finite edge, got {edges}")
        if any(low >= high for low, high in zip(edges[:-1], edges[1:], strict=True)):
            raise ValueError(f"clearance_edges must ascend, got {list(edges)}")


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
