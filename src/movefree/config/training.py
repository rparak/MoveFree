"""Configuration schema of a training run (``configs/training/*.yaml``).

Each model has its own file, which holds the size of its network. Both models
are trained by the same loop, so they share this schema: the data of a run,
its seed and device, the network and the optimization.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Selection = Literal["all", "one_per_class", "shortest_per_class"]
Device = Literal["cpu", "mps", "cuda"]
Model = Literal["mse"]

NAME = re.compile(r"[A-Za-z0-9]+([_-][A-Za-z0-9]+)*")
"""A name of a dataset folder or of a split: letters, digits, underscores and hyphens."""
# A path with fewer waypoints has no inner waypoint for a model to predict.
_MIN_WAYPOINTS = 3


@dataclass(frozen=True)
class TrainingDataConfig:
    """The paths that a run trains on and validates with.

    Attributes:
        dataset: Name of the folder of the dataset in the data directory, for
            example ``2026-12-01_1514_development``.
        train_split: Name of the split that the model is fitted to.
        validation_split: Name of the split that the model is validated on.
        waypoints: Number K of waypoints of a path. A model predicts the
            K - 2 inner ones; the first and the last are the start and the
            goal of its input.
        selection: Which paths of a scene are used. ``one_per_class``, the
            default of both models: one path per homotopy class, the one with
            the lowest planner seed. ``shortest_per_class``: one path per
            homotopy class, the shortest in joint space, on a tie the one
            with the lowest planner seed. ``all``: every path.
        train_scene_fraction: Share of the scenes of the training split that
            are used, in (0, 1]: the scenes with the lowest seeds, their
            number rounded to the nearest whole scene, a half up. Every scene keeps all
            of its selected paths. The validation split is always used whole.
    """

    dataset: str
    train_split: str
    validation_split: str
    waypoints: int
    selection: Selection
    train_scene_fraction: float

    def __post_init__(self) -> None:
        for field, value in (
            ("dataset", self.dataset),
            ("train_split", self.train_split),
            ("validation_split", self.validation_split),
        ):
            if not NAME.fullmatch(value):
                raise ValueError(
                    f"{field} must be a name of letters, digits, underscores and hyphens, "
                    f"got {value!r}"
                )
        if self.train_split == self.validation_split:
            raise ValueError(
                f"train_split and validation_split must differ, both are {self.train_split!r}"
            )
        if self.waypoints < _MIN_WAYPOINTS:
            raise ValueError(f"waypoints must be at least {_MIN_WAYPOINTS}, got {self.waypoints}")
        if not (
            math.isfinite(self.train_scene_fraction) and 0.0 < self.train_scene_fraction <= 1.0
        ):
            raise ValueError(
                f"train_scene_fraction must lie in (0, 1], got {self.train_scene_fraction}"
            )


@dataclass(frozen=True)
class NetworkConfig:
    """Size of the network of a model.

    Attributes:
        hidden_sizes: Width of every hidden layer, in their order; at least
            one layer.
    """

    hidden_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.hidden_sizes or min(self.hidden_sizes) < 1:
            raise ValueError(
                f"hidden_sizes must list at least one layer of at least one unit, "
                f"got {list(self.hidden_sizes)}"
            )


@dataclass(frozen=True)
class OptimizationConfig:
    """How a model is fitted: Adam on minibatches.

    Attributes:
        learning_rate: Learning rate of Adam.
        batch_size: Number of paths per step; the last batch of an epoch may
            be smaller.
        epochs: Number of passes over the training paths.
    """

    learning_rate: float
    batch_size: int
    epochs: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0.0):
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be at least 1, got {self.epochs}")


@dataclass(frozen=True)
class ValidationConfig:
    """How a model is validated on its paths while it is trained.

    Attributes:
        samples: Number N of candidate paths that a model is asked for in
            every validation scene. The any-of-N success rate, by which a
            model is selected, is the share of scenes with at least one
            successful path among them.
        every_epochs: A validation pass runs after every this many epochs,
            and after the last epoch. The model is selected among the epochs
            with a pass.
    """

    samples: int
    every_epochs: int

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise ValueError(f"samples must be at least 1, got {self.samples}")
        if self.every_epochs < 1:
            raise ValueError(f"every_epochs must be at least 1, got {self.every_epochs}")


@dataclass(frozen=True)
class TrainingConfig:
    """What a training run is made from.

    Attributes:
        model: Kind of the model: ``mse``, the regression baseline.
        robot: Robot config, as a path relative to ``configs/``.
        collision: Collision checker config of the evaluation, relative to
            ``configs/``. Every target is checked with it when the data of a
            run is loaded.
        data: The paths of the run.
        seed: Seed of the run, not negative. Every source of randomness of a
            run draws from a stream of its own that is derived from this seed
            and from the name of the stream (``movefree.learning.stream_seed``).
        device: Device that the tensors and the model are on. ``cpu`` gives
            the same numbers on every run of a machine; ``mps`` is the GPU of
            an Apple Silicon Mac and ``cuda`` an NVIDIA GPU. A run fails on a
            machine that does not have its device.
        network: Size of the network of the model.
        optimization: Learning rate, batch size and number of epochs.
        validation: The validation passes on the paths of the model.
    """

    model: Model
    robot: Path
    collision: Path
    data: TrainingDataConfig
    seed: int
    device: Device
    network: NetworkConfig
    optimization: OptimizationConfig
    validation: ValidationConfig

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError(f"seed must not be negative, got {self.seed}")
