"""Configuration schema of a training run (``configs/training/*.yaml``).

Each model has its own file. The part that both models share is here: the
data a run trains on, its seed and its device.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Selection = Literal["all", "one_per_class", "shortest_per_class"]
Device = Literal["cpu", "mps", "cuda"]

_NAME = re.compile(r"[A-Za-z0-9]+([_-][A-Za-z0-9]+)*")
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
            if not _NAME.fullmatch(value):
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
class TrainingConfig:
    """What a training run is made from.

    Attributes:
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
    """

    robot: Path
    collision: Path
    data: TrainingDataConfig
    seed: int
    device: Device

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError(f"seed must not be negative, got {self.seed}")
