"""Configuration schema of dataset generation (``configs/datasets/*.yaml``).

A dataset is generated from scenes of one scene config: every scene is planned
with several planner seeds, and every solved path is stored. The scenes are
split by their seeds into named sets with disjoint seed ranges, so no scene is
in two sets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_SPLIT_NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
# A resampled path keeps its two ends.
_MIN_WAYPOINTS = 2


@dataclass(frozen=True)
class SplitConfig:
    """One set of scenes of a dataset.

    Attributes:
        name: Name of the set, for example ``train``: lowercase letters,
            digits and underscores.
        first_scene_seed: Seed of its first scene.
        scene_count: Number of its scenes; their seeds follow one another.
    """

    name: str
    first_scene_seed: int
    scene_count: int

    def __post_init__(self) -> None:
        if not _SPLIT_NAME.fullmatch(self.name):
            raise ValueError(
                f"name must consist of lowercase letters, digits and underscores, got {self.name!r}"
            )
        if self.first_scene_seed < 0:
            raise ValueError(f"first_scene_seed must not be negative, got {self.first_scene_seed}")
        if self.scene_count < 1:
            raise ValueError(f"scene_count must be at least 1, got {self.scene_count}")

    @property
    def scene_seeds(self) -> range:
        """The scene seeds of the set."""
        return range(self.first_scene_seed, self.first_scene_seed + self.scene_count)


@dataclass(frozen=True)
class DatasetConfig:
    """What a dataset is generated from.

    Attributes:
        robot: Robot config, as a path relative to ``configs/``.
        scenes: Scene config, relative to ``configs/``.
        collision: Collision checker config, relative to ``configs/``.
        planner: Planner config, relative to ``configs/``; its time limit is
            not applied, a search ends at its iteration limit.
        planner_seeds: Number of planner seeds per scene; the seeds are
            0, 1, ... Every solved path is stored, so a scene has up to this
            many paths.
        waypoints: Number K of waypoints to which the target of every path is
            resampled.
        splits: The sets of scenes; their seed ranges must not overlap.
    """

    robot: Path
    scenes: Path
    collision: Path
    planner: Path
    planner_seeds: int
    waypoints: int
    splits: tuple[SplitConfig, ...]

    def __post_init__(self) -> None:
        if self.planner_seeds < 1:
            raise ValueError(f"planner_seeds must be at least 1, got {self.planner_seeds}")
        if self.waypoints < _MIN_WAYPOINTS:
            raise ValueError(f"waypoints must be at least {_MIN_WAYPOINTS}, got {self.waypoints}")
        if not self.splits:
            raise ValueError("splits must list at least one set of scenes")
        names = [split.name for split in self.splits]
        if len(set(names)) != len(names):
            raise ValueError(f"the names of the splits must differ, got {names}")
        ordered = sorted(self.splits, key=lambda split: split.first_scene_seed)
        for first, second in zip(ordered[:-1], ordered[1:], strict=True):
            if second.first_scene_seed < first.scene_seeds.stop:
                raise ValueError(
                    f"the scene seeds of the splits {first.name!r} and {second.name!r} overlap: "
                    "a scene must belong to one set only"
                )
