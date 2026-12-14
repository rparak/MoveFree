"""Configuration schemas of the planners.

``RRTConnectPlannerConfig`` (``configs/planners/rrt_connect.yaml``): the RRT-Connect
planner, the expert of the dataset and the classical baseline of the benchmark.
``ILPlannerConfig`` (``configs/planners/il.yaml``): MoveFree-IL, the candidates of a
trained model with their check (``docs/SPEC.md``, "MoveFree-IL-Hybrid", steps 1 and 2).
``ILHybridPlannerConfig`` (``configs/planners/il_hybrid.yaml``): MoveFree-IL-Hybrid,
which adds the local repair and the fallback (steps 3 and 4).

Units: angles in radians, time in seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

StoredModel = Literal["selected", "last"]
"""Which stored model of a training run a learned planner uses: the selected epoch or the last."""


@dataclass(frozen=True)
class RRTConnectConfig:
    """Parameters of the RRT-Connect search.

    Attributes:
        max_extension: Largest joint-space length of one tree extension, as the
            Euclidean norm over all joints [rad].
        max_iterations: Number of samples after which the search gives up. A
            search without a time budget ends here at the same point on every
            machine, which a time limit cannot guarantee.
    """

    max_extension: float
    max_iterations: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_extension) and self.max_extension > 0.0):
            raise ValueError(f"max_extension must be positive and finite, got {self.max_extension}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")


@dataclass(frozen=True)
class ShortcutConfig:
    """Parameters of the random shortcut.

    Attributes:
        max_iterations: Number of iterations of the random shortcut, between
            the two prune steps. Each draws two points on the path and tries
            to join them, unless both lie on the same segment.
    """

    max_iterations: int

    def __post_init__(self) -> None:
        if self.max_iterations < 0:
            raise ValueError(f"max_iterations must not be negative, got {self.max_iterations}")


@dataclass(frozen=True)
class RRTConnectPlannerConfig:
    """Parameters of the RRT-Connect planner.

    Attributes:
        time_limit: Planning time limit per query of the benchmark [s].
        rrt_connect: Parameters of the search.
        shortcut: Parameters of the random shortcut that follows the search.
    """

    time_limit: float
    rrt_connect: RRTConnectConfig
    shortcut: ShortcutConfig

    def __post_init__(self) -> None:
        if not (math.isfinite(self.time_limit) and self.time_limit > 0.0):
            raise ValueError(f"time_limit must be positive and finite, got {self.time_limit}")


@dataclass(frozen=True)
class ILPlannerConfig:
    """Parameters of MoveFree-IL: the candidates of a trained model, checked shortest first.

    Attributes:
        time_limit: Planning time limit per query of the benchmark [s].
        training_run: Folder of the finished run of ``scripts/train.py`` whose
            model is used, relative to the repository root (or absolute, as
            in tests).
        checkpoint: Which stored model of that run: ``selected`` or ``last``.
        candidates: Number N of candidate paths asked of the model per query;
            a deterministic model returns fewer.
        torch_threads: Number of threads of PyTorch, set for the whole process
            when the planner is built. One for every timed run, like the
            collision checks
            (``docs/decisions/0005-expert-pipeline-and-fair-comparison.md``).
    """

    time_limit: float
    training_run: Path
    checkpoint: StoredModel
    candidates: int
    torch_threads: int

    def __post_init__(self) -> None:
        _check_learned(self.time_limit, self.candidates, self.torch_threads)


@dataclass(frozen=True)
class ILHybridPlannerConfig:
    """Parameters of MoveFree-IL-Hybrid: MoveFree-IL, then a local repair, then a full fallback.

    Attributes:
        time_limit: Planning time limit per query of the benchmark [s]; the
            whole pipeline, fallback included, must fit in it.
        training_run: Folder of the finished run of ``scripts/train.py`` whose
            model is used, relative to the repository root (or absolute, as
            in tests).
        checkpoint: Which stored model of that run: ``selected`` or ``last``.
        candidates: Number N of candidate paths asked of the model per query.
        torch_threads: Number of threads of PyTorch, set for the whole process
            when the planner is built.
        repair_budget: Wall-clock time that the local repair of one query may
            use for all its colliding stretches together [s].
        rrt_connect: Parameters of the RRT-Connect search, of the local repair
            and of the fallback.
        shortcut: Parameters of the random shortcut of the fallback; a
            repaired stretch is pruned only.
    """

    time_limit: float
    training_run: Path
    checkpoint: StoredModel
    candidates: int
    torch_threads: int
    repair_budget: float
    rrt_connect: RRTConnectConfig
    shortcut: ShortcutConfig

    def __post_init__(self) -> None:
        _check_learned(self.time_limit, self.candidates, self.torch_threads)
        if not (math.isfinite(self.repair_budget) and 0.0 < self.repair_budget <= self.time_limit):
            raise ValueError(
                f"repair_budget must be positive and at most the time limit, got "
                f"{self.repair_budget}"
            )


def _check_learned(time_limit: float, candidates: int, torch_threads: int) -> None:
    """Checks the values that both learned planners have."""
    if not (math.isfinite(time_limit) and time_limit > 0.0):
        raise ValueError(f"time_limit must be positive and finite, got {time_limit}")
    if candidates < 1:
        raise ValueError(f"candidates must be at least 1, got {candidates}")
    if torch_threads < 1:
        raise ValueError(f"torch_threads must be at least 1, got {torch_threads}")
