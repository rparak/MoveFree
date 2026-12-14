"""Configuration schema of the final report (``configs/report/*.yaml``).

The report names the run folders of the final runs by their role, under ``runs/``:
the final test set, the repeat of the timed runs, the final OOD sets, the
runs of C4 and of the coverage, the reproduction pairs, the ablations and the
timing of the inference. It is written after the runs, so that every number
of the report traces to a run that it names
(``docs/decisions/0009-how-results-are-judged.md``). It also says what every
role expects: the evaluation config of a scene set, the settings, the models
and the numbers of samples and scenes, so that a run in the wrong place is
refused and a criterion whose runs are not all there is reported as incomplete.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from movefree.config.evaluation import METHODS
from movefree.config.training import NAME


@dataclass(frozen=True)
class CriteriaConfig:
    """The thresholds of the criteria (``docs/SPEC.md``, "Success criteria").

    Attributes:
        c1_share: Share of the success rate of RRT-Connect that MoveFree-IL-Hybrid
            must reach (C1).
        c2_speedup: Factor by which the median planning time of MoveFree-IL-Hybrid
            must be lower than that of RRT-Connect (C2).
        c3_rate: Success rate that MoveFree-IL must reach (C3).
        confidence_level: Level of the Wilson intervals of the rates.
    """

    c1_share: float
    c2_speedup: float
    c3_rate: float
    confidence_level: float

    def __post_init__(self) -> None:
        for name in ("c1_share", "c3_rate", "confidence_level"):
            value = getattr(self, name)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {value}")
        if not (math.isfinite(self.c2_speedup) and self.c2_speedup > 0.0):
            raise ValueError(f"c2_speedup must be positive, got {self.c2_speedup}")


@dataclass(frozen=True)
class RolesConfig:
    """What the runs of every role must be (``docs/decisions/0009-how-results-are-judged.md``).

    Attributes:
        final_test: Evaluation config of the final test set, relative to
            ``configs/``; the runs of the final test, of the repeat and of the
            ablations must have measured its scenes with its judge.
        rrt_connect: The settings of RRT-Connect on the final test, one per
            planner seed, in this order.
        il: The setting of MoveFree-IL whose runs judge C3.
        il_hybrid: The setting of MoveFree-IL-Hybrid whose runs judge C1 and C2.
        models: The models of the learned methods, one run per model, in
            this order; the CVAE models of C4 and of the coverage.
        mse_models: The MSE models of C4, in this order.
        c4_samples: N of the runs of ``scripts/evaluate_model.py`` of C4.
        coverage_samples: N of the runs of the coverage of the candidates.
        split: The split of the dataset of those runs.
        reproduction: Evaluation config of the reproduction runs, relative
            to ``configs/``.
        reproduction_scenes: Number of scenes of every reproduction run.
    """

    final_test: Path
    rrt_connect: tuple[str, ...]
    il: str
    il_hybrid: str
    models: tuple[str, ...]
    mse_models: tuple[str, ...]
    c4_samples: int
    coverage_samples: int
    split: str
    reproduction: Path
    reproduction_scenes: int

    def __post_init__(self) -> None:
        for name in ("rrt_connect", "models", "mse_models"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must name at least one, and none twice")
        if set(self.models) & set(self.mse_models):
            raise ValueError("a model cannot be both a CVAE and an MSE model")
        for name in ("c4_samples", "coverage_samples", "reproduction_scenes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")


@dataclass(frozen=True)
class MethodRuns:
    """The runs of ``scripts/evaluate.py`` of each method on one scene set, by run folder.

    Attributes:
        rrt_connect: The runs of RRT-Connect, one per planner seed.
        il: The runs of MoveFree-IL, one per model, in the order of the models.
        il_hybrid: The runs of MoveFree-IL-Hybrid, one per model, in that order.
    """

    rrt_connect: tuple[str, ...] = ()
    il: tuple[str, ...] = ()
    il_hybrid: tuple[str, ...] = ()

    def all(self) -> tuple[str, ...]:
        """Every run, of every method."""
        return self.rrt_connect + self.il + self.il_hybrid


@dataclass(frozen=True)
class SetRuns:
    """The runs of the methods on one more scene set, such as an OOD set.

    Attributes:
        name: Name of the set in the report.
        evaluation: Its evaluation config, relative to ``configs/``.
        runs: The runs.
    """

    name: str
    evaluation: Path
    runs: MethodRuns

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name):
            raise ValueError(f"a set name must be a name, got {self.name!r}")


@dataclass(frozen=True)
class ReproductionPair:
    """A run of ``scripts/evaluate.py`` and its repeat from the same commit (C5 b)."""

    method: str
    first: str
    repeat: str

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method: expected one of {list(METHODS)}, got {self.method!r}")
        if self.first == self.repeat:
            raise ValueError(f"a run cannot be its own repeat: {self.first}")


@dataclass(frozen=True)
class NamedRuns:
    """Runs on the final test set reported together in one table, such as an ablation."""

    name: str
    runs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name):
            raise ValueError(f"a table name must be a name, got {self.name!r}")


@dataclass(frozen=True)
class FinalReportConfig:
    """The runs of the final report by their role, what the roles expect, and the thresholds.

    Attributes:
        criteria: The thresholds.
        roles: What the runs of every role must be.
        final_test: The runs on the final test set (C1 to C3).
        timing_repeat: The repeat of the runs that time C2 on the final test;
            other runs than those of ``final_test``.
        ood_sets: The runs on the final OOD sets, reported, no criterion.
        c4_cvae: The runs of ``scripts/evaluate_model.py`` of the CVAE models
            on the test split (C4).
        c4_mse: Those of the MSE models (C4).
        coverage: Those of the CVAE models with the N of the coverage.
        reproduction: The pairs of C5(b), one per method.
        ablations: Tables of runs on the final test reported without a
            criterion.
        inference: The runs of ``scripts/measure_inference.py``.
    """

    criteria: CriteriaConfig
    roles: RolesConfig
    final_test: MethodRuns = field(default_factory=MethodRuns)
    timing_repeat: MethodRuns = field(default_factory=MethodRuns)
    ood_sets: tuple[SetRuns, ...] = ()
    c4_cvae: tuple[str, ...] = ()
    c4_mse: tuple[str, ...] = ()
    coverage: tuple[str, ...] = ()
    reproduction: tuple[ReproductionPair, ...] = ()
    ablations: tuple[NamedRuns, ...] = ()
    inference: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if set(self.final_test.all()) & set(self.timing_repeat.all()):
            raise ValueError("the repeat of the timed runs must be other runs than the first")
        methods = [pair.method for pair in self.reproduction]
        if len(set(methods)) != len(methods):
            raise ValueError(f"one reproduction pair per method, got {methods}")
