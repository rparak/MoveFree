"""Configuration schemas of the analyses of a model (``configs/analysis/*.yaml``).

Units: lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from movefree.config.evaluation import METHODS
from movefree.config.training import Device

HYBRID_STAGES = ("check", "repair", "fallback")
"""The stages at which MoveFree-IL-Hybrid ends a query: a candidate passed the
check, a candidate was repaired, or full RRT-Connect found the path."""

# The percentiles of the median and of the largest value.
_MEDIAN = 50.0
_ALL = 100.0


@dataclass(frozen=True)
class ModelAnalysisConfig:
    """How the paths of a stored model are reported.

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


@dataclass(frozen=True)
class ExampleScenesConfig:
    """The rule that chooses the example scenes of the methods, from stored runs.

    For every homotopy class, the scene is chosen among the scenes of ``table``
    that all three methods solved, with the model ``model`` and the planner
    seed ``planner_seed``: the first level of ``levels`` whose methods all
    pass the box in the class in some scene, and of those scenes the one with
    the lowest seed. One more scene comes from ``ood_table``: the lowest seed
    that RRT-Connect solved, MoveFree-IL did not, and MoveFree-IL-Hybrid
    solved at the stage ``ood_stage``.

    Attributes:
        table: The table of the report of the class scenes.
        model: The model of the learned methods.
        planner_seed: The planner seed of RRT-Connect.
        passages: The homotopy classes, one scene each, in order.
        levels: The levels of the rule in order: for each, the methods that
            must pass the box in the class.
        ood_table: The table of the report of the out-of-distribution scene.
        ood_stage: The stage at which MoveFree-IL-Hybrid solved that scene.
    """

    table: str
    model: str
    planner_seed: int
    passages: tuple[str, ...]
    levels: tuple[tuple[str, ...], ...]
    ood_table: str
    ood_stage: str

    def __post_init__(self) -> None:
        if not self.passages or len(set(self.passages)) != len(self.passages):
            raise ValueError(f"passages must name a class and none twice, got {self.passages}")
        if not self.levels:
            raise ValueError("levels must list at least one level")
        for methods in self.levels:
            if not methods or len(set(methods)) != len(methods):
                raise ValueError(f"a level must name a method and none twice, got {methods}")
            unknown = [method for method in methods if method not in METHODS]
            if unknown:
                raise ValueError(f"a level names methods among {METHODS}, got {unknown}")
        if self.planner_seed < 0:
            raise ValueError(f"planner_seed must not be negative, got {self.planner_seed}")
        if self.ood_stage not in HYBRID_STAGES:
            raise ValueError(f"ood_stage must be one of {HYBRID_STAGES}, got {self.ood_stage!r}")


@dataclass(frozen=True)
class PathQualityConfig:
    """The comparison of the quality of the paths of the methods, from stored runs.

    Every number comes from the paths and trajectories that the runs of a
    final report stored; nothing is planned again.

    Attributes:
        report_run: Run folder of ``scripts/report_final.py`` whose tables
            name the runs, under the folder of all runs.
        sets: The tables of the report that are compared, each a scene set.
        percentile: The high percentile reported next to the median, in (50, 100).
        examples: The rule of the example scenes.
    """

    report_run: str
    sets: tuple[str, ...]
    percentile: float
    examples: ExampleScenesConfig

    def __post_init__(self) -> None:
        if not self.report_run or "/" in self.report_run:
            raise ValueError(f"report_run must be a run folder name, got {self.report_run!r}")
        if not self.sets or len(set(self.sets)) != len(self.sets):
            raise ValueError(f"sets must name a table and none twice, got {self.sets}")
        if not _MEDIAN < self.percentile < _ALL:
            raise ValueError(f"percentile must lie in (50, 100), got {self.percentile}")
        for name in (self.examples.table, self.examples.ood_table):
            if name not in self.sets:
                raise ValueError(f"the example scenes come from the sets {self.sets}, not {name}")
