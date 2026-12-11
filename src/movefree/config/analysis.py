"""Configuration schemas of the analyses of a model (``configs/analysis/*.yaml``).

Units: lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from movefree.config.training import Device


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
