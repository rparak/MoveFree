"""Configuration schema of the analysis of a stored model (``configs/analysis/*.yaml``).

Units: lengths in meters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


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
