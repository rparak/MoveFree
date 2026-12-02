"""Shared collision checker on a separate MjData, and the reachability search built on it."""

from movefree.collision.checker import (
    Clearances,
    CollisionChecker,
    ConfigCheck,
    SegmentCheck,
    UnsupportedGeometryError,
)
from movefree.collision.geometry import segments_cross_boxes
from movefree.collision.reachability import (
    PrefixReachability,
    PrefixRegions,
    prefix_reachability,
)

__all__ = [
    "Clearances",
    "CollisionChecker",
    "ConfigCheck",
    "PrefixReachability",
    "PrefixRegions",
    "SegmentCheck",
    "UnsupportedGeometryError",
    "prefix_reachability",
    "segments_cross_boxes",
]
