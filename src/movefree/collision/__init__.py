"""Shared collision checker on a separate MjData, and the reachability search built on it."""

from movefree.collision.checker import (
    CollisionChecker,
    ConfigCheck,
    SegmentCheck,
    UnsupportedGeometryError,
)
from movefree.collision.geometry import segments_cross_boxes
from movefree.collision.reachability import (
    PrefixFreeSpace,
    PrefixReachability,
    PrefixRegions,
    prefix_free_space,
    prefix_reachability,
)

__all__ = [
    "CollisionChecker",
    "ConfigCheck",
    "PrefixFreeSpace",
    "PrefixReachability",
    "PrefixRegions",
    "SegmentCheck",
    "UnsupportedGeometryError",
    "prefix_free_space",
    "prefix_reachability",
    "segments_cross_boxes",
]
