"""Shared collision checker running on a separate MjData."""

from movefree.collision.checker import (
    CollisionChecker,
    ConfigCheck,
    SegmentCheck,
    UnsupportedGeometryError,
)
from movefree.collision.geometry import segments_cross_boxes

__all__ = [
    "CollisionChecker",
    "ConfigCheck",
    "SegmentCheck",
    "UnsupportedGeometryError",
    "segments_cross_boxes",
]
